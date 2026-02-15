"""Entrypoint for orchestrating the end-to-end training pipeline.

Parses CLI options, resolves configuration, runs preprocessing, training, and evaluation,
and logs artifacts to MLflow.

Exit codes:
  0: success
  2: configuration error
  3: run directory creation error
  4: data loading/splitting error
  5: preprocessing configuration/runtime error
  6: modeling/tokenization error
  7: training error
  1: unexpected error
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import mlflow

from src.config import Config, ConfigError
from src.data import DataError, load_and_prepare_splits
from src.preprocessing import PreprocessConfig, preprocess_from_dataframe
from src.modeling import ModelingError, build_model_artifacts, tokenize_texts
from src.training import build_training_arguments, train_eval_test, TrainingError
from src.mlflow_utils import mlflow_run, log_params_from_config, log_metrics
from src.evaluation import build_and_save_eval_artifacts
from transformers import set_seed
import torch

LOGGER_NAME = "train_pipeline"


# -----------------------------
# Utilities
# -----------------------------
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Setup root logger with timestamped format.

    Parameters:
        level: Logging level.

    Returns:
        Configured logger.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(LOGGER_NAME)


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the training pipeline.

    Supported arguments include:
      --config: Path to the YAML configuration file.
      Shortcut flags (e.g., --data_path) are available to override common values
      without editing the YAML. Use `--override section.key=value` for finer-grained
      overrides (may be supplied multiple times).

    Returns:
      argparse.Namespace with parsed flags.
    """
    p = argparse.ArgumentParser(description="Train text classification pipeline")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")

    # Shortcut overrides
    p.add_argument("--data_path", type=str, default=None, help="Override data.path")
    p.add_argument("--output_dir", type=str, default=None, help="Override project.output_dir")
    p.add_argument("--experiment_name", type=str, default=None, help="Override project.experiment_name")
    p.add_argument("--seed", type=int, default=None, help="Override project.seed")

    # Flexible overrides: --override train.batch_size=32
    p.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values. Example: --override train.batch_size=32",
    )

    p.add_argument("--run_name", type=str, default=None, help="Optional human-readable run name")

    # MLflow non-blocking errors
    p.add_argument(
        "--strict_mlflow",
        action="store_true",
        help="If set, MLflow failures will fail the run instead of being warnings.",
    )
    return p.parse_args()


def build_cli_shortcuts(args: argparse.Namespace) -> dict[str, Any]:
    """
    Convert shortcut CLI flags into a mapping of dotted config keys to values.

    This mapping is passed into the config resolution logic so users can supply
    common overrides without using the full `--override` mechanism.

    Parameters:
      args: Parsed argparse.Namespace from `parse_args()`.

    Returns:
      Dict mapping dotted config keys (e.g., "data.path") to possibly-None values.
    
    """
    
    return {
            "data.path": args.data_path,
            "project.output_dir": args.output_dir,
            "project.experiment_name": args.experiment_name,
            "project.seed": args.seed,
        }


def make_run_dir(output_root: str | Path, run_name: Optional[str] = None) -> Path:
    """
    Create a timestamped run directory under `output_root`.

    The directory name uses the current timestamp (YYYYmmdd_HHMMSS) and
    optionally appends `__{run_name}` for human readability. The function
    raises `FileExistsError` if the directory already exists (very rare but
    possible due to timestamp collision); callers should handle this case.

    Parameters:
      output_root: Base folder under which the run directory will be created.
      run_name: Optional human-readable name appended to the folder name.

    Returns:
      Path object to the newly created run directory.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = f"{ts}__{run_name}" if run_name else ts
    run_dir = Path(output_root) / folder
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, payload: Any) -> None:
    """Write JSON payload to file with UTF-8 encoding and pretty formatting.
    Parameters:
        path: Output file path.
        payload: JSON-serializable object.
    """
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

def safe_mlflow_call(
    logger: logging.Logger,
    fn,
    *,
    strict: bool,
    what: str,
) -> None:
    """Execute an MLflow call. In non-strict mode, log warning and continue."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001 (we intentionally catch all for optional logging)
        if strict:
            raise
        logger.warning("MLflow logging failed (%s): %s", what, e, exc_info=True)


@dataclass(frozen=True)
class MlflowSettings:
    """ Resolved MLflow configuration settings.
    Attributes:
     tracking_uri: MLflow tracking URI.
     experiment_name: MLflow experiment name.
     run_name: Optional MLflow run name.
    """
    tracking_uri: str
    experiment_name: str
    run_name: Optional[str]


def resolve_mlflow_settings(cfg: Config, args: argparse.Namespace) -> MlflowSettings:
    """Resolve MLflow settings from config and CLI args.
    Priority:
      1) CLI args
      2) cfg.mlflow.*
      3) cfg.project.*

    Parameters:
        cfg: Resolved configuration object.
        args: Parsed CLI arguments.
        
    Returns:
        MlflowSettings object with resolved values.
    """
    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.data
    mlflow_cfg = cfg_dict.get("mlflow", {}) if isinstance(cfg_dict, Mapping) else {}

    tracking_uri = mlflow_cfg.get("tracking_uri", "file:./mlruns")
    experiment_name = mlflow_cfg.get("experiment_name", cfg.get("project.experiment_name", "default"))
    run_name = mlflow_cfg.get("run_name") or args.run_name

    return MlflowSettings(
        tracking_uri=str(tracking_uri),
        experiment_name=str(experiment_name),
        run_name=str(run_name) if run_name else None,
    )


# -----------------------------
# Pipeline orchestration
# -----------------------------
def run_pipeline(args: argparse.Namespace, logger: logging.Logger) -> int:
    # 1) Load + resolve config
    try:
        cfg = Config.from_yaml(
            config_path=args.config,
            override_args=args.override,
            cli_shortcuts=build_cli_shortcuts(args),
        )
    except ConfigError as e:
        logger.error("Configuration error: %s", e)
        return 2

    # 2) Create run directory
    output_root = cfg.get("project.output_dir")
    if not output_root:
        logger.error("Missing required config key: project.output_dir")
        return 2

    try:
        run_dir = make_run_dir(output_root=output_root, run_name=args.run_name)
    except FileExistsError:
        logger.error("Run directory already exists (timestamp collision). Try a different --run_name.")
        return 3

    # 3) Save resolved config
    cfg_path = run_dir / "config_resolved.yaml"
    cfg.save(cfg_path)

    logger.info("✅ Config loaded and validated.")
    logger.info("Config source: %s", getattr(cfg, "source_path", args.config))
    logger.info("Run directory: %s", run_dir)
    logger.info("Resolved config saved to: %s", cfg_path)

    # 4) Reproducibility: set global seed (python, numpy, torch, HF)
    # ------------------------------------------------------------------
    seed = int(cfg.get("project.seed", 42))
    set_seed(seed)
    logger.info("Global seed set to %d", seed)

    # 5) Load + split dataset
    try:
        splits = load_and_prepare_splits(
            source=cfg.get("data.source", "local"),
            hf_dataset_name=cfg.get("data.hf_dataset_name"),
            hf_subset=cfg.get("data.hf_subset", None),
            hf_split=cfg.get("data.hf_split", "train"),
            path=cfg.get("data.path"),
            sheet_name=cfg.get("data.sheet_name", 0),
            text_col=cfg.get("data.text_col", "text"),
            label_col=cfg.get("data.label_col", "label"),
            id_col=cfg.get("data.id_col", "id"),
            test_size=float(cfg.get("data.test_size", 0.2)),
            val_size=float(cfg.get("data.val_size", 0.1)),
            seed=seed,
            stratify=bool(cfg.get("data.stratify", True)),
        )
    except DataError as e:
        logger.error("Data error: %s", e)
        return 4

    logger.info(
        "✅ Data loaded and split successfully. Train/Val/Test sizes: %d/%d/%d",
        len(splits.train), len(splits.val), len(splits.test)
    )
    logger.info("Labels (%d): %s", len(splits.label2id), list(splits.label2id.keys()))

    # Save data artifacts (reproducibility)
    data_artifacts_dir = run_dir / "data_artifacts"
    data_artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_json(data_artifacts_dir / "label2id.json", splits.label2id)
    write_json(data_artifacts_dir / "id2label.json", {str(k): v for k, v in splits.id2label.items()})
    write_json(data_artifacts_dir / "data_metadata.json", splits.metadata)
    logger.info("Data artifacts saved to: %s", data_artifacts_dir)

    # 6) Preprocessing
    pp_section = cfg.get("preprocess", {}) or {}
    try:
        pp_cfg = PreprocessConfig(**pp_section)
    except TypeError as e:
        logger.error("Preprocess config error (check preprocess.* in YAML): %s", e)
        return 5

    text_col = cfg.get("data.text_col", "text")

    try:
        for df_name, df in (("train", splits.train), ("val", splits.val), ("test", splits.test)):
            df["text_processed"] = preprocess_from_dataframe(
                df,
                cfg=pp_cfg,
                text_col=text_col,
            )
            logger.info("Preprocessed %s: example='%s...'", df_name, str(df["text_processed"].iloc[0])[:200])
    except Exception as e:  
        logger.error("Preprocessing error: %s", e, exc_info=True)
        return 5

    logger.info("✅ Preprocessing completed.")

    # 7) Build model artifacts (tokenizer + model)
    try:
        artifacts = build_model_artifacts(
            base_model_name=cfg.get("model.base_model_name"),
            label2id=splits.label2id,
            id2label=splits.id2label,
            use_fast_tokenizer=bool(cfg.get("model.use_fast_tokenizer", True)),
        )
    except ModelingError as e:
        logger.error("Modeling error: %s", e)
        return 6

    tokenizer = artifacts.tokenizer
    model = artifacts.model

    logger.info("✅ Model + tokenizer initialized.")
    logger.info("Base model: %s", cfg.get("model.base_model_name"))
    logger.info("Num labels: %d", len(splits.label2id))

    # 8) Tokenize
    try:
        max_length = int(cfg.get("model.max_length", 256))
        padding = cfg.get("model.padding", "longest")

        train_enc = tokenize_texts(tokenizer, splits.train["text_processed"].tolist(), max_length=max_length, padding=padding)
        val_enc = tokenize_texts(tokenizer, splits.val["text_processed"].tolist(), max_length=max_length, padding=padding)
        test_enc = tokenize_texts(tokenizer, splits.test["text_processed"].tolist(), max_length=max_length, padding=padding)
    except Exception as e:
        logger.error("Tokenization error: %s", e, exc_info=True)
        return 6

    logger.info("✅ Tokenization completed. Token keys: %s", list(train_enc.keys()))

    # 9) Labels to ids
    label_col = cfg.get("data.label_col", "label")
    try:
        train_labels = np.array([splits.label2id[x] for x in splits.train[label_col].tolist()], dtype=int)
        val_labels = np.array([splits.label2id[x] for x in splits.val[label_col].tolist()], dtype=int)
        test_labels = np.array([splits.label2id[x] for x in splits.test[label_col].tolist()], dtype=int)
    except KeyError as e:
        logger.error("Label mapping error. Unknown label encountered: %s", e)
        return 4

    # 10) Training args
    fp16 = bool(cfg.get("train.fp16", False))
    if fp16 and not torch.cuda.is_available():
        logger.warning(
            "train.fp16=true but CUDA is not available. "
            "Trainer will run in fp32 (fp16 is ignored on CPU)."
        )

    ckpt_dir = run_dir / "checkpoints"
    training_args = build_training_arguments(
        output_dir=ckpt_dir,
        batch_size=int(cfg.get("train.batch_size", 16)),
        learning_rate=float(cfg.get("train.learning_rate", 2e-5)),
        epochs=int(cfg.get("train.epochs", 3)),
        weight_decay=float(cfg.get("train.weight_decay", 0.0)),
        fp16=bool(cfg.get("train.fp16", False)),
        dataloader_pin_memory=bool(cfg.get("train.dataloader_pin_memory", False)),
        seed=seed,
        metric_for_best_model=cfg.get("train.metric_for_best_model", "macro_f1"),
        greater_is_better=True,
        logging_steps=int(cfg.get("train.logging_steps", 25)),
    )

    # 11) MLflow run wrapper (optional logging, fail-soft by default)
    mlflow_enabled = bool(cfg.get("mlflow.enabled", True))
    strict_mlflow = bool(args.strict_mlflow)

    if mlflow_enabled:
        logger.info("📈 MLflow tracking enabled.")
        mlflow_settings = resolve_mlflow_settings(cfg, args)
        cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.data

        with mlflow_run(
            mlflow_settings.tracking_uri,
            mlflow_settings.experiment_name,
            mlflow_settings.run_name,
        ) as run_id:
            logger.info("MLflow tracking URI: %s", mlflow_settings.tracking_uri)
            logger.info("MLflow experiment: %s", mlflow_settings.experiment_name)
            logger.info("MLflow run name: %s", mlflow_settings.run_name)
            logger.info("MLflow run_id: %s", run_id)

            (run_dir / "mlflow_run_id.txt").write_text(str(run_id), encoding="utf-8")

            safe_mlflow_call(
                logger,
                lambda: mlflow.log_artifact(str(cfg_path), artifact_path="config"),
                strict=strict_mlflow,
                what="log resolved config",
            )
            safe_mlflow_call(
                logger,
                lambda: log_params_from_config(cfg_dict),
                strict=strict_mlflow,
                what="log params from config",
            )
            safe_mlflow_call(
                logger,
                lambda: mlflow.log_artifacts(str(data_artifacts_dir), artifact_path="data_artifacts"),
                strict=strict_mlflow,
                what="log data artifacts",
            )

            # Log dataset metrics
            stats_full = (splits.metadata or {}).get("stats_full", {})
            if "num_rows" in stats_full:
                safe_mlflow_call(
                    logger,
                    lambda: mlflow.log_metric("data.num_rows", float(stats_full["num_rows"])),
                    strict=strict_mlflow,
                    what="log metric data.num_rows",
                )
            if "num_labels" in stats_full:
                safe_mlflow_call(
                    logger,
                    lambda: mlflow.log_metric("data.num_labels", float(stats_full["num_labels"])),
                    strict=strict_mlflow,
                    what="log metric data.num_labels",
                )

            # 12) Train + eval + test (inside MLflow run)
            try:
                outputs = train_eval_test(
                    model=model,
                    tokenizer=tokenizer,
                    train_enc=train_enc,
                    val_enc=val_enc,
                    test_enc=test_enc,
                    train_labels=train_labels,
                    val_labels=val_labels,
                    test_labels=test_labels,
                    run_dir=run_dir,
                    training_args=training_args,
                )
            except TrainingError as e:
                logger.error("Training error: %s", e)
                return 7

            logger.info("✅ Training completed.")
            logger.info("Best model saved to: %s", outputs.best_model_dir)
            logger.info("Eval metrics: %s", outputs.eval_metrics)
            logger.info("Test metrics: %s", outputs.test_metrics)

            # 13) Log metrics
            safe_mlflow_call(logger, lambda: log_metrics(outputs.train_metrics, prefix="train"), strict=strict_mlflow, what="log train metrics")
            safe_mlflow_call(logger, lambda: log_metrics(outputs.eval_metrics, prefix="val"), strict=strict_mlflow, what="log val metrics")
            safe_mlflow_call(logger, lambda: log_metrics(outputs.test_metrics, prefix="test"), strict=strict_mlflow, what="log test metrics")

            # 14) Log model artifacts
            safe_mlflow_call(
                logger,
                lambda: mlflow.log_artifacts(str(outputs.best_model_dir), artifact_path="model"),
                strict=strict_mlflow,
                what="log model artifacts",
            )

            # 15) Evaluation artifacts (optional)
            eval_dir = run_dir / "eval"
            try:
                if hasattr(outputs, "test_y_true") and hasattr(outputs, "test_y_pred"):
                    eval_artifacts = build_and_save_eval_artifacts(
                        y_true=outputs.test_y_true,
                        y_pred=outputs.test_y_pred,
                        out_dir=eval_dir,
                        id2label=splits.id2label,
                    )

                    safe_mlflow_call(
                        logger,
                        lambda: mlflow.log_artifacts(str(eval_dir), artifact_path="eval"),
                        strict=strict_mlflow,
                        what="log eval artifacts",
                    )
                    logger.info("✅ Eval artifacts saved to: %s", eval_dir)

                    rep = getattr(eval_artifacts, "report", None)
                    if isinstance(rep, dict) and "macro avg" in rep:
                        safe_mlflow_call(
                            logger,
                            lambda: mlflow.log_metric("test.macro_precision", float(rep["macro avg"]["precision"])),
                            strict=strict_mlflow,
                            what="log test.macro_precision",
                        )
                        safe_mlflow_call(
                            logger,
                            lambda: mlflow.log_metric("test.macro_recall", float(rep["macro avg"]["recall"])),
                            strict=strict_mlflow,
                            what="log test.macro_recall",
                        )
                else:
                    logger.info("No test predictions available; skipping eval artifact generation.")
            except Exception as e:  
                logger.warning("Failed to build/log evaluation artifacts: %s", e, exc_info=True)

            # 16) Traceability params
            safe_mlflow_call(logger, lambda: mlflow.log_param("artifacts.run_dir", str(run_dir)), strict=strict_mlflow, what="log artifacts.run_dir")
            safe_mlflow_call(logger, lambda: mlflow.log_param("artifacts.model_dir", str(outputs.best_model_dir)), strict=strict_mlflow, what="log artifacts.model_dir")

    else:
        logger.info("📉 MLflow tracking disabled (mlflow.enabled=false).")

        # 12) Train + eval + test (no MLflow)
        try:
            outputs = train_eval_test(
                model=model,
                tokenizer=tokenizer,
                train_enc=train_enc,
                val_enc=val_enc,
                test_enc=test_enc,
                train_labels=train_labels,
                val_labels=val_labels,
                test_labels=test_labels,
                run_dir=run_dir,
                training_args=training_args,
            )
        except TrainingError as e:
            logger.error("Training error: %s", e)
            return 7

        logger.info("✅ Training completed.")
        logger.info("Best model saved to: %s", outputs.best_model_dir)
        logger.info("Eval metrics: %s", outputs.eval_metrics)
        logger.info("Test metrics: %s", outputs.test_metrics)

        # Evaluation artifacts still useful even without MLflow
        eval_dir = run_dir / "eval"
        try:
            if hasattr(outputs, "test_y_true") and hasattr(outputs, "test_y_pred"):
                _ = build_and_save_eval_artifacts(
                    y_true=outputs.test_y_true,
                    y_pred=outputs.test_y_pred,
                    out_dir=eval_dir,
                    id2label=splits.id2label,
                )
                logger.info("✅ Eval artifacts saved to: %s", eval_dir)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to build evaluation artifacts: %s", e, exc_info=True)

    return 0


def main() -> int:
    logger = setup_logging()
    args = parse_args()

    try:
        return run_pipeline(args=args, logger=logger)
    except Exception as e:  # noqa: BLE001
        logger.error("Unexpected pipeline failure: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())