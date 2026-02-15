"""CLI for running inference with a trained text classification model.

Loads a saved Hugging Face model + tokenizer, applies the same deterministic preprocessing
used during training (when a resolved config is provided), and returns predictions.

Recommended usage:
  - Use --run_dir to reproduce a training run exactly (loads <run_dir>/model and <run_dir>/config_resolved.yaml).
  - Use --model_dir for a standalone exported model; pass --config to match training preprocessing.

Exit codes:
  0: success
  2: path / IO error (missing model dir, missing config when required, invalid input json path)
  3: configuration error (invalid YAML or preprocess section)
  4: invalid runtime settings (device not available, invalid model settings)
  5: input parsing error (no inputs, unsupported JSON format)
  6: model loading / inference error
  1: unexpected error
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Sequence
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import Config, ConfigError
from src.preprocessing import PreprocessConfig, build_model_input_text

LOGGER_NAME = "inference"


# -----------------------------
# Utilities
# -----------------------------
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(LOGGER_NAME)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run inference using a trained text classification model.")

    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run_dir",
        type=str,
        help="Path to a training run directory (recommended). Uses <run_dir>/model and <run_dir>/config_resolved.yaml.",
    )
    group.add_argument(
        "--model_dir",
        type=str,
        help="Path to a saved model directory (e.g., artifacts/<run_id>/model). Use --config to match training preprocessing.",
    )

    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to config_resolved.yaml. If --run_dir is used, defaults to <run_dir>/config_resolved.yaml.",
    )

    # Inputs
    p.add_argument(
        "--text",
        action="append",
        default=[],
        help="Input text. Can be provided multiple times: --text 'a' --text 'b'",
    )
    p.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="Path to a JSON file containing inputs. Supported formats:\n"
             "  {'texts': [...]}\n"
             "  ['text1','text2']\n"
             "  [{'text': '...'}, ...]",
    )

    # Runtime
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device selection.")
    p.add_argument("--batch_size", type=int, default=16, help="Batch size for inference.")
    p.add_argument("--return_probs", action="store_true", help="If set, include full per-class probabilities.")
    p.add_argument("--output_json", type=str, default=None, help="Optional path to write predictions as JSON.")

    return p.parse_args()


@dataclass(frozen=True)
class ResolvedPaths:
    model_dir: Path
    config_path: Optional[Path]  # None means "no config provided / used"


def resolve_paths(args: argparse.Namespace) -> ResolvedPaths:
    """Resolve model_dir and config_path according to CLI semantics.

    - If --run_dir is provided: model_dir = <run_dir>/model and config_path defaults to <run_dir>/config_resolved.yaml
      unless --config is explicitly provided.
    - If --model_dir is provided: config_path is optional (None unless --config is provided).

    Parameters:
        args: Parsed CLI arguments.

    Returns:
        ResolvedPaths dataclass with model_dir and config_path.

    Raises 
        FileNotFoundError if required paths are missing.
    """
    if args.run_dir:
        run_dir = Path(args.run_dir)
        model_dir = run_dir / "model"
        config_path = Path(args.config) if args.config else (run_dir / "config_resolved.yaml")
    else:
        model_dir = Path(args.model_dir)
        config_path = Path(args.config) if args.config else None

    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir.resolve()}")

    if args.run_dir:
        # In run_dir mode we expect a config (for reproducibility) unless user explicitly points elsewhere.
        if config_path is None or not config_path.exists():
            raise FileNotFoundError(f"Config not found (expected): {str(config_path) if config_path else '<none>'}")

    return ResolvedPaths(model_dir=model_dir, config_path=config_path)


def load_config_dict(config_path: Optional[Path]) -> dict[str, Any]:
    """Load config YAML into a dict. Returns empty dict if config_path is None.

    Parameters:
        config_path: Path to config YAML, or None.

     Returns:
        Configuration dictionary.

    Raises:
        ConfigError: If loading/parsing the config fails."""
    if config_path is None:
        return {}

    # Explicit path given (or inferred from run_dir) must exist by now
    try:
        cfg = Config.from_yaml(str(config_path))
    except ConfigError as e:
        raise ConfigError(f"Config error: {e}") from e

    return cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.data


def build_preprocess_config(cfg_dict: dict[str, Any]) -> PreprocessConfig:
    """Build PreprocessConfig from config dictionary.
    Parameters:
        cfg_dict: Configuration dictionary.
    Returns:
        PreprocessConfig instance."""
    pp_section = (cfg_dict.get("preprocess", {}) if cfg_dict else {}) or {}
    try:
        return PreprocessConfig(**pp_section)
    except TypeError as e:
        raise TypeError(f"Invalid preprocess config (preprocess.*): {e}") from e


def resolve_model_settings(cfg_dict: dict[str, Any]) -> tuple[int, str]:
    """Return (max_length, padding_mode).
    Parameters:
        cfg_dict: Configuration dictionary.
    Returns:
        Tuple of (max_length, padding_mode)."""
    model_section = (cfg_dict.get("model", {}) if cfg_dict else {}) or {}
    max_length = int(model_section.get("max_length", 128))
    padding_mode = str(model_section.get("padding", "longest"))
    if padding_mode not in {"longest", "max_length"}:
        raise ValueError("model.padding must be one of: 'longest', 'max_length'")
    return max_length, padding_mode


def pick_device(device_arg: str) -> torch.device:
    """Select torch.device based on CLI argument and availability.
    Parameters:
        device_arg: One of 'auto', 'cpu', 'cuda'.
    Returns:
        Selected torch.device.
    Raises:
        RuntimeError: If 'cuda' is requested but not available.
    """
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Compute softmax over last dimension."""
    return torch.nn.functional.softmax(logits, dim=-1)


def load_inputs(texts_cli: Sequence[str], input_json: Optional[str]) -> List[dict[str, Any]]:
    """Load inference records.

    Returned records always contain key 'text'.
    Parameters:
        texts_cli: List of texts provided via --text.
        input_json: Path to input JSON file.
    Returns:
        List of input records.
    Raises:
        FileNotFoundError: If input_json path does not exist.
    """
    records: List[dict[str, Any]] = [{"text": t} for t in texts_cli if t is not None]

    if input_json:
        p = Path(input_json)
        if not p.exists():
            raise FileNotFoundError(f"Input JSON not found: {p.resolve()}")

        obj = json.loads(p.read_text(encoding="utf-8"))

        if isinstance(obj, dict) and "texts" in obj and isinstance(obj["texts"], list):
            for t in obj["texts"]:
                records.append({"text": str(t)})

        elif isinstance(obj, list) and all(isinstance(x, (str, int, float)) for x in obj):
            for t in obj:
                records.append({"text": str(t)})

        elif isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
            for r in obj:
                if "text" not in r:
                    raise ValueError("Each record in JSON list must contain a 'text' field.")
                records.append(dict(r))

        else:
            raise ValueError(
                "Unsupported JSON format. Use one of: "
                "{'texts': [...]}, ['text1', ...], or [{'text': '...', ...}, ...]"
            )

    if not records:
        raise ValueError("No inputs provided. Use --text and/or --input_json.")
    return records


def preprocess_records(records: Sequence[dict[str, Any]], pp_cfg: PreprocessConfig) -> List[str]:
    """Preprocess input records into model-ready texts.
    Parameters:
        records: List of input records.
        pp_cfg: PreprocessConfig instance.
    Returns:
        List of preprocessed texts.
    """
    out: List[str] = []
    for r in records:
        out.append(
            build_model_input_text(
                text=str(r.get("text", "")),
                cfg=pp_cfg,
            )
        )
    return out


def run_inference(
    *,
    model_dir: Path,
    records: Sequence[dict[str, Any]],
    processed_texts: Sequence[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
    padding_mode: str,
    return_probs: bool,
) -> dict[str, Any]:
    """Load model + tokenizer and run batched inference.
    Parameters:
        model_dir: Path to saved model directory.
        records: Original input records.
        processed_texts: Preprocessed input texts.
        device: torch.device to use.
        batch_size: Inference batch size.
        max_length: Max sequence length for tokenization.
        padding_mode: One of 'longest' or 'max_length'.
        return_probs: Whether to include full per-class probabilities in output.
    Returns:
        Dictionary with inference results.
"""
    hf_padding = True if padding_mode == "longest" else "max_length"

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))

    model.to(device)
    model.eval()

    results: List[dict[str, Any]] = []
    bs = max(1, int(batch_size))

    with torch.no_grad():
        for i in range(0, len(processed_texts), bs):
            batch_texts = list(processed_texts[i : i + bs])
            enc = tokenizer(
                batch_texts,
                padding=hf_padding,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            probs = softmax(out.logits).cpu()

            for j, p in enumerate(probs):
                pred_id = int(torch.argmax(p).item())
                label = model.config.id2label.get(pred_id, str(pred_id))
                score = float(p[pred_id].item())

                row: dict[str, Any] = {
                    "text": records[i + j].get("text"),
                    "text_processed": batch_texts[j],
                    "predicted_label": label,
                    "score": score,
                }

                if return_probs:
                    row["probs"] = {
                        model.config.id2label.get(k, str(k)): float(p[k].item())
                        for k in range(p.shape[0])
                    }

                results.append(row)

    return {
        "model_dir": str(model_dir),
        "num_inputs": len(results),
        "predictions": results,
    }


# -----------------------------
# Entrypoint
# -----------------------------
def main() -> int:
    logger = setup_logging()
    args = parse_args()

    # 1) Resolve paths
    try:
        paths = resolve_paths(args)
    except Exception as e:
        logger.error("Path error: %s", e)
        return 2

    # 2) Load config (optional in model_dir mode; required in run_dir mode)
    cfg_dict: dict[str, Any] = {}
    try:
        cfg_dict = load_config_dict(paths.config_path)
    except ConfigError as e:
        logger.error("%s", e)
        return 3

    if args.model_dir and paths.config_path is None:
        logger.warning(
            "No config provided. Using default preprocessing and model settings. "
            "This may differ from the configuration used during training. "
            "Tip: pass --config <run_dir>/config_resolved.yaml or use --run_dir."
        )

    # 3) Build preprocessing config
    try:
        pp_cfg = build_preprocess_config(cfg_dict)
    except TypeError as e:
        logger.error("Preprocess config error: %s", e)
        return 3

    # 4) Resolve model/tokenization settings (safe defaults if no config)
    try:
        max_length, padding_mode = resolve_model_settings(cfg_dict)
    except Exception as e:
        logger.error("Invalid model settings: %s", e)
        return 4

    # 5) Load inputs
    try:
        records = load_inputs(args.text, args.input_json)
    except FileNotFoundError as e:
        logger.error("%s", e)
        return 2
    except Exception as e:
        logger.error("Input error: %s", e)
        return 5

    # 6) Device
    try:
        device = pick_device(args.device)
    except Exception as e:
        logger.error("Device error: %s", e)
        return 4

    # 7) Preprocess inputs
    processed_texts = preprocess_records(records, pp_cfg)
    logger.info("✅ Prepared %d inputs for inference.", len(processed_texts))
    logger.info("Model dir: %s", paths.model_dir.resolve())
    logger.info("Device: %s", device)

    # 8) Run inference
    try:
        output = run_inference(
            model_dir=paths.model_dir,
            records=records,
            processed_texts=processed_texts,
            device=device,
            batch_size=args.batch_size,
            max_length=max_length,
            padding_mode=padding_mode,
            return_probs=bool(args.return_probs),
        )
    except Exception as e:  
        logger.error("Inference error: %s", e, exc_info=True)
        return 6

    out_json = json.dumps(output, ensure_ascii=False, indent=2)
    print(out_json)

    if args.output_json:
        try:
            Path(args.output_json).write_text(out_json, encoding="utf-8")
            logger.info("Saved predictions to: %s", Path(args.output_json).resolve())
        except Exception as e:
            logger.error("Failed to write output_json: %s", e)
            return 2

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e: 
        logging.getLogger(LOGGER_NAME).error("Unexpected failure: %s", e, exc_info=True)
        sys.exit(1)
