"""Training helpers: argument builders, training loops, and error types.
Provides utilities to construct training arguments, run training/evaluation/test routines, and propagate training-related errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import inspect

import numpy as np

from datasets import Dataset
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed
from src.evaluation import MetricsConfig, hf_compute_metrics

class TrainingError(ValueError):
    """Raised when training or evaluation fails."""

@dataclass(frozen=True)
class TrainOutputs:
    """
    Container for outputs produced by a train/eval/test run.

    Attributes:
      best_model_dir: Path where the best model and tokenizer were saved.
      train_metrics: Metrics reported by the training loop (loss, etc.).
      eval_metrics: Validation metrics computed after training completes.
      test_metrics: Metrics computed on the held-out test set.
      test_y_true: Ground-truth labels from the test set (numpy array).
      test_y_pred: Predicted labels from the test set (numpy array).
    """
    best_model_dir: Path
    train_metrics: dict[str, float]
    eval_metrics: dict[str, float]
    test_metrics: dict[str, float]
    test_y_true: np.ndarray
    test_y_pred: np.ndarray


def _make_hf_dataset(encodings: dict[str, Any], labels: np.ndarray) -> Dataset:
    """
    Build a Hugging Face `Dataset` from token encodings and label arrays.

    Parameters:
      encodings: Tokenizer output (typically a mapping of lists such as
                 `{"input_ids": [...], "attention_mask": [...]}`).
      labels: Numpy array of integer labels (same length as the encoding lists).

    Returns:
      A `datasets.Dataset` object with fields for all encodings plus a
      `labels` column (labels are coerced to int).

    Raises:
      TrainingError: If required fields (e.g., `input_ids`) are missing.

    Notes:
      - This helper is lightweight and does not inspect sequence lengths; it
        assumes the tokenizer returned consistent-length lists for each field.
    """
    if "input_ids" not in encodings:
        raise TrainingError("Encodings must include 'input_ids'.")

    data = dict(encodings)
    data["labels"] = labels.astype(int).tolist()
    return Dataset.from_dict(data)


def _training_args_kwargs(**kwargs) -> dict[str, Any]:
    """
    Normalize and filter keyword arguments for `TrainingArguments` construction.

    Transformers has historically renamed or changed some argument names
    (e.g., `evaluation_strategy` vs. `eval_strategy`). This helper inspects
    the signature of `TrainingArguments.__init__` and adapts known renames
    and filters the provided kwargs to only those accepted by the installed
    Transformers version.

    Parameters:
      kwargs: Candidate keyword arguments intended for `TrainingArguments`.

    Returns:
      A filtered kwargs dict safe to pass to `TrainingArguments(**kwargs)`.
    """
    sig = inspect.signature(TrainingArguments.__init__)
    accepted = set(sig.parameters.keys())
    out: dict[str, Any] = {}

    # Handle known rename: evaluation_strategy -> eval_strategy
    if "evaluation_strategy" in kwargs and "evaluation_strategy" not in accepted and "eval_strategy" in accepted:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

    # Handle known rename: save_strategy is stable, logging_strategy is stable,
    # but we still filter to accepted keys just in case.
    for k, v in kwargs.items():
        if k in accepted:
            out[k] = v

    return out


def build_training_arguments(
    output_dir: str | Path,
    *,
    batch_size: int,
    learning_rate: float,
    epochs: int,
    weight_decay: float = 0.0,
    fp16: bool = False,
    dataloader_pin_memory: bool = False,
    seed: int = 42,
    evaluation_strategy: str = "epoch",
    save_strategy: str = "epoch",
    logging_strategy: str = "steps",
    logging_steps: int = 25,
    load_best_model_at_end: bool = True,
    metric_for_best_model: str = "macro_f1",
    greater_is_better: bool = True,
) -> TrainingArguments:
    """
    Construct a `TrainingArguments` object with sensible defaults and safety.

    Parameters:
      output_dir: Directory where checkpoints and the best model will be saved.
      batch_size: Per-device batch size for training and evaluation.
      learning_rate: Optimizer learning rate.
      epochs: Number of training epochs.
      weight_decay: Weight decay for optimizer.
      fp16: Use mixed precision training if True.
      dataloader_pin_memory: Pin memory in data loaders (platform-dependent).
      seed: Random seed for reproducibility.
      evaluation_strategy / save_strategy / logging_strategy: Strategy strings
          controlling when evaluation / saving / logging occur (e.g., "epoch").
      logging_steps: When logging_strategy is "steps", log every N steps.
      load_best_model_at_end: Whether to automatically load the best model
          at the end of training (requires `metric_for_best_model`).
      metric_for_best_model: Metric name used to determine the best model.
      greater_is_better: Whether a larger value of `metric_for_best_model` is better.

    Returns:
      An instance of `TrainingArguments` adapted to the installed
      Transformers version.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if batch_size <= 0:
        raise TrainingError("batch_size must be > 0.")
    if learning_rate <= 0:
        raise TrainingError("learning_rate must be > 0.")
    if epochs <= 0:
        raise TrainingError("epochs must be > 0.")
    if logging_steps <= 0:
        raise TrainingError("logging_steps must be > 0.")
    
    # NOTE:
    # Advanced training knobs (gradient accumulation, warmup, LR scheduling,
    # grad clipping) are intentionally left at Hugging Face defaults in this challenge
    # to keep the pipeline simple and reproducible.

    kwargs = dict(
        output_dir=str(out),
        per_device_train_batch_size=int(batch_size),
        per_device_eval_batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        num_train_epochs=float(epochs),
        weight_decay=float(weight_decay),
        fp16=bool(fp16),
        dataloader_pin_memory=bool(dataloader_pin_memory),
        seed=int(seed),
        evaluation_strategy=evaluation_strategy,
        save_strategy=save_strategy,
        logging_strategy=logging_strategy,
        logging_steps=int(logging_steps),
        load_best_model_at_end=bool(load_best_model_at_end),
        metric_for_best_model=str(metric_for_best_model),
        greater_is_better=bool(greater_is_better),
        save_total_limit=2,
        report_to=[],
    )

    return TrainingArguments(**_training_args_kwargs(**kwargs))

def _coerce_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

def train_eval_test(
    *,
    model: Any,
    tokenizer: Any,
    train_enc: dict[str, Any],
    val_enc: dict[str, Any],
    test_enc: dict[str, Any],
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    test_labels: np.ndarray,
    run_dir: str | Path,
    training_args: TrainingArguments,
) -> TrainOutputs:
    """
    Train a model, evaluate on validation and test sets, and save the best model.

    This is the standard training wrapper used by the pipeline. It performs the
    following steps:
      - set random seed for reproducibility (best-effort)
      - create HF `Dataset` objects from token encodings and label arrays
      - instantiate `Trainer` (with provided tokenizer and a padding collator)
      - run `trainer.train()` and collect training metrics
      - evaluate on the validation set and the held-out test set
      - save the final/best model and tokenizer to `run_dir/model`

    Parameters:
      model: HF PreTrainedModel instance to train.
      tokenizer: HF tokenizer instance (used by the collator and for saving).
      train_enc / val_enc / test_enc: Tokenizer output dicts for each split.
      train_labels / val_labels / test_labels: Numpy arrays of integer labels.
      run_dir: Directory where model artifacts and checkpoints will be stored.
      training_args: `TrainingArguments` controlling the training run.

    Returns:
      A `TrainOutputs` object containing the `best_model_dir` and metric
      dictionaries for training, validation, and test.

    Raises:
      TrainingError: If encodings are malformed or training/evaluation fail in a
                     way that should be surfaced to the pipeline.

    Notes:
      - Metrics are coerced to plain floats for ease of serialization.
      - If `training_args.load_best_model_at_end` is True, the trainer will
        already have the best model loaded into `trainer.model` at the end of
        training; we still call `trainer.save_model` to ensure artifacts are
        persisted at `run_dir/model`.
    """
    
    run_dir = Path(run_dir)
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    train_ds = _make_hf_dataset(train_enc, train_labels)
    val_ds = _make_hf_dataset(val_enc, val_labels)
    test_ds = _make_hf_dataset(test_enc, test_labels)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    metrics_cfg = MetricsConfig(average="macro")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=lambda p: hf_compute_metrics(p, cfg=metrics_cfg),
    )

    # Train
    try:
        train_result = trainer.train()
    except Exception as e:
        raise TrainingError(f"trainer.train() failed: {e}") from e

    try:
        eval_metrics_raw = trainer.evaluate(eval_dataset=val_ds)
    except Exception as e:
        raise TrainingError(f"trainer.evaluate(val) failed: {e}") from e

    try:
        test_metrics_raw = trainer.evaluate(eval_dataset=test_ds)
    except Exception as e:
        raise TrainingError(f"trainer.evaluate(test) failed: {e}") from e

    try:
        pred_out = trainer.predict(test_ds)
    except Exception as e:
        raise TrainingError(f"trainer.predict(test) failed: {e}") from e

    train_metrics = _coerce_metrics(train_result.metrics)
    eval_metrics = _coerce_metrics(eval_metrics_raw)
    test_metrics = _coerce_metrics(test_metrics_raw)

    # Save best model + tokenizer to run_dir/model
    # If load_best_model_at_end=True, trainer.model is best at end.
    trainer.save_model(str(model_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(model_dir))

    # Predict on test set for artifacts (confusion matrix / report)
    pred_out = trainer.predict(test_ds)
    test_y_true = np.asarray(pred_out.label_ids, dtype=int)
    test_y_pred = np.asarray(np.argmax(pred_out.predictions, axis=-1), dtype=int)

    return TrainOutputs(
        best_model_dir=model_dir,
        train_metrics=train_metrics,
        eval_metrics=eval_metrics,
        test_metrics=test_metrics,
        test_y_true=test_y_true,
        test_y_pred=test_y_pred,
    )
