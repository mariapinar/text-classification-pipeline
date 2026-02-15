"""Evaluation metric computation and artifact generation utilities.
Computes classification metrics, confusion matrices, and saves evaluation artifacts used by training and reporting.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import List, Optional, Sequence
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


class EvaluationError(ValueError):
    """Raised when evaluation metrics cannot be computed."""

@dataclass(frozen=True)
class MetricsConfig:
    """
    Configuration object controlling which metrics to compute and how.

    Attributes:
      average: Averaging strategy passed to sklearn's `f1_score` (e.g.,
        "macro", "micro", or "weighted"). Use "macro" by default to treat
        each class equally when computing the F1 score.
      include_accuracy: Whether to include accuracy in the returned dict.
      include_macro_f1: Whether to include F1 (using the configured average).

    This dataclass is lightweight and intended to be extended if more metrics
    or configuration options are required by the project.
    """
    average: str = "macro"      # "macro", "micro", "weighted"
    include_accuracy: bool = True
    include_macro_f1: bool = True

def _ensure_same_length(y_true: Any, y_pred: Any) -> None:
    """Raise EvaluationError if y_true and y_pred do not share the same length."""
    try:
        n_true = len(y_true)
        n_pred = len(y_pred)
    except Exception as e:
        raise EvaluationError("y_true and y_pred must be sized sequences.") from e

    if n_true != n_pred:
        raise EvaluationError(f"y_true and y_pred must have the same length (got {n_true} vs {n_pred}).")


def _as_numpy_labels(
    y_true: Any,
    y_pred: Any,
    *,
    dtype: Optional[type] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert labels to numpy arrays and validate equal length.

    dtype=None keeps original types (useful for accuracy/F1 when labels may be strings).
    dtype=int forces integer labels (useful for confusion matrix/report).

    Parameters:
      y_true: Ground-truth labels (array-like).
      y_pred: Predicted labels (array-like).
      dtype: Optional type to coerce labels to (e.g., int).

    Returns:
      A tuple of numpy arrays (y_true_arr, y_pred_arr).

    Raises:
      EvaluationError: If input lengths differ or inputs cannot be coerced.
    """
    _ensure_same_length(y_true, y_pred)

    try:
        y_true_arr = np.asarray(y_true, dtype=dtype) if dtype is not None else np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred, dtype=dtype) if dtype is not None else np.asarray(y_pred)
    except Exception as e:
        kind = "integer" if dtype is int else "numpy"
        raise EvaluationError(f"Labels must be coercible to {kind} arrays.") from e

    return y_true_arr, y_pred_arr

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: Optional[MetricsConfig] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics from arrays of true and predicted labels.

    Parameters:
      y_true: Ground-truth labels (array-like of ints/strings). Cast to numpy.
      y_pred: Predicted labels (array-like of ints/strings). Cast to numpy.
      cfg: Optional `MetricsConfig` controlling which metrics and averaging.

    Returns:
      A dictionary mapping metric names to float values (e.g., {"accuracy": 0.9}).

    Raises:
      EvaluationError: If input lengths differ or other preconditions fail.

    Notes:
      - The labels may be integers or strings, but both arrays must have the
        same length. The F1 score uses `sklearn.metrics.f1_score` with the
        averaging strategy configured in `cfg`.
    """
    if cfg is None:
        cfg = MetricsConfig()

    y_true_arr, y_pred_arr = _as_numpy_labels(y_true, y_pred, dtype=None)
    
    out: dict[str, float] = {}

    if cfg.include_accuracy:
        out["accuracy"] = float(accuracy_score(y_true_arr, y_pred_arr))
    if cfg.include_macro_f1:
        out["macro_f1"] = float(f1_score(y_true_arr, y_pred_arr, average=cfg.average))

    return out


def hf_compute_metrics(eval_pred, cfg: Optional[MetricsConfig] = None) -> dict[str, float]:
    """
    Hugging Face `Trainer`-compatible wrapper to compute metrics from eval outputs.

    Parameters:
      eval_pred: Tuple (logits, labels) as provided by HF Trainer's evaluation.
      cfg: Optional `MetricsConfig` to control which metrics are computed.

    Returns:
      A dict of metric name -> float values suitable for logging by HF Trainer.

    Notes:
      - `logits` are expected to be a 2D array (num_examples x num_classes).
      - Predictions are derived via `argmax` along the last axis to obtain class ids.
      - This function delegates to `compute_classification_metrics` for actual
        computation and consistent handling of metric configuration.
    """
    try:
        logits, labels = eval_pred
    except Exception as e:
        raise EvaluationError("eval_pred must be (logits, labels).") from e

    if logits.ndim < 2:
        raise EvaluationError("Logits must be at least 2D (N, num_classes).")
    
    preds = np.argmax(logits, axis=-1)
    return compute_classification_metrics(labels, preds, cfg=cfg)

@dataclass(frozen=True)
class EvalArtifacts:
    """
    Container for evaluation artifacts saved to disk.

    Attributes:
      confusion_matrix: Numpy array representing the confusion matrix counts.
      report: The classification report dictionary (sklearn format, suitable for JSON).
      cm_png_path: Path to the confusion matrix visualization (HTML/PNG) file.
      report_json_path: Path to the saved classification report JSON file.
    """
    confusion_matrix: np.ndarray
    report: dict
    cm_html_path: Optional[Path] #metrics visualization path optional
    report_json_path: Optional[Path] #metrics visualization path optional


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_labels: Optional[int] = None,
) -> np.ndarray:
    """
    Compute a confusion matrix for integer class IDs.

    Parameters:
      y_true: Sequence of true integer class ids.
      y_pred: Sequence of predicted integer class ids.
      num_labels: Optional number of labels; if provided, the matrix will be
                  square with shape (num_labels, num_labels) and include rows/cols
                  for labels that may not appear in the inputs.

    Returns:
      A 2D numpy array `cm` where `cm[i, j]` counts examples with true label i
      predicted as j.

    Raises:
      EvaluationError: If input lengths differ or inputs cannot be coerced to ints.
    """
    y_true_arr, y_pred_arr = _as_numpy_labels(y_true, y_pred, dtype=int)

    labels = list(range(int(num_labels))) if num_labels is not None else None
    return confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

def compute_classification_report_dict(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    id2label: Optional[dict[int, str]] = None,
    digits: int = 4,
) -> dict:
    """
    Compute a sklearn-style classification report and return it as a dict.

    Parameters:
      y_true: Sequence of true integer class ids.
      y_pred: Sequence of predicted integer class ids.
      id2label: Optional mapping from integer ids to human-readable label names.
      digits: Number of decimal digits to include for floating metrics.

    Returns:
      A dictionary in the format produced by `sklearn.metrics.classification_report`
      with entries for each class and aggregated metrics (accuracy, macro avg, etc.).

    Raises:
      EvaluationError: If input lengths differ or inputs cannot be coerced to ints.

    Notes:
      - If `id2label` is provided, the function ensures `target_names` are ordered
        by label id (0..N-1) so the report maps correctly to class indices.
      - `zero_division=0` is used to avoid exceptions when classes have no
        predicted members; this reports 0.0 for precision/recall in such cases.
    """
    y_true_arr, y_pred_arr = _as_numpy_labels(y_true, y_pred, dtype=int)

    target_names = None
    if id2label:
        # Ensure target_names are in index order 0..N-1
        n = max(id2label.keys()) + 1
        target_names = [id2label.get(i, str(i)) for i in range(n)]

    return classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=target_names,
        output_dict=True,
        digits=int(digits),
        zero_division=0,
    )

def save_confusion_matrix_plotly(
    cm: np.ndarray,
    out_path: Path,
    labels: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
) -> Optional[Path]:
    """
    Save a confusion matrix visualization as an interactive Plotly HTML file.

    Parameters:
      cm: 2D numpy array confusion matrix (counts).
      out_path: Destination path for the HTML file to write.
      labels: Optional list of tick labels for rows/columns; if omitted, integer
              label ids ("0","1",...) are used.
      title: Title to display above the heatmap.

    Returns:
      The same `out_path` for convenience.

    Raises:
      EvaluationError: If `plotly` is not available or other I/O problems occur.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None  # optional dependency

    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = cm.shape[0]
    tick_labels = labels if labels is not None else [str(i) for i in range(n)]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=tick_labels,
            y=tick_labels,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Predicted label",
        yaxis_title="True label",
        yaxis_autorange="reversed",
        width=700,
        height=600,
    )

    fig.write_html(out_path)
    return out_path


def save_report_json(report: dict, out_path: Path) -> Path:
    """
    Persist a classification report dictionary to a JSON file.

    Parameters:
      report: Dictionary (sklearn-style classification report) to save.
      out_path: Destination JSON file path.

    Returns:
      The same `out_path` after writing.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def build_and_save_eval_artifacts(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    out_dir: str | Path,
    *,
    id2label: Optional[dict[int, str]] = None,
    digits: int = 4,
) -> EvalArtifacts:
    """
    Compute evaluation artifacts and save them to `out_dir`.

    The function computes a confusion matrix and a classification report,
    saves an interactive confusion matrix HTML file, and writes the report to
    JSON. It returns an `EvalArtifacts` dataclass containing the computed
    objects and paths to the saved files.

    Parameters:
      y_true: Sequence of true integer class ids.
      y_pred: Sequence of predicted integer class ids.
      out_dir: Directory where artifacts will be written.
      id2label: Optional mapping of class id -> label name for prettier outputs.
      digits: Number of decimal digits for the classification report.

    Returns:
      An `EvalArtifacts` instance holding the confusion matrix, report dict,
      and paths to the written HTML/JSON artifacts.

    Raises:
      EvaluationError: If metric computation fails due to input issues.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_labels = None
    label_names = None
    if id2label:
        num_labels = max(id2label.keys()) + 1
        label_names = [id2label.get(i, str(i)) for i in range(num_labels)]

    # Compute metrics
    cm = compute_confusion_matrix(y_true, y_pred, num_labels=num_labels)
    report = compute_classification_report_dict(y_true, y_pred, id2label=id2label, digits=digits)

    # Optional artifacts: failures here do not block overall eval
    cm_html= save_confusion_matrix_plotly(cm, out_dir / "confusion_matrix.html", labels=label_names)

    try:
        report_json = save_report_json(
            report, out_dir / "classification_report.json"
        )
    except OSError:
        # Disk write failed 
        report_json = None

    return EvalArtifacts(
        confusion_matrix=cm,
        report=report,
        cm_html_path=cm_html,
        report_json_path=report_json,
    )