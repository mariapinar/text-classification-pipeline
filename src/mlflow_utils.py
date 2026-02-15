"""Small utilities for interacting with MLflow.

Used by training code to log parameters, metrics, and manage MLflow runs.
Keep orchestration policy (strict vs fail-soft) in the pipeline, not here.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Optional

import mlflow


def flatten_dict(d: Mapping[str, Any], parent_key: str = "", sep: str = ".") -> dict[str, Any]:
    """Flatten nested dictionaries into dotted keys: {'a': {'b': 1}} -> {'a.b': 1}.
    
    Parameters:
        d: Input dictionary.
        parent_key: Internal use only; do not set.
        sep: Separator between keys.

    Returns:
        Flattened dictionary.
    """
    items: dict[str, Any] = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, Mapping):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items


def safe_params(params: Mapping[str, Any], max_len: int = 250) -> dict[str, Any]:
    """Convert values into MLflow-friendly param values.

    - Keeps numeric and bool types as-is (better MLflow UI experience).
    - Converts other types to short strings.
    - Skips None values.

    Parameters:
        params: Input parameters.
        max_len: Maximum length of string parameters.

    Returns:
        Safe parameters.
    """
    out: dict[str, Any] = {}
    for k, v in params.items():
        if v is None:
            continue

        if isinstance(v, (int, float, bool)):
            out[k] = v
            continue

        if isinstance(v, str):
            out[k] = v if len(v) <= max_len else v[: max_len - 3] + "..."
            continue

        s = str(v)
        out[k] = s if len(s) <= max_len else s[: max_len - 3] + "..."
    return out


def log_params_from_config(cfg: Mapping[str, Any], *, max_len: int = 250) -> None:
    """Flatten and log config as MLflow parameters.

    Parameters:
        cfg: Configuration dictionary.
        max_len: Maximum length of string parameters.
    """
    flat = flatten_dict(cfg)
    mlflow.log_params(safe_params(flat, max_len=max_len))


def log_metrics(metrics: Mapping[str, float], prefix: str) -> None:
    """Log metrics under a prefix (e.g. 'train.loss', 'val.macro_f1').

    Parameters:
        metrics: Mapping of metric names to values.
        prefix: Prefix for metric names.
    """
    for k, v in metrics.items():
        if v is None:
            continue
        mlflow.log_metric(f"{prefix}.{k}", float(v))


@contextmanager
def mlflow_run(
    tracking_uri: str,
    experiment_name: str,
    run_name: str | None = None,
    *,
    nested: bool = False,
    tags: Optional[Mapping[str, str]] = None,
) -> Iterator[str]:
    """Context manager that starts and ends an MLflow run.

    Raises whatever MLflow raises; caller decides whether to be strict or fail-soft.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run(run_name=run_name, nested=nested)
    try:
        if tags:
            mlflow.set_tags(dict(tags))
        yield run.info.run_id
    finally:
        mlflow.end_run()
