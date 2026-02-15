"""Data loading, validation, and deterministic splitting utilities.
Handles dataset I/O, schema validation, and reproducible label mappings used by the ingestion step of training.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split


class DataError(ValueError):
    """Raised when the dataset cannot be loaded or does not meet expected schema."""


@dataclass(frozen=True)
class DatasetSplits:
    """Container for train/validation/test dataset splits with label mappings.
    
    Attributes:
        train: Training set DataFrame with 'text' and 'label' columns.
        val: Validation set DataFrame with 'text' and 'label' columns.
        test: Test set DataFrame with 'text' and 'label' columns.
        label2id: Mapping from label strings to integer IDs.
        id2label: Mapping from integer IDs back to label strings.
        metadata: Additional metadata about the dataset splits (e.g., hash, split ratios).
    """
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    label2id: dict[str, int]
    id2label: dict[int, str]
    metadata: dict[str, Any]


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """
    Compute the SHA256 hex digest of a file's contents.

    Parameters:
      path: Path or string pointing to the file to hash.
      chunk_size: Number of bytes to read at a time (keeps memory low for large files).

    Returns:
      Hexadecimal SHA256 digest string for the file contents.

    Raises:
      OSError or related exceptions if the file cannot be opened/read (propagated).
    """
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_excel(
    path: str | Path,
    sheet_name: str | int | None = 0,
    engine: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load an Excel file into a pandas DataFrame with basic validation.

    Parameters:
      path: Path or str pointing to an Excel file (.xlsx/.xls).
      sheet_name: Sheet index or name passed to pandas.read_excel (default 0).
      engine: Optional engine string (e.g., "openpyxl"); usually None is fine.

    Returns:
      A pandas DataFrame containing the loaded sheet's data.

    Raises:
      DataError: If the file is missing, has an unexpected extension, cannot be
                 read, or the loaded DataFrame is empty.
    """
    p = Path(path)
    if not p.exists():
        raise DataError(f"Dataset file not found: {p.resolve()}")
    if p.suffix.lower() not in {".xlsx", ".xls"}:
        raise DataError(f"Expected an Excel file (.xlsx/.xls), got: {p.name}")

    try:
        df = pd.read_excel(p, sheet_name=sheet_name, engine=engine)
    except Exception as e:
        raise DataError(f"Failed to read Excel file '{p.name}': {e}") from e

    if df is None or df.empty:
        raise DataError("Loaded dataset is empty.")
    return df

def _normalize_required_string_columns(
    df: pd.DataFrame, cols: Iterable[str]
) -> pd.DataFrame:
    """
    Normalize required string columns by coercing to string type, filling nulls,
    and stripping whitespace.
    Parameters:
      df: Input DataFrame to normalize (will not be modified in place).
      cols: Iterable of column names to normalize.
    Returns:
      A DataFrame with specified columns normalized to string type.
    """
    for col in cols:
        df[col] = df[col].astype("string").fillna("").str.strip()
    return df

def validate_and_clean_schema(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    id_col: str = "id",
    # parameters for later optional column handling if needed:
    #optional_numeric_cols: tuple[str, ...] = ("quantity", "price"), 
    #optional_text_cols: tuple[str, ...] = ("unit",),
) -> pd.DataFrame:
    """
    Validate and lightly clean a dataset DataFrame for training.

    Parameters:
      df: Input DataFrame to validate and clean (will not be modified in place).
      text_col: Name of the column containing text strings (default 'text').
      label_col: Name of the column containing label strings (default 'label').
      id_col: Optional ID column name; if present, coerced to nullable Int64.
      optional_numeric_cols: Tuple of numeric column names to coerce to floats
                             when present (nullable conversion with NaNs).
      optional_text_cols: Tuple of optional textual columns to coerce to strings.

    Returns:
      A cleaned DataFrame where required columns are string-typed, empty or
      null rows for text/label are removed, and optional columns are coerced
      if present.

    Raises:
      DataError: If required columns are missing or the dataset becomes empty
                 after dropping unusable rows.
    """
    required_cols = {text_col, label_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise DataError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    # Work on a copy to avoid side effects
    out = df.copy()

    # Normalise semantically required string columns
    out = _normalize_required_string_columns(out, (text_col, label_col))

    # Drop rows with empty text or label
    before = len(out)
    out = out[(out[text_col] != "") & (out[label_col] != "")]
    after = len(out)
    dropped = before - after
    if after == 0:
        raise DataError("After dropping empty text/label rows, dataset is empty.")
    if dropped > 0:
        # Silent: dropped columns may be logged elsewhere
        pass

    # # Coerce id to Int64 if present
    # if id_col in out.columns:
    #     out[id_col] = (pd.to_numeric(
    #         out[id_col], errors="coerce")
    #         .astype("Int64")
    #     )

    # # Optional numeric columns: coerce to floats (nullable)
    # for col in optional_numeric_cols:
    #     if col in out.columns:
    #         out[col] = pd.to_numeric(out[col], errors="coerce")

    # # Optional text columns: force to string (nullable)
    # for col in optional_text_cols:
    #     if col in out.columns:
    #         out[col] = out[col].astype("string")

    # Normalize label values
    out[label_col] = out[label_col].str.strip()

    return out


def build_label_mapping(labels: pd.Series) -> tuple[dict[str, int], dict[int, str]]:
    """
    Build deterministic mappings between label strings and integer IDs.

    Parameters:
      labels: A pandas Series containing label values (strings or values castable to str).

    Returns:
      A tuple (label2id, id2label) where:
        - label2id maps label string -> integer id
        - id2label maps integer id -> label string
    """
    unique = sorted(set(labels.astype(str).tolist()))
    label2id = {lbl: i for i, lbl in enumerate(unique)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    return label2id, id2label


def split_dataframe(
    df: pd.DataFrame,
    label_col: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a dataset DataFrame into train, validation, and test sets.

    Behavior and parameters:
      - df: DataFrame to split.
      - test_size: Fraction of the full dataset reserved for the test set.
      - val_size: Fraction of the full dataset reserved for the validation set.
                  If non-zero, the validation set is carved out of the training
                  portion (so the validation fraction of the training partition
                  is computed automatically).
      - label_col: Column name containing labels; used for stratification.
      - seed: Random seed for reproducible splits.
      - stratify: If True, will stratify splits on `label_col` to preserve
                  class proportions; set to False to disable stratification.

    Returns:
      A tuple (train_df, val_df, test_df) with indices reset (0..n-1).

    Raises:
      DataError: If sizes are out of bounds or sum of sizes >= 1.
    """
    if test_size <= 0 or test_size >= 1:
        raise DataError("Invalid split sizes: test_size must be in (0, 1).")
    if val_size < 0 or val_size >= 1:
        raise DataError("Invalid split sizes: val_size must be in [0, 1).")
    if test_size + val_size >= 1:
        raise DataError("Invalid split sizes: test_size + val_size must be < 1.")
    
    if label_col not in df.columns:
        raise DataError(f"Label column '{label_col}' not found in DataFrame.")

    if len(df) == 0:
        raise DataError("Cannot split an empty DataFrame.")
    
    y = df[label_col]

    # Check for stratification feasibility
    if stratify:
        class_counts = df[label_col].value_counts()
        if (class_counts < 2).any():
            raise DataError(
                "Stratified split requires at least 2 samples per class."
            )
    
    strat = y if stratify else None

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strat,
    )


    if val_size == 0:
        train, val = train_val, train_val.iloc[0:0].copy()
    else:
        # Convert validation fraction of full dataset into fraction of train_val
        val_ratio_within_trainval = val_size / (1.0 - test_size)

        y_tv = train_val[label_col]
        strat_tv = y_tv if stratify else None

        train, val = train_test_split(
            train_val,
            test_size=val_ratio_within_trainval,
            random_state=seed,
            stratify=strat_tv,
        )

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def get_basic_stats(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> dict[str, Any]:
    """
    Compute a small set of dataset statistics useful for logging and monitoring.

    Parameters:
      df: DataFrame to analyze.
      text_col: Column name containing text; used to compute average length.
      label_col: Column name containing labels; used for counts and distribution.

    Returns:
      A dict with keys: num_rows, num_labels, label_distribution, avg_text_len_chars.
    """
    return {
        "num_rows": int(len(df)),
        "num_labels": int(df[label_col].nunique()),
        "label_distribution": df[label_col].value_counts(dropna=False).to_dict(),
        "avg_text_len_chars": float(df[text_col].astype(str).str.len().mean()),
    }


def load_and_prepare_splits(
    source: str,
    hf_dataset_name: str,
    hf_subset: Optional[str],
    hf_split: Optional[str],
    path: str | Path,
    sheet_name: str | int | None = 0,
    text_col: str = "text",
    label_col: str = "label",
    id_col: str = "id",
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> DatasetSplits:
    """
    Load a dataset file and prepare labeled train/val/test splits and metadata.

    This convenience wrapper chains together the common pipeline steps:
      1) read the Excel file (via `load_excel`)
      2) validate and clean the schema (`validate_and_clean_schema`)
      3) build deterministic label mappings (`build_label_mapping`)
      4) split into train/val/test (`split_dataframe`)
      5) compute basic statistics and a file hash saved in metadata

    Parameters:
      path: Path to the Excel dataset file.
      sheet_name: Sheet to load from the Excel file.
      text_col: Column name for text values.
      label_col: Column name for labels.
      id_col: Optional ID column name.
      test_size: Fraction of the dataset to reserve for testing.
      val_size: Fraction of the dataset to reserve for validation (of full dataset).
      seed: Random seed for reproducibility.
      stratify: Whether to stratify splits by label distribution.

    Returns:
      A `DatasetSplits` dataclass containing train/val/test DataFrames, label
      mappings (label2id, id2label), and a metadata dictionary with split
      statistics and the SHA256 of the source file.

    Raises:
      DataError: If any step fails validation or loaded data are invalid.
    """
    if source == "huggingface":
        from datasets import load_dataset
        
        dataset = load_dataset(
            hf_dataset_name,
            hf_subset
        )
        df_raw = dataset[hf_split].to_pandas()

    elif source == "local":
        df_raw = load_excel(path=path, sheet_name=sheet_name)

    df = validate_and_clean_schema(df_raw, text_col=text_col, label_col=label_col, id_col=id_col)
    label2id, id2label = build_label_mapping(df[label_col])

    train, val, test = split_dataframe(
        df=df,
        label_col=label_col,
        test_size=test_size,
        val_size=val_size,
        seed=seed,
        stratify=stratify,
    )

    metadata = {
        "data_source": source,
        "sheet_name": sheet_name,
        "text_col": text_col,
        "label_col": label_col,
        "id_col": id_col,
        "seed": seed,
        "test_size": test_size,
        "val_size": val_size,
        "stratify": stratify,
        "stats_full": get_basic_stats(df, text_col=text_col, label_col=label_col),
        "stats_train": get_basic_stats(train, text_col=text_col, label_col=label_col),
        "stats_val": get_basic_stats(val, text_col=text_col, label_col=label_col) if len(val) else {},
        "stats_test": get_basic_stats(test, text_col=text_col, label_col=label_col),
    }
    if source == "huggingface":
        metadata["hf_dataset_name"] = hf_dataset_name
        metadata["hf_subset"] = hf_subset
        metadata["hf_split"] = hf_split
    elif source == "local":
        metadata["data_path"] = str(Path(path).resolve())
        metadata["data_sha256"] = compute_file_sha256(path)

    return DatasetSplits(
        train=train,
        val=val,
        test=test,
        label2id=label2id,
        id2label=id2label,
        metadata=metadata,
    )
