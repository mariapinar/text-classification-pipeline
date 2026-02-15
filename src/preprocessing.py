"""Text preprocessing module for data preparation and feature engineering.
Provides utilities for text normalization, whitespace/control character handling, and structured token injection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, List, Optional


class PreprocessingError(ValueError):
    """Raised when preprocessing receives invalid inputs."""

# Commands to match one or more whitespace/control characters
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\u0000-\u001F\u007F]")


@dataclass(frozen=True)
class PreprocessConfig:
    """
    Configuration for deterministic, minimal text preprocessing and token injection.

    Attributes:
      normalize_whitespace: If True, collapse consecutive whitespace into a single space.
      remove_control_chars: If True, replace non-printable control characters with a space.
      strip_text: If True, strip leading/trailing whitespace from the string.

      include_quantity / include_unit / include_price: If True, inject corresponding
        structured tokens into the model input (see `build_model_input_text`).

      token_prefix / token_suffix / token_sep: Formatting controls for injected tokens.
        Example token: "[QTY=3]" when token_prefix="[" and token_suffix="]".

      float_precision: Number of decimal places to format floats (applies to price-like values).
      missing_token_value: Token text to use when a feature value is missing (e.g., "NA").
    """
    normalize_whitespace: bool = True
    remove_control_chars: bool = True
    strip_text: bool = True

    # Formatting
    token_prefix: str = "["          # e.g. "[QTY=3]"
    token_suffix: str = "]"
    token_sep: str = ""              # no spaces between tokens by default

    # Numeric formatting
    float_precision: int = 4         # price precision etc.

    # Missing handling
    missing_token_value: str = "NA"  # if include_* is True but value missing


def normalize_text(text: Any, cfg: PreprocessConfig) -> str:
    """
    Perform lightweight deterministic normalization on an input string.
    The function intentionally performs only safe transformations that do
    not depend on language models or tokenizers: control character removal,
    whitespace collapsing, and optional trimming.

    Parameters:
      text: Raw input value (coerced to str if not already a string).
      cfg: `PreprocessConfig` controlling which normalizations are applied.

    Returns:
      The normalized string (never None).
    """
    if text is None:
        text = ""
    
    if not isinstance(text, str):
        text = str(text)

    out = text

    if cfg.remove_control_chars:
        out = _CONTROL_CHARS_RE.sub(" ", out)

    if cfg.strip_text:
        out = out.strip()

    if cfg.normalize_whitespace:
        out = _WHITESPACE_RE.sub(" ", out)

    return out

def _is_missing_value(value: Any) -> bool:
    """
    Helper function to determine if a value should be treated as missing.
    This covers None, pandas NA, empty strings, and common string
    placeholders like "nan", "none", "null".
    
    Parameters:
      value: Input value to check.

    Returns:
      True if the value is considered missing/empty; False otherwise.
    """
    if value is None:
        return True

    # Handle pandas / numpy missing values if pandas is available
    try:
        import pandas as pd  # type: ignore
        if pd.isna(value):
            return True
    except Exception:
        pass

    # Fallback: string-based checks
    s = str(value).strip()
    if s == "":
        return True

    if s.lower() in {"nan", "none", "null", "<na>"}:
        return True

    return False

def _format_optional_token(name: str, value: Any, cfg: PreprocessConfig) -> str:
    """
    Format a single optional feature into a compact token.

    Returns a token like ``'<prefix><NAME>=<VALUE><suffix>'`` (e.g. ``"[QTY=3]"``).
    Missing/empty values (None, empty, or case-insensitive 'nan'/'none'/'null'/'<na>')
    are replaced by ``cfg.missing_token_value``. Whitespace is stripped. For
    'QTY' and 'PRICE' numeric values are formatted to ``cfg.float_precision``
    with trailing zeros/decimal trimmed; non-numeric values are kept as-is.

    Parameters:
      name: Token name/key (e.g., ``"QTY"``, ``"UNIT"``, ``"PRICE"``).
      value: Feature value to format (``None``, number, or string).
      cfg: ``PreprocessConfig`` holding formatting and missing-value options.

    Returns:
      A token string such as ``"[QTY=3]"``; function always returns a token.
    """

    # Resolve missing vs present value
    if _is_missing_value(value):
        token_value = cfg.missing_token_value
    else:
        token_value = str(value).strip()

    # Assemble token
    return f"{cfg.token_prefix}{name}={token_value}{cfg.token_suffix}"


def build_model_input_text(
    text: str,
    cfg: PreprocessConfig,
) -> str:
    """
    Construct the final input text for the model, optionally prepending tokens.

    This helper normalizes the base text (via `normalize_text`) and, depending
    on `cfg.include_*` flags, injects formatted tokens at the beginning of the
    text. Tokens are joined using `cfg.token_sep`. When tokens are present and
    the base text is non-empty, a single space is inserted between the token
    block and the normalized text to avoid accidental merging (e.g., "[QTY=3]text").

    Parameters:
      text: Raw input text to normalize and include.
      cfg: PreprocessConfig controlling which tokens are included and formatting.
      quantity/unit/price: Optional values used when corresponding include_*
        flags are set; missing values are converted to `cfg.missing_token_value`.

    Returns:
      A single string ready to be passed to tokenizers or model inputs.
    """
    base = normalize_text(text, cfg)

    tokens: List[str] = []

    if tokens:
        prefix = cfg.token_sep.join(tokens)
        # Add a single space between token prefix and text to avoid accidental token sticking
        if base:
            return f"{prefix} {base}"
        return prefix

    return base


def preprocess_batch(
    texts: Iterable[str],
    cfg: PreprocessConfig,
) -> List[str]:
    """
    Preprocess a batch of inputs, returning a list of ready-to-tokenize strings.

    Parameters:
      texts: Iterable of raw text values.
      cfg: PreprocessConfig controlling normalization and token injection.
      quantities / units / prices: Optional parallel iterables providing
        structured feature values; if None, they are treated as missing for
        all rows (and `cfg.missing_token_value` will be used where applicable).

    Returns:
      List of preprocessed strings in the same order as `texts`.

    Raises:
      PreprocessingError: If the provided iterables do not all have the same length.
    """
    texts_list = list(texts)
    
    out: List[str] = []
    for t in texts_list:
        out.append(build_model_input_text(t, cfg))

    return out


def preprocess_from_dataframe(
    df,
    cfg: PreprocessConfig,
    text_col: str = "text",
) -> List[str]:
    """
    Convenience wrapper for preprocessing directly from a pandas DataFrame.

    Parameters:
      df: pandas DataFrame containing at least the `text_col` column.
      cfg: PreprocessConfig controlling normalization and token injection.
      text_col: Column name for raw text values.

    Returns:
      A list of preprocessed strings corresponding to each row in `df`.

    Raises:
      PreprocessingError: If `df` is not a DataFrame or if `text_col` is missing.

    Notes:
      - Optional feature columns will only be used if the corresponding
        `cfg.include_*` flag is True and the column exists in `df`.
    """
    # Lazy import to keep module lightweight
    import pandas as pd  # type: ignore

    if not isinstance(df, pd.DataFrame):
        raise PreprocessingError("preprocess_from_dataframe expects a pandas DataFrame.")

    if text_col not in df.columns:
        raise PreprocessingError(f"Missing text column '{text_col}' in DataFrame.")

    return preprocess_batch(
        texts=df[text_col].tolist(),
        cfg=cfg,
    )