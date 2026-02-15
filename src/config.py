"""Lightweight configuration helpers for loading, parsing, and validating YAML configs and overrides.
Resolves CLI overrides and validates runtime configuration for training and inference.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from collections.abc import Mapping, MutableMapping
import copy
import json

import yaml


class ConfigError(ValueError):
    """Raised when configuration is missing required fields or is invalid."""

# ---- schema definition for required keys in each config section. 
# This is used by validate_config to ensure all necessary fields are present.
REQUIRED_KEYS: dict[str, list[str]] = {
        "project": [
            "seed",
            "output_dir",
        ],
        "data": [
            "source",
            "hf_dataset_name",
            #"hf_subset",
            #"hf_split",
            "path",
            "text_col",
            "label_col",
            #"id_col",
            "test_size",
            "val_size",
            #"stratify",
        ],
        "preprocess": [
            #"normalize_whitespace",
            #"remove_control_chars",
            #"strip_text",
            #"float_precision",
            #"missing_token_value",
        ],
        "model": [
            "base_model_name",
            "max_length",
            #"use_fast_tokenizer",
            #"padding",
        ],
        "train": [
            "batch_size",
            "learning_rate",
            "epochs",
            #"weight_decay",
            #"fp16",
            #"dataloader_pin_memory",
            #"metric_for_best_model",
        ],
        "mlflow": [
            "enabled",
            "tracking_uri",
            #"experiment_name",
            #"run_name",
        ],
    }


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """
    Load a YAML configuration file from disk and return it as a dictionary.

    Parameters:
      path: Path or string pointing to a YAML file (.yml or .yaml).

    Returns:
      A dictionary with the parsed YAML content. If the file is empty, an empty
      dict is returned.

    Raises:
      ConfigError: If the file does not exist, has an unsupported extension,
                   or the top-level YAML value is not a mapping (dict).
    """
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"Config file not found: {p.resolve()}")
    if p.suffix.lower() not in {".yml", ".yaml"}:
        raise ConfigError(f"Config file must be .yml/.yaml: {p.name}")

    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ConfigError("Top-level YAML must be a mapping (dict).")

    return cfg


def get_required(cfg: Mapping[str, Any], path: Iterable[str]) -> Any:
    """
    Retrieve a required nested configuration value.

    Args:
        cfg: Configuration mapping to traverse.
        path: Iterable of nested keys (e.g. ("train", "batch_size")).

    Returns:
        The value at the specified nested path.

    Raises:
        ConfigError:
            - If the path is empty
            - If a required key is missing
            - If traversal encounters a non-dict value
    """
    parts = list(path)
    if not parts:
        raise ConfigError("Config path cannot be empty.")

    cur: Any = cfg
    prefix: list[str] = []

    for k in parts:
        prefix.append(k)

        if not isinstance(cur, Mapping):
            raise ConfigError(
                f"Cannot descend into '{'.'.join(prefix[:-1])}': "
                f"expected dict, found {type(cur).__name__}."
            )

        if k not in cur:
            raise ConfigError(
                f"Missing required config key: {'.'.join(prefix)}"
            )

        cur = cur[k]

    return cur


def get_optional(cfg: Mapping[str, Any], path: Iterable[str], default: Any = None) -> Any:
    """Return cfg[path...] or default if missing/invalid.

    Parameters:
      cfg: Configuration mapping to traverse.
      path: Iterable of nested keys (e.g. ("train", "batch_size")).
      default: Value to return if the path is missing.

    Returns:
        The value at the specified nested path or `default` if not found.
    """
    cur: Any = cfg
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def _parse_scalar(value: str) -> Any:
    """
    Parse a scalar string into the most suitable Python type.

    This helper tries to interpret common scalar values encoded as strings:
      - booleans: "true"/"false" -> True/False
      - null: "null"/"none" -> None
      - integers: "3" -> 3 (but keeps strings with leading zeroes like "0123")
      - floats: "0.1" -> 0.1
      - JSON arrays/objects: "[1,2]" or "{\"a\":1}" -> parsed list/dict
      - anything else -> original stripped string

    Parameters:
      value: Raw scalar string to parse.

    Returns:
      The parsed Python value (bool/int/float/list/dict/None/str).
    """
    v = value.strip()

    low = v.lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"none", "null"}:
        return None

    # Possible integer
    try:
        if v.startswith("0") and len(v) > 1 and v[1].isdigit():
            # keep strings like "0123" as strings
            raise ValueError
        return int(v)
    except ValueError:
        pass

    # Possible float
    try:
        return float(v)
    except ValueError:
        pass

    # Possible json list/dict
    # Allows overrides like: --override data.labels='["A","B"]'
    if (v.startswith("[") and v.endswith("]")) or (v.startswith("{") and v.endswith("}")):
        try:
            return json.loads(v)
        except Exception:
            # fall back to raw string
            return v

    return v


def parse_overrides(override_args: Iterable[str]) -> list[tuple[list[str], Any]]:
    """
    Parse command-line style override strings into (path, value) tuples.

    Each override should be of the form "dot.separated.key=value". The left
    side is split on dots to create a list that represents the nested path in
    the config mapping, and the right side is parsed with _parse_scalar to get
    the corresponding Python value.

    Parameters:
      override_args: Iterable of override strings, e.g. ["train.batch_size=32"].

    Returns:
      A list of tuples where the first element is the key path as a list of
      strings and the second is the parsed value.

    Raises:
      ConfigError: If an override string is malformed (missing '=') or has an
                   empty key/path.

    Example:
      "train.batch_size=32" -> (["train","batch_size"], 32)
    """
    parsed: list[tuple[list[str], Any]] = []
    for raw in override_args:
        if raw is None:
            continue
        s = raw.strip()
        if not s:
            continue
        if "=" not in s:
            raise ConfigError(
                f"Invalid override format '{raw}'. Expected format: section.key=value"
            )
        key, value = s.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"Invalid override '{raw}': empty key.")
        path = [k for k in key.split(".") if k]
        if not path:
            raise ConfigError(f"Invalid override '{raw}': empty key path.")
        parsed.append((path, _parse_scalar(value)))
    return parsed


def _shortcuts_to_overrides(cli_shortcuts: dict[str, Any] | None = None) -> list[tuple[list[str], Any]]:
    """
    Convert a `cli_shortcuts` mapping (dotted keys -> values) into the
    parsed override format used by `apply_overrides` (list of (path_list, value)).

    Parameters:
      cli_shortcuts: Optional mapping of dotted keys to values.

    Returns:
      A list of (path_list, value) tuples where path_list is a list of nested

    Example: {"data.path": "data.xlsx"} -> [(["data","path"], "data.xlsx")]
    """
    out: list[tuple[list[str], Any]] = []
    if not cli_shortcuts:
        return out
    for dotted_key, value in cli_shortcuts.items():
        if value is None:
            continue
        out.append((dotted_key.split("."), value))
    return out


def apply_overrides(cfg: Mapping[str, Any], overrides: list[tuple[list[str], Any]]) -> dict[str, Any]:
    """
    Apply parsed overrides to a configuration mapping and return a new mapping.

    Parameters:
      cfg: Original configuration mapping.
      overrides: List of (path_list, value) tuples where path_list is a list
                 of nested keys, e.g. ["train", "batch_size"].

    Returns:
      A new config dict with the overrides applied (original `cfg` is unchanged).

    Raises:
      ConfigError: If the code attempts to descend into a non-dict value while
                   traversing the provided path.
    """
    new_cfg: dict[str, Any] = copy.deepcopy(dict(cfg))

    for path, value in overrides:
        if not path:
            raise ConfigError("Override path cannot be empty.")
        
        cur: MutableMapping[str, Any] = new_cfg
        for k in path[:-1]:
            if k not in cur or cur[k] is None:
                cur[k] = {}
            child = cur[k]
            if not isinstance(child, dict):
                prefix = ".".join(path[:-1])
                full = ".".join(path)
                raise ConfigError(
                    f"Cannot set '{full}': '{prefix}' is {type(child).__name__}, expected dict."
                )
            cur = child
        cur[path[-1]] = value

    return new_cfg

def _get_int_required(cfg: Mapping[str, Any], path: Iterable[str]) -> int:
    """
    Docstring for _get_int_required.
    Retrieve a required integer configuration value.

    Parameters:
        cfg: Configuration mapping to traverse.

    Returns:
        The integer value at the specified nested path.
    """
    try:
        v = int(get_required(cfg, path))
    except (TypeError, ValueError):
        raise ConfigError(f"{'.'.join(path)} must be an integer.")
    return v


def _get_float_required(cfg: Mapping[str, Any], path: Iterable[str]) -> float:
    """
    Retrieve a required float configuration value.

    Parameters:
        cfg: Configuration mapping to traverse.
        
    Returns:
        The float value at the specified nested path.
    """
    try:
        v = float(get_required(cfg, path))
    except (TypeError, ValueError):
        raise ConfigError(f"{'.'.join(path)} must be numeric.")
    return v


def validate_config(cfg: Mapping[str, Any]) -> None:
    """
    Perform lightweight validation checks on a resolved configuration. 
    The function ensures that required keys are present and that core numeric 
    parameters fall within sensible ranges. 

    Parameters: 
        cfg: The resolved configuration mapping to validate. 
    Raises: 
        ConfigError: If required keys are missing or numeric constraints are 
        violated (e.g., invalid train batch size, epoch count, or data split proportions).
    """

    # required keys
    for section, keys in REQUIRED_KEYS.items():
        for key in keys:
            get_required(cfg, (section, key))

    # data split constraints
    test_size = _get_float_required(cfg, ("data", "test_size"))
    val_size = _get_float_required(cfg, ("data", "val_size"))

    if not (0.0 < test_size < 1.0):
        raise ConfigError("data.test_size must be in (0, 1).")
    if not (0.0 <= val_size < 1.0):
        raise ConfigError("data.val_size must be in [0, 1).")
    if test_size + val_size >= 1.0:
        raise ConfigError("data.test_size + data.val_size must be < 1.")

    # model constraints
    max_length = _get_int_required(cfg, ("model", "max_length"))
    if max_length <= 0:
        raise ConfigError("model.max_length must be > 0.")

    # training constraints
    bs = _get_int_required(cfg, ("train", "batch_size"))
    if bs <= 0:
        raise ConfigError("train.batch_size must be > 0.")

    epochs = _get_int_required(cfg, ("train", "epochs"))
    if epochs <= 0:
        raise ConfigError("train.epochs must be > 0.")

    lr = _get_float_required(cfg, ("train", "learning_rate"))
    if lr <= 0.0:
        raise ConfigError("train.learning_rate must be > 0.")

    wd = get_optional(cfg, ("train", "weight_decay"), 0.0)
    if wd is not None and wd < 0.0:
        raise ConfigError("train.weight_decay must be >= 0.")



def load_resolved_config(
    config_path: str | Path,
    override_args: Iterable[str] = (),
    cli_shortcuts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Load and resolve a configuration file with optional CLI-provided overrides.

    The resolution order is:
      1) YAML file contents
      2) CLI shortcuts (a mapping of dotted keys -> values)
      3) explicit overrides (strings like "a.b=1") parsed by parse_overrides

    Parameters:
      config_path: Path to the base YAML configuration file.
      override_args: Iterable of override strings (see parse_overrides).
      cli_shortcuts: Optional mapping of dotted keys to values (typically
                     coming from parsed short CLI flags) that will be applied
                     before the explicit overrides.

    Returns:
      The fully resolved configuration mapping.

    Raises:
      ConfigError: If the YAML is missing required fields or overrides are
                   malformed; validation is run before returning the config.
    """
    cfg = load_yaml_config(config_path)

    cfg = apply_overrides(cfg, _shortcuts_to_overrides(cli_shortcuts))

    parsed = parse_overrides(override_args)
    cfg = apply_overrides(cfg, parsed)

    validate_config(cfg)
    return cfg


def save_config_yaml(cfg: dict[str, Any], path: str | Path) -> None:
    """
    Persist a configuration mapping to a YAML file on disk.

    This helper ensures the parent directory exists and writes the YAML using
    `yaml.safe_dump` while preserving insertion order (no key sorting).

    Parameters:
      cfg: Configuration mapping to save.
      path: Destination file path (.yml/.yaml recommended).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


@dataclass(frozen=True)
class Config:
    """
    Immutable container for a resolved configuration with convenience helpers.

    Attributes:
      data: The underlying resolved config mapping.
      source_path: The file path from which the config was loaded (if applicable).
    """
    data: dict[str, Any]
    source_path: Path

    @classmethod
    def from_yaml(
        cls,
        config_path: str | Path,
        override_args: Iterable[str] = (),
        cli_shortcuts: dict[str, Any] | None = None,
    ) -> "Config":
        """
        Create a Config instance by loading and resolving a YAML config file.

        Parameters:
          config_path: Path to the YAML config file to load.
          override_args: Iterable of override strings (see parse_overrides).
          cli_shortcuts: Optional mapping of dotted keys to values that will be
                         applied before explicit overrides.

        Returns:
          A frozen `Config` object containing the resolved configuration and
          the source path.

        Raises:
          ConfigError: If the loaded configuration fails validation.
        """
        path = Path(config_path)
        cfg = load_resolved_config(config_path, override_args=override_args, cli_shortcuts=cli_shortcuts)
        return cls(data=cfg, source_path=path)

    
    def get(self, dotted_key: str, default: Any = None) -> Any:
        """
        Retrieve a nested configuration value using dot-notation.

        Parameters:
          dotted_key: A dot-separated key path, e.g. "train.batch_size".
          default: Value to return if the key path is not present.

        Returns:
          The value at the specified nested path or `default` if not found.
        """
            
        return get_optional(self.data, dotted_key.split("."), default)

    def to_dict(self) -> dict[str, Any]:
        """
        Return a deep-copied dictionary of the resolved configuration.

        Use this to obtain a mutable copy of the config for inspection or
        programmatic modification without affecting the frozen `Config` object.
        """
        return copy.deepcopy(self.data)

    def save(self, path: str | Path) -> None:
        """
        Persist the resolved config to the given file path as YAML.

        Parameters:
          path: Destination file path where the YAML will be written.
        """
        save_config_yaml(self.data, path)