"""Helpers to create and manage Hugging Face tokenizer, model, and configuration artifacts.
Used to build deterministic model artifacts for training and to load components for inference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
from collections.abc import Sequence

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
) 


class ModelingError(ValueError):
    """Raised when tokenizer/model/config cannot be initialized."""


@dataclass(frozen=True)
class ModelArtifacts:
    """
    Dataclass holding tokenizer, model, and config artifacts.
    Attributes:
      tokenizer: Hugging Face tokenizer instance.
      model: Hugging Face model instance.
      hf_config: Hugging Face configuration instance.
    """
    tokenizer: Any
    model: Any
    hf_config: Any


def create_hf_config(
    base_model_name: str,
    label2id: dict[str, int],
    id2label: dict[int, str],
    num_labels: Optional[int] = None,
) -> Any:
    """
    Create a Hugging Face configuration object for sequence classification.

    This helper loads the base model configuration and injects deterministic
    label mappings (label2id / id2label) and `num_labels`. Using deterministic
    mappings ensures consistent label ordering across runs and machines.

    Parameters:
      base_model_name: HF model identifier to load the base config from.
      label2id: Mapping of label string -> integer id.
      id2label: Mapping of integer id -> label string.
      num_labels: Optional override for the number of labels (defaults to len(label2id)).

    Returns:
      A Hugging Face `PretrainedConfig`-like object with `num_labels`,
      `label2id`, and `id2label` set.

    Raises:
      ModelingError: If loading the base config fails for any reason.
    """
    try:
        cfg = AutoConfig.from_pretrained(base_model_name)
    except Exception as e:
        raise ModelingError(f"Failed to load HF config from '{base_model_name}': {e}") from e

    if num_labels is None:
        num_labels = len(label2id)
    
    if len(label2id) != len(id2label):
        raise ModelingError(
            f"label2id and id2label sizes do not match: "
            f"{len(label2id)} vs {len(id2label)}."
        )

    cfg.num_labels = int(num_labels)
    cfg.label2id = {str(k): int(v) for k, v in label2id.items()}
    cfg.id2label = {int(k): str(v) for k, v in id2label.items()}

    return cfg


def create_tokenizer(
    base_model_name: str,
    use_fast: bool = True,
) -> Any:
    """
    Load a Hugging Face tokenizer with sensible defaults.

    Parameters:
      base_model_name: HF model identifier to load tokenizer from.
      use_fast: Whether to prefer the fast Rust-based tokenizer (default True).

    Returns:
      A tokenizer instance (e.g., `PreTrainedTokenizerFast` or similar).

    Raises:
      ModelingError: If the tokenizer cannot be loaded.

    Notes:
      - Some tokenizers do not define a pad token. If a pad token is missing
        but an `eos_token` exists, we set `pad_token` to `eos_token` as a
        practical fallback to allow batching.
    """
    try:
        tok = AutoTokenizer.from_pretrained(base_model_name, use_fast=use_fast)
    except Exception as e:
        raise ModelingError(f"Failed to load tokenizer from '{base_model_name}': {e}") from e

    # Ensure a pad token exists so downstream collators/batching work reliably.
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token # end of sequence as padding fallback

    return tok


def create_model(
    base_model_name: str,
    hf_config: Any,
) -> Any:
    """
    Load a Hugging Face sequence classification model with a custom config.

    Parameters:
      base_model_name: HF model identifier to load pretrained weights from.
      hf_config: A HF config object (e.g., returned by `create_hf_config`).

    Returns:
      A `PreTrainedModel` instance ready for fine-tuning.

    Raises:
      ModelingError: If loading the pretrained model fails.
    """
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            config=hf_config,
        )
        try:
            for param in model.distilbert.parameters():
                param.requires_grad = False

        except Exception as e:
            raise ModelingError(f"Failed to freeze base model parameters: {e}") from e
        
    except Exception as e:
        raise ModelingError(f"Failed to load model from '{base_model_name}': {e}") from e

    return model


def build_model_artifacts(
    base_model_name: str,
    label2id: dict[str, int],
    id2label: dict[int, str],
    use_fast_tokenizer: bool = True,
) -> ModelArtifacts:
    """
    Function that constructs tokenizer, model, and config together.

    Parameters:
      base_model_name: HF model identifier.
      label2id / id2label: Deterministic label mappings.
      use_fast_tokenizer: Whether to prefer the fast tokenizer implementation.

    Returns:
      A `ModelArtifacts` dataclass containing `tokenizer`, `model`, and `hf_config`.

    Raises:
      ModelingError: If any of the underlying creation steps fail (tokenizer,
                     config, or model loading).
    """
    hf_config = create_hf_config(
        base_model_name=base_model_name,
        label2id=label2id,
        id2label=id2label,
    )
    tokenizer = create_tokenizer(base_model_name=base_model_name, use_fast=use_fast_tokenizer)
    model = create_model(base_model_name=base_model_name, hf_config=hf_config)

    return ModelArtifacts(tokenizer=tokenizer, model=model, hf_config=hf_config)


def tokenize_texts(
    tokenizer: Any,
    texts: Sequence[str],
    max_length: int,
    padding: str = "longest",
) -> dict[str, Any]:
    """
    Tokenize a batch of texts deterministically for training/evaluation.

    Parameters:
      tokenizer: Tokenizer instance (from `create_tokenizer`).
      texts: Sequence of raw text strings to tokenize.
      max_length: Max token length for truncation/padding; must be > 0.
      padding: Strategy for padding: either "longest" (pad to longest example in batch)
               or "max_length" (pad/truncate to `max_length`).

    Returns:
      A dictionary containing tokenized outputs (input_ids, attention_mask, etc.)
      compatible with HF Trainer/Dataset `map` and collators.

    Raises:
      ModelingError: If `max_length` <= 0 or `padding` has an unexpected value.
    """
    if max_length <= 0:
        raise ModelingError("max_length must be > 0.")
    
    if padding not in {"longest", "max_length"}:
        raise ModelingError("padding must be 'longest' or 'max_length'.")

    # Hugging Face tokenizer accepts `True` to pad to the longest example in a batch
    # or the string "max_length" to pad to a fixed length.
    hf_padding = True if padding == "longest" else "max_length"

    return tokenizer(
        texts,
        padding=hf_padding,
        truncation=True,
        max_length=int(max_length),
    )
