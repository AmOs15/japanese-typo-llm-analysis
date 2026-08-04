"""Tokenizer loading and text encoding with offset mapping."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass(frozen=True)
class EncodingResult:
    """Result of tokenizing a single text string.

    Attributes:
        token_ids: Integer token IDs.
        tokens: String representation of each token.
        offsets: Character-level (start, end) for each token, or ``None``
            when the tokenizer does not support offset mapping.
    """

    token_ids: list[int]
    tokens: list[str]
    offsets: list[tuple[int, int]] | None


def load_tokenizer(
    model_id: str,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> PreTrainedTokenizerBase:
    """Load a tokenizer from HuggingFace Hub.

    For formal runs, pass *revision* as a commit SHA to pin the version.
    """
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    return tokenizer


def get_tokenizer_info(tokenizer: PreTrainedTokenizerBase) -> dict[str, str]:
    """Extract tokenizer metadata for manifest recording."""
    return {
        "tokenizer_class": type(tokenizer).__name__,
        "is_fast": str(tokenizer.is_fast),
        "vocab_size": str(tokenizer.vocab_size),
    }


def encode_with_offsets(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    *,
    add_special_tokens: bool = False,
) -> EncodingResult:
    """Encode text and return token IDs, token strings, and character offsets.

    Prefers ``return_offsets_mapping=True`` for fast tokenizers.
    Falls back to ``None`` offsets for slow tokenizers.
    """
    offsets: list[tuple[int, int]] | None = None
    kwargs: dict[str, Any] = {"add_special_tokens": add_special_tokens}

    if tokenizer.is_fast:
        kwargs["return_offsets_mapping"] = True

    encoding = tokenizer(text, **kwargs)
    token_ids: list[int] = list(encoding["input_ids"])

    if tokenizer.is_fast:
        raw_offsets = encoding.get("offset_mapping")
        if raw_offsets is not None:
            offsets = [(int(s), int(e)) for s, e in raw_offsets]

    raw_tokens = tokenizer.convert_ids_to_tokens(token_ids)
    tokens: list[str] = list(raw_tokens) if isinstance(raw_tokens, list) else [str(raw_tokens)]

    return EncodingResult(
        token_ids=token_ids,
        tokens=tokens,
        offsets=offsets,
    )


def token_ids_hash(token_ids: list[int]) -> str:
    """SHA-256 hash (12-char hex) of a token ID sequence."""
    content = ",".join(str(t) for t in token_ids)
    return sha256(content.encode("utf-8")).hexdigest()[:12]
