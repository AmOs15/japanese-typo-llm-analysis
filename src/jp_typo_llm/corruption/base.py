"""Corruptor protocol and base utilities."""

from __future__ import annotations

from typing import Protocol

from jp_typo_llm.schemas.variants import ChangedSpan


class CorruptResult:
    """Result of a corruption operation."""

    __slots__ = ("actual_error_rate", "spans", "text")

    def __init__(self, text: str, spans: list[ChangedSpan], actual_error_rate: float) -> None:
        self.text = text
        self.spans = spans
        self.actual_error_rate = actual_error_rate


def validate_error_rate(error_rate: float) -> None:
    """Raise ValueError if error_rate is outside [0.0, 1.0]."""
    if not (0.0 <= error_rate <= 1.0):
        msg = f"error_rate must be between 0.0 and 1.0, got {error_rate}"
        raise ValueError(msg)


class Corruptor(Protocol):
    """Protocol for text corruptors."""

    @property
    def name(self) -> str: ...

    def corrupt(self, text: str, error_rate: float, seed: int) -> CorruptResult:
        """Corrupt text at the given error rate. Must be deterministic for the same seed."""
        ...
