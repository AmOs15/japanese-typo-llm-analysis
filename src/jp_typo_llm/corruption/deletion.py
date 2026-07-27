"""Deletion corruptor: randomly removes characters."""

from __future__ import annotations

import random

from jp_typo_llm.corruption.base import CorruptResult, validate_error_rate
from jp_typo_llm.schemas.variants import ChangedSpan


class DeletionCorruptor:
    """Deletes characters at random positions."""

    @property
    def name(self) -> str:
        return "deletion"

    def corrupt(self, text: str, error_rate: float, seed: int) -> CorruptResult:
        validate_error_rate(error_rate)
        if error_rate == 0.0:
            return CorruptResult(text=text, spans=[], actual_error_rate=0.0)

        rng = random.Random(seed)
        chars = list(text)
        n = len(chars)
        if n == 0:
            return CorruptResult(text="", spans=[], actual_error_rate=0.0)

        num_deletions = max(1, round(n * error_rate))
        indices = sorted(rng.sample(range(n), min(num_deletions, n)), reverse=True)

        spans: list[ChangedSpan] = []
        for idx in indices:
            original_char = chars[idx]
            spans.append(
                ChangedSpan(start=idx, end=idx + 1, original=original_char, replacement="")
            )
            chars.pop(idx)

        # Sort spans by start position for consistency
        spans.sort(key=lambda s: s.start)
        result = "".join(chars)
        actual_rate = len(indices) / n if n > 0 else 0.0
        return CorruptResult(text=result, spans=spans, actual_error_rate=actual_rate)
