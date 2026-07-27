"""Substitution corruptor: replaces characters with nearby alternatives."""

from __future__ import annotations

import random

from jp_typo_llm.corruption.base import CorruptResult, validate_error_rate
from jp_typo_llm.schemas.variants import ChangedSpan

# Hiragana character range for substitution targets
_HIRAGANA = [chr(c) for c in range(0x3041, 0x3097)]
_KATAKANA = [chr(c) for c in range(0x30A1, 0x30F7)]
_COMMON_KANJI = list("日本語文字漢人大中小上下左右前後東西南北山川田村")


def _get_pool(char: str) -> list[str]:
    """Pick a substitution pool based on the character type."""
    if "\u3041" <= char <= "\u3096":
        return _HIRAGANA
    if "\u30a1" <= char <= "\u30f6":
        return _KATAKANA
    if "\u4e00" <= char <= "\u9fff":
        return _COMMON_KANJI
    return []


class SubstitutionCorruptor:
    """Replaces characters with same-type alternatives."""

    @property
    def name(self) -> str:
        return "substitution"

    def corrupt(self, text: str, error_rate: float, seed: int) -> CorruptResult:
        validate_error_rate(error_rate)
        if error_rate == 0.0:
            return CorruptResult(text=text, spans=[], actual_error_rate=0.0)

        rng = random.Random(seed)
        chars = list(text)
        n = len(chars)
        if n == 0:
            return CorruptResult(text="", spans=[], actual_error_rate=0.0)

        num_subs = max(1, round(n * error_rate))
        # Only substitute characters that have a viable pool
        viable = [i for i, c in enumerate(chars) if _get_pool(c)]
        if not viable:
            return CorruptResult(text=text, spans=[], actual_error_rate=0.0)

        indices = sorted(rng.sample(viable, min(num_subs, len(viable))))

        spans: list[ChangedSpan] = []
        for idx in indices:
            original = chars[idx]
            pool = [c for c in _get_pool(original) if c != original]
            if not pool:
                continue
            replacement = rng.choice(pool)
            spans.append(
                ChangedSpan(start=idx, end=idx + 1, original=original, replacement=replacement)
            )
            chars[idx] = replacement

        result = "".join(chars)
        actual_rate = len(spans) / n if n > 0 else 0.0
        return CorruptResult(text=result, spans=spans, actual_error_rate=actual_rate)
