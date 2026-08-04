"""Tokenization comparison metrics between clean and perturbed text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein as LevDist

from jp_typo_llm.tokenization.offsets import spans_to_token_indices


@dataclass(frozen=True)
class TokenizationMetrics:
    """Computed tokenization metrics for one clean/perturbed pair.

    Definitions:
        token_inflation_ratio: perturbed_count / clean_count.
        boundary_change_rate: fraction of comparable adjacent character pairs
            where token boundary status differs between clean and perturbed.
        typo_span_fragmentation_{clean,perturbed}: number of distinct tokens
            that overlap with the changed character spans.
        token_edit_distance: Levenshtein distance between token ID sequences.
    """

    clean_token_count: int
    perturbed_token_count: int
    token_inflation_ratio: float
    boundary_change_rate: float
    typo_span_fragmentation_clean: int
    typo_span_fragmentation_perturbed: int
    token_edit_distance: int


def token_inflation_ratio(clean_count: int, perturbed_count: int) -> float:
    """Ratio of perturbed token count to clean token count."""
    if clean_count == 0:
        return 0.0
    return perturbed_count / clean_count


def boundary_change_rate(
    clean_offsets: list[tuple[int, int]],
    perturbed_offsets: list[tuple[int, int]],
    position_map: dict[int, int],
) -> float:
    """Fraction of comparable inter-character positions where token boundary status changed.

    For each pair of adjacent unchanged characters (mapped via *position_map*),
    checks whether the pair shares a token in both tokenizations.  A "change"
    means one tokenization splits the pair and the other does not.
    """
    if not clean_offsets or not perturbed_offsets or not position_map:
        return 0.0

    clean_c2t = _char_to_token_map(clean_offsets)
    perturbed_c2t = _char_to_token_map(perturbed_offsets)

    sorted_positions = sorted(position_map)
    if len(sorted_positions) < 2:
        return 0.0

    total = 0
    changed = 0
    for idx in range(len(sorted_positions) - 1):
        cp1 = sorted_positions[idx]
        cp2 = sorted_positions[idx + 1]
        if cp2 != cp1 + 1:
            continue

        pp1 = position_map[cp1]
        pp2 = position_map[cp2]
        if pp2 != pp1 + 1:
            continue

        ct1 = clean_c2t.get(cp1)
        ct2 = clean_c2t.get(cp2)
        pt1 = perturbed_c2t.get(pp1)
        pt2 = perturbed_c2t.get(pp2)

        if ct1 is None or ct2 is None or pt1 is None or pt2 is None:
            continue

        total += 1
        if (ct1 == ct2) != (pt1 == pt2):
            changed += 1

    return changed / total if total > 0 else 0.0


def _char_to_token_map(offsets: list[tuple[int, int]]) -> dict[int, int]:
    """Map each character position to its token index.

    Special tokens with ``(0, 0)`` offsets are skipped.
    """
    result: dict[int, int] = {}
    for tok_idx, (start, end) in enumerate(offsets):
        if start == 0 and end == 0:
            continue
        for pos in range(start, end):
            result[pos] = tok_idx
    return result


def typo_span_fragmentation(
    char_spans: list[tuple[int, int]],
    token_offsets: list[tuple[int, int]],
) -> int:
    """Count distinct tokens that overlap with the changed character spans."""
    return len(spans_to_token_indices(char_spans, token_offsets))


def token_edit_distance(clean_ids: Sequence[int], perturbed_ids: Sequence[int]) -> int:
    """Levenshtein edit distance between two token ID sequences."""
    return LevDist.distance(clean_ids, perturbed_ids)


def compute_all_metrics(
    clean_token_ids: list[int],
    perturbed_token_ids: list[int],
    clean_offsets: list[tuple[int, int]] | None,
    perturbed_offsets: list[tuple[int, int]] | None,
    changed_spans_clean: list[tuple[int, int]],
    changed_spans_perturbed: list[tuple[int, int]],
    position_map: dict[int, int] | None = None,
) -> TokenizationMetrics:
    """Compute all tokenization metrics for one clean/perturbed pair."""
    clean_count = len(clean_token_ids)
    perturbed_count = len(perturbed_token_ids)

    inflation = token_inflation_ratio(clean_count, perturbed_count)

    bcr = 0.0
    if clean_offsets and perturbed_offsets and position_map:
        bcr = boundary_change_rate(clean_offsets, perturbed_offsets, position_map)

    frag_clean = 0
    frag_perturbed = 0
    if clean_offsets:
        frag_clean = typo_span_fragmentation(changed_spans_clean, clean_offsets)
    if perturbed_offsets:
        frag_perturbed = typo_span_fragmentation(changed_spans_perturbed, perturbed_offsets)

    edit_dist = token_edit_distance(clean_token_ids, perturbed_token_ids)

    return TokenizationMetrics(
        clean_token_count=clean_count,
        perturbed_token_count=perturbed_count,
        token_inflation_ratio=inflation,
        boundary_change_rate=bcr,
        typo_span_fragmentation_clean=frag_clean,
        typo_span_fragmentation_perturbed=frag_perturbed,
        token_edit_distance=edit_dist,
    )
