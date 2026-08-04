"""Token offset mapping: character spans to token indices."""

from __future__ import annotations


def spans_to_token_indices(
    char_spans: list[tuple[int, int]],
    token_offsets: list[tuple[int, int]],
) -> list[int]:
    """Find token indices whose character range overlaps any of the given spans.

    Special tokens with ``(0, 0)`` offsets are skipped.
    If no tokens directly overlap a span, expands to the nearest adjacent token.
    """
    if not char_spans or not token_offsets:
        return []

    indices: set[int] = set()
    for span_start, span_end in char_spans:
        found = False
        for i, (tok_start, tok_end) in enumerate(token_offsets):
            if tok_start == 0 and tok_end == 0:
                continue
            if tok_start < span_end and tok_end > span_start:
                indices.add(i)
                found = True

        if not found:
            _expand_to_nearest(span_start, span_end, token_offsets, indices)

    return sorted(indices)


def _expand_to_nearest(
    span_start: int,
    span_end: int,
    token_offsets: list[tuple[int, int]],
    indices: set[int],
) -> None:
    """Add the nearest token before or after a span when no direct overlap exists."""
    best_before = -1
    best_after = -1
    min_dist_before = float("inf")
    min_dist_after = float("inf")

    for i, (tok_start, tok_end) in enumerate(token_offsets):
        if tok_start == 0 and tok_end == 0:
            continue
        if tok_end <= span_start:
            dist = span_start - tok_end
            if dist < min_dist_before:
                min_dist_before = dist
                best_before = i
        elif tok_start >= span_end:
            dist = tok_start - span_end
            if dist < min_dist_after:
                min_dist_after = dist
                best_after = i

    if best_before >= 0:
        indices.add(best_before)
    if best_after >= 0:
        indices.add(best_after)
