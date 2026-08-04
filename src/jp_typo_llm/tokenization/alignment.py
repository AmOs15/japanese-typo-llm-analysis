"""Character-level alignment between clean and perturbed text."""

from __future__ import annotations

from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

Opcode = tuple[str, int, int, int, int]


@dataclass(frozen=True)
class CharAlignment:
    """Character alignment result between clean and perturbed strings.

    Attributes:
        opcodes: Sequence of (tag, src_start, src_end, dest_start, dest_end).
            tag is one of 'equal', 'replace', 'delete', 'insert'.
        changed_spans_clean: Character spans in the clean string that were
            modified (replace or delete).
        changed_spans_perturbed: Character spans in the perturbed string that
            were modified (replace or insert).
        confidence: 1.0 for exact Levenshtein alignment.
    """

    opcodes: list[Opcode]
    changed_spans_clean: list[tuple[int, int]]
    changed_spans_perturbed: list[tuple[int, int]]
    confidence: float


def align_texts(clean: str, perturbed: str) -> CharAlignment:
    """Compute character-level alignment using Levenshtein edit operations."""
    if clean == perturbed:
        opcodes: list[Opcode] = []
        if clean:
            opcodes.append(("equal", 0, len(clean), 0, len(perturbed)))
        return CharAlignment(
            opcodes=opcodes,
            changed_spans_clean=[],
            changed_spans_perturbed=[],
            confidence=1.0,
        )

    raw_opcodes = Levenshtein.opcodes(clean, perturbed)
    opcodes = [(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end) for op in raw_opcodes]

    changed_clean: list[tuple[int, int]] = []
    changed_perturbed: list[tuple[int, int]] = []

    for tag, s1, e1, s2, e2 in opcodes:
        if tag == "equal":
            continue
        if tag in ("replace", "delete") and e1 > s1:
            changed_clean.append((s1, e1))
        if tag in ("replace", "insert") and e2 > s2:
            changed_perturbed.append((s2, e2))

    return CharAlignment(
        opcodes=opcodes,
        changed_spans_clean=changed_clean,
        changed_spans_perturbed=changed_perturbed,
        confidence=1.0,
    )


def build_position_map(opcodes: list[Opcode]) -> dict[int, int]:
    """Build clean→perturbed character position mapping for unchanged characters."""
    pos_map: dict[int, int] = {}
    for tag, s1, e1, s2, e2 in opcodes:
        if tag == "equal":
            for ci, pi in zip(range(s1, e1), range(s2, e2), strict=True):
                pos_map[ci] = pi
    return pos_map
