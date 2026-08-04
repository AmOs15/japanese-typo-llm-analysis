"""Tests for tokenization: alignment, offsets, metrics, schema, and hash."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jp_typo_llm.corruption.deletion import DeletionCorruptor
from jp_typo_llm.corruption.substitution import SubstitutionCorruptor
from jp_typo_llm.schemas.tokenization import TokenizationRecord
from jp_typo_llm.tokenization.alignment import align_texts, build_position_map
from jp_typo_llm.tokenization.encode import token_ids_hash
from jp_typo_llm.tokenization.metrics import (
    boundary_change_rate,
    compute_all_metrics,
    token_edit_distance,
    token_inflation_ratio,
    typo_span_fragmentation,
)
from jp_typo_llm.tokenization.offsets import spans_to_token_indices

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "qa_samples.json"


# ── alignment ──────────────────────────────────────────────


class TestAlignTexts:
    def test_identical(self) -> None:
        r = align_texts("テスト", "テスト")
        assert r.changed_spans_clean == []
        assert r.changed_spans_perturbed == []
        assert r.confidence == 1.0

    def test_empty(self) -> None:
        r = align_texts("", "")
        assert r.changed_spans_clean == []
        assert r.opcodes == []

    def test_deletion(self) -> None:
        # "テスト文字" → "テス文字" (delete ト at index 2)
        r = align_texts("テスト文字", "テス文字")
        assert len(r.changed_spans_clean) > 0
        deleted = set()
        for s, e in r.changed_spans_clean:
            deleted.update(range(s, e))
        assert 2 in deleted

    def test_substitution(self) -> None:
        # 責→席 at index 0
        r = align_texts("責任者", "席任者")
        assert len(r.changed_spans_clean) > 0
        assert len(r.changed_spans_perturbed) > 0

    def test_insertion(self) -> None:
        # "テスト" → "テススト" (insert ス)
        r = align_texts("テスト", "テススト")
        assert len(r.changed_spans_perturbed) > 0

    def test_multiple_edits(self) -> None:
        r = align_texts("あいうえお", "あうえかお")
        assert len(r.changed_spans_clean) >= 1
        assert len(r.changed_spans_perturbed) >= 1


class TestBuildPositionMap:
    def test_identical(self) -> None:
        r = align_texts("あいう", "あいう")
        m = build_position_map(r.opcodes)
        assert m == {0: 0, 1: 1, 2: 2}

    def test_deletion(self) -> None:
        # "テスト文字" → "テス文字" (delete ト at index 2)
        r = align_texts("テスト文字", "テス文字")
        m = build_position_map(r.opcodes)
        assert m[0] == 0
        assert m[1] == 1
        assert 2 not in m
        assert m[3] == 2
        assert m[4] == 3

    def test_substitution(self) -> None:
        r = align_texts("責任者", "席任者")
        m = build_position_map(r.opcodes)
        assert 0 not in m  # replaced
        assert m[1] == 1
        assert m[2] == 2

    def test_empty(self) -> None:
        r = align_texts("", "")
        assert build_position_map(r.opcodes) == {}


# ── offsets ────────────────────────────────────────────────


class TestSpansToTokenIndices:
    def test_single_overlap(self) -> None:
        offsets = [(0, 2), (2, 4), (4, 6)]
        assert spans_to_token_indices([(2, 4)], offsets) == [1]

    def test_multi_overlap(self) -> None:
        offsets = [(0, 2), (2, 4), (4, 6)]
        assert spans_to_token_indices([(1, 5)], offsets) == [0, 1, 2]

    def test_exact_token(self) -> None:
        offsets = [(0, 3), (3, 5), (5, 8)]
        assert spans_to_token_indices([(3, 5)], offsets) == [1]

    def test_no_overlap_expands(self) -> None:
        offsets = [(0, 2), (4, 6)]
        result = spans_to_token_indices([(2, 4)], offsets)
        assert len(result) > 0

    def test_empty_spans(self) -> None:
        assert spans_to_token_indices([], [(0, 2)]) == []

    def test_empty_offsets(self) -> None:
        assert spans_to_token_indices([(0, 1)], []) == []

    def test_skips_special_tokens(self) -> None:
        offsets = [(0, 0), (0, 3), (3, 5)]
        result = spans_to_token_indices([(0, 3)], offsets)
        assert 0 not in result
        assert 1 in result

    def test_multiple_spans(self) -> None:
        offsets = [(0, 2), (2, 4), (4, 6), (6, 8)]
        assert spans_to_token_indices([(0, 2), (6, 8)], offsets) == [0, 3]


# ── metrics ────────────────────────────────────────────────


class TestTokenInflationRatio:
    def test_inflation(self) -> None:
        assert token_inflation_ratio(5, 7) == pytest.approx(1.4)

    def test_equal(self) -> None:
        assert token_inflation_ratio(5, 5) == pytest.approx(1.0)

    def test_deflation(self) -> None:
        assert token_inflation_ratio(5, 3) == pytest.approx(0.6)

    def test_zero_clean(self) -> None:
        assert token_inflation_ratio(0, 5) == 0.0


class TestTokenEditDistance:
    def test_identical(self) -> None:
        assert token_edit_distance([1, 2, 3], [1, 2, 3]) == 0

    def test_one_sub(self) -> None:
        assert token_edit_distance([1, 2, 3], [1, 4, 3]) == 1

    def test_insertion(self) -> None:
        assert token_edit_distance([1, 2, 3], [1, 2, 3, 4, 5]) == 2

    def test_empty(self) -> None:
        assert token_edit_distance([], []) == 0
        assert token_edit_distance([], [1, 2]) == 2


class TestTypoSpanFragmentation:
    def test_single_token(self) -> None:
        offsets = [(0, 3), (3, 5), (5, 8)]
        assert typo_span_fragmentation([(0, 3)], offsets) == 1

    def test_two_tokens(self) -> None:
        offsets = [(0, 3), (3, 5), (5, 8)]
        assert typo_span_fragmentation([(3, 8)], offsets) == 2

    def test_all_tokens(self) -> None:
        offsets = [(0, 3), (3, 5), (5, 8)]
        assert typo_span_fragmentation([(0, 8)], offsets) == 3

    def test_no_spans(self) -> None:
        assert typo_span_fragmentation([], [(0, 3)]) == 0


class TestBoundaryChangeRate:
    def test_no_change(self) -> None:
        offsets = [(0, 3), (3, 6)]
        pos_map = {i: i for i in range(6)}
        assert boundary_change_rate(offsets, offsets, pos_map) == 0.0

    def test_boundary_added(self) -> None:
        # clean: one token [0,6); perturbed: two tokens [0,3), [3,6)
        # boundary at pos 2-3 changes (same tok → different tok)
        clean_offsets = [(0, 6)]
        perturbed_offsets = [(0, 3), (3, 6)]
        pos_map = {i: i for i in range(6)}
        rate = boundary_change_rate(clean_offsets, perturbed_offsets, pos_map)
        assert rate == pytest.approx(1 / 5)  # 1 changed out of 5 pairs

    def test_empty(self) -> None:
        assert boundary_change_rate([], [], {}) == 0.0

    def test_single_char(self) -> None:
        assert boundary_change_rate([(0, 1)], [(0, 1)], {0: 0}) == 0.0


class TestComputeAllMetrics:
    def test_basic(self) -> None:
        clean_ids = [10, 20, 30]
        perturbed_ids = [10, 21, 22, 30]
        clean_offsets = [(0, 2), (2, 4), (4, 6)]
        perturbed_offsets = [(0, 2), (2, 3), (3, 4), (4, 6)]
        changed_clean = [(2, 4)]
        changed_perturbed = [(2, 4)]
        pos_map = {0: 0, 1: 1, 4: 4, 5: 5}

        m = compute_all_metrics(
            clean_ids,
            perturbed_ids,
            clean_offsets,
            perturbed_offsets,
            changed_clean,
            changed_perturbed,
            pos_map,
        )
        assert m.clean_token_count == 3
        assert m.perturbed_token_count == 4
        assert m.token_inflation_ratio == pytest.approx(4 / 3)
        assert m.typo_span_fragmentation_clean == 1
        assert m.typo_span_fragmentation_perturbed == 2
        assert m.token_edit_distance >= 1

    def test_no_offsets(self) -> None:
        m = compute_all_metrics(
            [1, 2],
            [1, 3, 4],
            None,
            None,
            [(1, 2)],
            [(1, 3)],
        )
        assert m.token_inflation_ratio == pytest.approx(1.5)
        assert m.boundary_change_rate == 0.0
        assert m.typo_span_fragmentation_clean == 0
        assert m.typo_span_fragmentation_perturbed == 0
        assert m.token_edit_distance == 2


# ── schema ─────────────────────────────────────────────────


class TestTokenizationRecord:
    def test_create(self) -> None:
        r = TokenizationRecord(
            variant_id="abc123def456",
            model_id="test/model",
            model_revision="main",
            tokenizer_class="TestTokenizer",
            clean_token_count=5,
            perturbed_token_count=7,
            token_inflation_ratio=1.4,
            boundary_change_rate=0.2,
            typo_span_fragmentation_clean=1,
            typo_span_fragmentation_perturbed=3,
            token_edit_distance=2,
            clean_token_ids_hash="aaa111bbb222",
            perturbed_token_ids_hash="ccc333ddd444",
        )
        assert r.variant_id == "abc123def456"
        assert r.token_inflation_ratio == pytest.approx(1.4)

    def test_roundtrip_json(self) -> None:
        r = TokenizationRecord(
            variant_id="test",
            model_id="m",
            model_revision="rev",
            tokenizer_class="T",
            clean_token_count=3,
            perturbed_token_count=5,
            token_inflation_ratio=5 / 3,
            boundary_change_rate=0.1,
            typo_span_fragmentation_clean=1,
            typo_span_fragmentation_perturbed=2,
            token_edit_distance=1,
            clean_token_ids_hash="a1",
            perturbed_token_ids_hash="b2",
        )
        data = r.model_dump()
        r2 = TokenizationRecord.model_validate(data)
        assert r2.variant_id == r.variant_id
        assert r2.token_edit_distance == r.token_edit_distance


# ── token_ids_hash ─────────────────────────────────────────


class TestTokenIdsHash:
    def test_deterministic(self) -> None:
        h1 = token_ids_hash([1, 2, 3])
        h2 = token_ids_hash([1, 2, 3])
        assert h1 == h2
        assert len(h1) == 12

    def test_different(self) -> None:
        h1 = token_ids_hash([1, 2, 3])
        h2 = token_ids_hash([1, 2, 4])
        assert h1 != h2

    def test_empty(self) -> None:
        h = token_ids_hash([])
        assert len(h) == 12


# ── integration with corruption fixtures ───────────────────


class TestIntegrationWithCorruption:
    def _load_question(self, idx: int = 0) -> str:
        data = json.loads(FIXTURES.read_text(encoding="utf-8"))
        return data[idx]["question"]  # type: ignore[no-any-return]

    def test_deletion_alignment(self) -> None:
        q = self._load_question(0)
        result = DeletionCorruptor().corrupt(q, error_rate=0.1, seed=42)
        alignment = align_texts(q, result.text)
        assert len(alignment.changed_spans_clean) > 0
        pos_map = build_position_map(alignment.opcodes)
        for cp, pp in pos_map.items():
            assert 0 <= cp < len(q)
            assert 0 <= pp < len(result.text)

    def test_substitution_alignment(self) -> None:
        q = self._load_question(2)
        result = SubstitutionCorruptor().corrupt(q, error_rate=0.1, seed=42)
        alignment = align_texts(q, result.text)
        assert len(alignment.changed_spans_clean) > 0
        assert len(alignment.changed_spans_perturbed) > 0
        assert len(q) == len(result.text)

    def test_full_pipeline_synthetic_tokens(self) -> None:
        """End-to-end: corrupt → align → synthetic offsets → compute metrics."""
        q = self._load_question(0)
        result = DeletionCorruptor().corrupt(q, error_rate=0.1, seed=42)
        alignment = align_texts(q, result.text)
        pos_map = build_position_map(alignment.opcodes)

        # Simulate tokenization: each token covers 2 characters
        n_c = len(q)
        n_p = len(result.text)
        clean_offsets = [(i, min(i + 2, n_c)) for i in range(0, n_c, 2)]
        perturbed_offsets = [(i, min(i + 2, n_p)) for i in range(0, n_p, 2)]
        clean_ids = list(range(len(clean_offsets)))
        perturbed_ids = list(range(100, 100 + len(perturbed_offsets)))

        m = compute_all_metrics(
            clean_ids,
            perturbed_ids,
            clean_offsets,
            perturbed_offsets,
            alignment.changed_spans_clean,
            alignment.changed_spans_perturbed,
            pos_map,
        )
        assert m.clean_token_count > 0
        assert m.perturbed_token_count > 0
        assert m.token_inflation_ratio > 0
        assert m.token_edit_distance > 0
        assert m.typo_span_fragmentation_clean >= 1
