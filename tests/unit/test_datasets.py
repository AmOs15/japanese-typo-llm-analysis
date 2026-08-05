"""Tests for dataset loading, schema conversion, and Parquet roundtrip."""

from __future__ import annotations

from pathlib import Path

from jp_typo_llm.datasets.base import DatasetInfo
from jp_typo_llm.datasets.jcommonsenseqa import _row_to_record, load_from_json
from jp_typo_llm.schemas.examples import ExampleRecord
from jp_typo_llm.storage.parquet import load_records, save_records

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "qa_samples.json"


# ── fixture loading ────────────────────────────────────────


class TestLoadFromJson:
    def test_load_all(self) -> None:
        records = load_from_json(FIXTURES)
        assert len(records) == 5
        assert all(isinstance(r, ExampleRecord) for r in records)

    def test_load_with_limit(self) -> None:
        records = load_from_json(FIXTURES, limit=2)
        assert len(records) == 2

    def test_jcommonsenseqa_fields(self) -> None:
        records = load_from_json(FIXTURES)
        jcqa = [r for r in records if r.dataset == "jcommonsenseqa"]
        assert len(jcqa) == 3
        for r in jcqa:
            assert r.choices is not None
            assert len(r.choices) == 5
            assert r.answer_index is not None
            assert 0 <= r.answer_index < 5
            assert r.context is None

    def test_jsquad_fields(self) -> None:
        records = load_from_json(FIXTURES)
        jsq = [r for r in records if r.dataset == "jsquad"]
        assert len(jsq) == 2
        for r in jsq:
            assert r.answers is not None
            assert len(r.answers) >= 1
            assert r.answer_spans is not None
            assert r.context is not None

    def test_no_missing_question(self) -> None:
        records = load_from_json(FIXTURES)
        for r in records:
            assert r.question


# ── stable IDs ─────────────────────────────────────────────


class TestStableIds:
    def test_reproducible(self) -> None:
        r1 = load_from_json(FIXTURES)
        r2 = load_from_json(FIXTURES)
        for a, b in zip(r1, r2, strict=True):
            assert a.example_id == b.example_id

    def test_unique(self) -> None:
        records = load_from_json(FIXTURES)
        ids = [r.example_id for r in records]
        assert len(ids) == len(set(ids))


# ── HF row conversion ─────────────────────────────────────


class TestRowToRecord:
    def test_basic(self) -> None:
        row = {
            "question": "電車に人が乗り降りする場所を何という？",
            "choice0": "駅",
            "choice1": "鉄道会社",
            "choice2": "線路",
            "choice3": "空港",
            "choice4": "港",
            "label": 0,
        }
        rec = _row_to_record(row, split="validation", index=0)
        assert rec.dataset == "jcommonsenseqa"
        assert rec.split == "validation"
        assert rec.choices == ["駅", "鉄道会社", "線路", "空港", "港"]
        assert rec.answer_index == 0
        assert rec.answer_text == "駅"

    def test_preserves_q_id(self) -> None:
        row = {
            "q_id": 42,
            "question": "テスト？",
            "choice0": "A",
            "choice1": "B",
            "choice2": "C",
            "choice3": "D",
            "choice4": "E",
            "label": 2,
        }
        rec = _row_to_record(row, split="train", index=5)
        assert rec.metadata["q_id"] == 42
        assert rec.metadata["original_index"] == 5

    def test_non_zero_label(self) -> None:
        row = {
            "question": "Q?",
            "choice0": "A",
            "choice1": "B",
            "choice2": "C",
            "choice3": "D",
            "choice4": "E",
            "label": 3,
        }
        rec = _row_to_record(row, split="validation", index=0)
        assert rec.answer_index == 3
        assert rec.answer_text == "D"


# ── answer_text ────────────────────────────────────────────


class TestAnswerText:
    def test_from_fixture(self) -> None:
        records = load_from_json(FIXTURES)
        assert records[0].answer_text == "富士山"
        assert records[3].answer_text == "木星"

    def test_answer_spans_valid(self) -> None:
        records = load_from_json(FIXTURES)
        jsq = [r for r in records if r.dataset == "jsquad"]
        for r in jsq:
            assert r.context is not None
            assert r.answer_spans is not None
            for start, end in r.answer_spans:
                assert r.context[start:end] == r.answers[0]  # type: ignore[index]


# ── DatasetInfo ────────────────────────────────────────────


class TestDatasetInfo:
    def test_create(self) -> None:
        info = DatasetInfo(
            dataset_id="sbintuitions/JCommonsenseQA",
            split="validation",
            license="CC BY-SA 4.0",
            num_examples=100,
        )
        assert info.revision is None
        assert info.loader_version == "0.1.0"


# ── Parquet roundtrip ──────────────────────────────────────


class TestParquetRoundtrip:
    def test_save_and_load(self, tmp_path: Path) -> None:
        records = load_from_json(FIXTURES)
        parquet_path = tmp_path / "examples.parquet"
        saved = save_records(records, parquet_path)
        assert saved.exists()

        loaded = load_records(parquet_path, ExampleRecord)
        assert len(loaded) == len(records)
        for orig, restored in zip(records, loaded, strict=True):
            assert orig.example_id == restored.example_id
            assert orig.question == restored.question
            assert orig.dataset == restored.dataset
            assert orig.answer_text == restored.answer_text

    def test_choices_preserved(self, tmp_path: Path) -> None:
        records = load_from_json(FIXTURES, limit=3)
        path = tmp_path / "mc.parquet"
        save_records(records, path)
        loaded = load_records(path, ExampleRecord)
        for orig, restored in zip(records, loaded, strict=True):
            assert orig.choices == restored.choices
            assert orig.answer_index == restored.answer_index

    def test_null_fields_preserved(self, tmp_path: Path) -> None:
        records = load_from_json(FIXTURES)
        path = tmp_path / "mixed.parquet"
        save_records(records, path)
        loaded = load_records(path, ExampleRecord)
        # JCommonsenseQA examples have context=None
        jcqa = [r for r in loaded if r.dataset == "jcommonsenseqa"]
        assert jcqa[0].context is None
        # JSQuAD examples have choices=None
        jsq = [r for r in loaded if r.dataset == "jsquad"]
        assert jsq[0].choices is None

    def test_answer_spans_roundtrip(self, tmp_path: Path) -> None:
        records = load_from_json(FIXTURES)
        path = tmp_path / "spans.parquet"
        save_records(records, path)
        loaded = load_records(path, ExampleRecord)
        jsq_orig = [r for r in records if r.dataset == "jsquad"]
        jsq_loaded = [r for r in loaded if r.dataset == "jsquad"]
        for orig, restored in zip(jsq_orig, jsq_loaded, strict=True):
            assert orig.answer_spans == restored.answer_spans
