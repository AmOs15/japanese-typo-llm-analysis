"""Tests for ExampleRecord, VariantRecord, and stable ID."""

import pytest

from jp_typo_llm.schemas.examples import ExampleRecord
from jp_typo_llm.schemas.variants import VariantRecord
from jp_typo_llm.utils.hashing import stable_id


def test_stable_id_deterministic() -> None:
    id1 = stable_id(a="1", b="2")
    id2 = stable_id(b="2", a="1")
    assert id1 == id2
    assert len(id1) == 12


def test_stable_id_differs() -> None:
    id1 = stable_id(a="1")
    id2 = stable_id(a="2")
    assert id1 != id2


def test_example_record_auto_id() -> None:
    ex = ExampleRecord(
        dataset="test",
        split="validation",
        question="何ですか？",
        choices=["答え", "違う"],
        answer_index=0,
    )
    assert len(ex.example_id) == 12
    # Same content -> same ID
    ex2 = ExampleRecord(
        dataset="test",
        split="validation",
        question="何ですか？",
        choices=["答え", "違う"],
        answer_index=0,
    )
    assert ex.example_id == ex2.example_id


def test_example_record_answer_text_choices() -> None:
    ex = ExampleRecord(
        dataset="test",
        question="何？",
        choices=["A", "B", "C"],
        answer_index=1,
    )
    assert ex.answer_text == "B"


def test_example_record_answer_text_extractive() -> None:
    ex = ExampleRecord(
        dataset="test",
        question="何？",
        context="文脈です。",
        answers=["文脈"],
        answer_spans=[(0, 2)],
    )
    assert ex.answer_text == "文脈"


def test_example_record_answer_text_empty() -> None:
    ex = ExampleRecord(dataset="test", question="何？")
    assert ex.answer_text == ""


def test_different_choices_different_id() -> None:
    ex1 = ExampleRecord(dataset="t", question="Q?", choices=["A", "B"], answer_index=0)
    ex2 = ExampleRecord(dataset="t", question="Q?", choices=["C", "D"], answer_index=0)
    assert ex1.example_id != ex2.example_id


def test_different_answer_index_different_id() -> None:
    ex1 = ExampleRecord(dataset="t", question="Q?", choices=["A", "B"], answer_index=0)
    ex2 = ExampleRecord(dataset="t", question="Q?", choices=["A", "B"], answer_index=1)
    assert ex1.example_id != ex2.example_id


def test_different_context_different_id() -> None:
    ex1 = ExampleRecord(dataset="t", question="Q?", context="ctx1", answers=["a"])
    ex2 = ExampleRecord(dataset="t", question="Q?", context="ctx2", answers=["a"])
    assert ex1.example_id != ex2.example_id


def test_answer_index_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match=r"answer_index .* out of range"):
        ExampleRecord(dataset="t", question="Q?", choices=["A", "B"], answer_index=5)


def test_answer_index_negative_raises() -> None:
    with pytest.raises(ValueError, match=r"answer_index .* out of range"):
        ExampleRecord(dataset="t", question="Q?", choices=["A"], answer_index=-1)


def test_variant_record_auto_id() -> None:
    v = VariantRecord(
        example_id="abc123",
        corruption_type="deletion",
        seed=42,
        error_rate=0.05,
        corrupted_question="何ですか",
    )
    assert len(v.variant_id) == 12
