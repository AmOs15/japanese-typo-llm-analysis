"""Tests for ExampleRecord, VariantRecord, and stable ID."""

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
        source="test",
        question="何ですか？",
        answer="答え",
    )
    assert len(ex.example_id) == 12
    # Same content -> same ID
    ex2 = ExampleRecord(
        source="test",
        question="何ですか？",
        answer="答え",
    )
    assert ex.example_id == ex2.example_id


def test_variant_record_auto_id() -> None:
    v = VariantRecord(
        example_id="abc123",
        corruption_type="deletion",
        seed=42,
        error_rate=0.05,
        corrupted_question="何ですか",
    )
    assert len(v.variant_id) == 12
