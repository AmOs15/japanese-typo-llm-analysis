"""Tests for corruptors: deletion and substitution."""

import json
from pathlib import Path

import pytest

from jp_typo_llm.corruption.deletion import DeletionCorruptor
from jp_typo_llm.corruption.substitution import SubstitutionCorruptor
from jp_typo_llm.schemas.examples import ExampleRecord
from jp_typo_llm.schemas.variants import VariantRecord

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "qa_samples.json"


def _load_examples() -> list[ExampleRecord]:
    data = json.loads(FIXTURES.read_text(encoding="utf-8"))
    return [ExampleRecord.model_validate(d) for d in data]


def test_deletion_basic() -> None:
    c = DeletionCorruptor()
    assert c.name == "deletion"
    result = c.corrupt("日本で一番高い山は何ですか？", error_rate=0.1, seed=42)
    assert len(result.text) < len("日本で一番高い山は何ですか？")
    assert len(result.spans) > 0
    assert result.actual_error_rate > 0


def test_deletion_deterministic() -> None:
    c = DeletionCorruptor()
    r1 = c.corrupt("東京都の首都機能はどこにありますか？", error_rate=0.1, seed=99)
    r2 = c.corrupt("東京都の首都機能はどこにありますか？", error_rate=0.1, seed=99)
    assert r1.text == r2.text
    assert len(r1.spans) == len(r2.spans)


def test_substitution_basic() -> None:
    c = SubstitutionCorruptor()
    assert c.name == "substitution"
    result = c.corrupt("桜の花が咲く季節はいつですか？", error_rate=0.1, seed=42)
    assert result.text != "桜の花が咲く季節はいつですか？"
    assert len(result.text) == len("桜の花が咲く季節はいつですか？")


def test_substitution_deterministic() -> None:
    c = SubstitutionCorruptor()
    r1 = c.corrupt("太陽系で最も大きな惑星は何ですか？", error_rate=0.1, seed=77)
    r2 = c.corrupt("太陽系で最も大きな惑星は何ですか？", error_rate=0.1, seed=77)
    assert r1.text == r2.text


def test_variant_id_reproducible() -> None:
    """Same seed + config -> same variant ID."""
    c = DeletionCorruptor()
    examples = _load_examples()
    ex = examples[0]
    seed = 42
    error_rate = 0.05

    r1 = c.corrupt(ex.question, error_rate=error_rate, seed=seed)
    v1 = VariantRecord(
        example_id=ex.example_id,
        corruption_type=c.name,
        seed=seed,
        error_rate=error_rate,
        actual_error_rate=r1.actual_error_rate,
        corrupted_question=r1.text,
        changed_spans=r1.spans,
    )

    r2 = c.corrupt(ex.question, error_rate=error_rate, seed=seed)
    v2 = VariantRecord(
        example_id=ex.example_id,
        corruption_type=c.name,
        seed=seed,
        error_rate=error_rate,
        actual_error_rate=r2.actual_error_rate,
        corrupted_question=r2.text,
        changed_spans=r2.spans,
    )

    assert v1.variant_id == v2.variant_id
    assert v1.corrupted_question == v2.corrupted_question
    assert len(v1.changed_spans) == len(v2.changed_spans)


def test_different_seeds_differ() -> None:
    c = DeletionCorruptor()
    r1 = c.corrupt("日本で一番高い山は何ですか？", error_rate=0.1, seed=1)
    r2 = c.corrupt("日本で一番高い山は何ですか？", error_rate=0.1, seed=2)
    # Very unlikely to produce the same result with different seeds
    assert r1.text != r2.text or r1.spans != r2.spans


@pytest.mark.parametrize("corruptor_cls", [DeletionCorruptor, SubstitutionCorruptor])
def test_error_rate_zero_returns_unchanged(
    corruptor_cls: type[DeletionCorruptor] | type[SubstitutionCorruptor],
) -> None:
    c = corruptor_cls()
    text = "日本で一番高い山は何ですか？"
    result = c.corrupt(text, error_rate=0.0, seed=42)
    assert result.text == text
    assert result.spans == []
    assert result.actual_error_rate == 0.0


@pytest.mark.parametrize("corruptor_cls", [DeletionCorruptor, SubstitutionCorruptor])
def test_error_rate_low_still_corrupts(
    corruptor_cls: type[DeletionCorruptor] | type[SubstitutionCorruptor],
) -> None:
    """round(5 * 0.1) == 0 due to banker's rounding, but we still expect at least 1 change."""
    c = corruptor_cls()
    text = "あいうえお"
    result = c.corrupt(text, error_rate=0.1, seed=42)
    assert len(result.spans) >= 1
    assert result.text != text


@pytest.mark.parametrize("corruptor_cls", [DeletionCorruptor, SubstitutionCorruptor])
def test_error_rate_negative_raises(
    corruptor_cls: type[DeletionCorruptor] | type[SubstitutionCorruptor],
) -> None:
    c = corruptor_cls()
    with pytest.raises(ValueError, match="error_rate must be between"):
        c.corrupt("テスト", error_rate=-0.1, seed=42)


@pytest.mark.parametrize("corruptor_cls", [DeletionCorruptor, SubstitutionCorruptor])
def test_error_rate_above_one_raises(
    corruptor_cls: type[DeletionCorruptor] | type[SubstitutionCorruptor],
) -> None:
    c = corruptor_cls()
    with pytest.raises(ValueError, match="error_rate must be between"):
        c.corrupt("テスト", error_rate=1.5, seed=42)
