"""Tests for config loading and validation."""

from pathlib import Path

import pytest

from jp_typo_llm.config import load_and_validate, load_config, validate_config

SMOKE_YAML = Path(__file__).resolve().parent.parent.parent / "configs" / "experiment" / "smoke.yaml"


def test_load_smoke_config() -> None:
    cfg = load_config(SMOKE_YAML)
    assert cfg.experiment_name == "smoke_test"
    assert cfg.seed == 42


def test_validate_smoke_config() -> None:
    cfg, errors = load_and_validate(SMOKE_YAML)
    assert errors == []
    assert cfg.experiment_name == "smoke_test"


def test_validate_missing_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("foo: bar\n")
    cfg = load_config(bad)
    errors = validate_config(cfg)
    assert any("experiment_name" in e for e in errors)
    assert any("seed" in e for e in errors)


def test_load_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")
