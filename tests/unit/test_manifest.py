"""Tests for RunManifest schema and persistence."""

from pathlib import Path

from jp_typo_llm.schemas.runs import RunManifest
from jp_typo_llm.storage.manifest import load_manifest, save_manifest


def test_create_manifest() -> None:
    m = RunManifest(experiment_name="test", seed=42)
    assert m.status == "running"
    assert len(m.run_id) == 12


def test_mark_completed() -> None:
    m = RunManifest(experiment_name="test", seed=42)
    m.mark_completed({"accuracy": 0.95})
    assert m.status == "completed"
    assert m.finished_at is not None
    assert m.metrics["accuracy"] == 0.95


def test_mark_failed() -> None:
    m = RunManifest(experiment_name="test", seed=42)
    m.mark_failed("OOM")
    assert m.status == "failed"
    assert m.error_message == "OOM"


def test_save_and_load(tmp_path: Path) -> None:
    m = RunManifest(
        experiment_name="roundtrip",
        seed=123,
        config_snapshot={"model": "bert"},
    )
    path = save_manifest(m, tmp_path)
    assert path.exists()

    loaded = load_manifest(path)
    assert loaded.run_id == m.run_id
    assert loaded.experiment_name == "roundtrip"
    assert loaded.seed == 123
    assert loaded.config_snapshot == {"model": "bert"}
