"""Manifest JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path

from jp_typo_llm.schemas.runs import RunManifest


def save_manifest(manifest: RunManifest, directory: str | Path) -> Path:
    """Save a RunManifest as JSON. Returns the written file path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{manifest.run_id}.json"
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_manifest(path: str | Path) -> RunManifest:
    """Load a RunManifest from a JSON file."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return RunManifest.model_validate(data)
