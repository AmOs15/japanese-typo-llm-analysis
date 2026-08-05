"""JCommonsenseQA dataset loader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from jp_typo_llm.datasets.base import DatasetInfo
from jp_typo_llm.schemas.examples import ExampleRecord

_DATASET_ID = "sbintuitions/JCommonsenseQA"
_LICENSE = "CC BY-SA 4.0"
_LOADER_VERSION = "0.1.0"

_log = logging.getLogger(__name__)


def load_from_hub(
    split: str = "validation",
    revision: str | None = None,
    limit: int | None = None,
) -> tuple[list[ExampleRecord], DatasetInfo]:
    """Load JCommonsenseQA from HuggingFace Hub.

    Requires network access.  Use :func:`load_from_json` for offline work.

    Expected HF columns: ``question``, ``choice0``-``choice4``, ``label``.
    """
    if revision is None:
        _log.warning(
            "Loading %s without pinned revision. For formal runs, pass revision=<commit_sha>.",
            _DATASET_ID,
        )

    from datasets import load_dataset

    ds = load_dataset(_DATASET_ID, split=split, revision=revision)

    records: list[ExampleRecord] = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        records.append(_row_to_record(row, split, i))

    info = DatasetInfo(
        dataset_id=_DATASET_ID,
        revision=revision,
        split=split,
        license=_LICENSE,
        num_examples=len(records),
        loader_version=_LOADER_VERSION,
    )
    return records, info


def load_from_json(path: str | Path, *, limit: int | None = None) -> list[ExampleRecord]:
    """Load ExampleRecords from a local JSON file (fixture or exported data)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = [ExampleRecord.model_validate(d) for d in data]
    if limit is not None:
        records = records[:limit]
    return records


def _row_to_record(row: dict[str, Any], split: str, index: int) -> ExampleRecord:
    """Convert a HuggingFace dataset row to an internal ExampleRecord."""
    choices = [row[f"choice{i}"] for i in range(5)]
    label: int = row["label"]

    metadata: dict[str, Any] = {"original_index": index}
    if "q_id" in row:
        metadata["q_id"] = row["q_id"]

    return ExampleRecord(
        dataset="jcommonsenseqa",
        split=split,
        question=row["question"],
        choices=choices,
        answer_index=label,
        metadata=metadata,
    )
