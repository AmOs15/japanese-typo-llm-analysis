"""Parquet persistence for typed record collections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_origin

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel


def save_records(records: list[BaseModel], path: str | Path) -> Path:
    """Save a list of Pydantic records as a Parquet file.

    Dict fields are serialised as JSON strings because Parquet cannot
    represent empty struct types.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: list[dict[str, Any]] = []
    for r in records:
        row = r.model_dump(mode="json")
        for key, val in row.items():
            if isinstance(val, dict):
                row[key] = json.dumps(val, ensure_ascii=False)
        data.append(row)
    table = pa.Table.from_pylist(data)
    pq.write_table(table, path)
    return path


def load_records[T: BaseModel](path: str | Path, model: type[T]) -> list[T]:
    """Load Pydantic records from a Parquet file.

    Dict fields that were stored as JSON strings are parsed back before
    Pydantic validation.
    """
    table = pq.read_table(Path(path))
    rows: list[dict[str, Any]] = table.to_pylist()
    dict_fields = _dict_field_names(model)
    for row in rows:
        for name in dict_fields:
            val = row.get(name)
            if isinstance(val, str):
                row[name] = json.loads(val)
    return [model.model_validate(row) for row in rows]


def _dict_field_names(model: type[BaseModel]) -> frozenset[str]:
    """Return field names whose annotation is a dict type."""
    names: set[str] = set()
    for field_name, field_info in model.model_fields.items():
        ann = field_info.annotation
        if ann is dict or get_origin(ann) is dict:
            names.add(field_name)
    return frozenset(names)
