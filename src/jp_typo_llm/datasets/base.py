"""Dataset loading base types."""

from __future__ import annotations

from pydantic import BaseModel


class DatasetInfo(BaseModel):
    """Metadata about a loaded dataset split."""

    dataset_id: str
    revision: str | None = None
    split: str
    license: str = ""
    num_examples: int = 0
    loader_version: str = "0.1.0"
