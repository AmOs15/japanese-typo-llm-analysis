"""RunManifest schema for experiment run tracking."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_run_id() -> str:
    return uuid4().hex[:12]


class RunManifest(BaseModel):
    """Immutable record of a single experiment run."""

    run_id: str = Field(default_factory=_new_run_id)
    experiment_name: str
    seed: int
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: datetime | None = None
    status: str = "running"
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None

    def mark_completed(self, metrics: dict[str, Any] | None = None) -> None:
        self.status = "completed"
        self.finished_at = _utcnow()
        if metrics:
            self.metrics.update(metrics)

    def mark_failed(self, error: str) -> None:
        self.status = "failed"
        self.finished_at = _utcnow()
        self.error_message = error
