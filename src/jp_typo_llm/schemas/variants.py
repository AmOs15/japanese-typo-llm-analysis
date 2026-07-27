"""VariantRecord: a corrupted variant of an ExampleRecord."""

from __future__ import annotations

from pydantic import BaseModel, Field

from jp_typo_llm.utils.hashing import stable_id


class ChangedSpan(BaseModel):
    """One contiguous change in the corrupted text."""

    start: int
    end: int
    original: str
    replacement: str


class VariantRecord(BaseModel):
    """A corrupted version of a QA example."""

    variant_id: str = ""
    example_id: str
    corruption_type: str
    seed: int
    generator_version: str = "0.1.0"
    error_rate: float
    actual_error_rate: float = 0.0
    corrupted_question: str
    changed_spans: list[ChangedSpan] = Field(default_factory=list)

    def model_post_init(self, _context: object) -> None:
        if not self.variant_id:
            self.variant_id = stable_id(
                example_id=self.example_id,
                corruption_type=self.corruption_type,
                seed=str(self.seed),
                generator_version=self.generator_version,
                error_rate=str(self.error_rate),
            )
