"""ExampleRecord: a single QA example before corruption."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from jp_typo_llm.utils.hashing import stable_id


class ExampleRecord(BaseModel):
    """One clean QA example from a source dataset.

    Supports both multiple-choice (choices + answer_index) and extractive QA
    (answers + answer_spans) formats.
    """

    example_id: str = ""
    dataset: str
    split: str = ""
    question: str
    context: str | None = None
    choices: list[str] | None = None
    answer_index: int | None = None
    answers: list[str] | None = None
    answer_spans: list[tuple[int, int]] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_answer_fields(self) -> ExampleRecord:
        if (
            self.choices is not None
            and self.answer_index is not None
            and not (0 <= self.answer_index < len(self.choices))
        ):
            msg = f"answer_index {self.answer_index} out of range for {len(self.choices)} choices"
            raise ValueError(msg)
        return self

    def model_post_init(self, _context: object) -> None:
        if not self.example_id:
            self.example_id = stable_id(
                dataset=self.dataset,
                split=self.split,
                question=self.question,
                context=self.context or "",
                choices="\n".join(self.choices) if self.choices else "",
                answer_index=str(self.answer_index) if self.answer_index is not None else "",
                answers="\n".join(self.answers) if self.answers else "",
            )

    @property
    def answer_text(self) -> str:
        """Primary answer as a single string."""
        if self.choices is not None and self.answer_index is not None:
            return self.choices[self.answer_index]
        if self.answers:
            return self.answers[0]
        return ""
