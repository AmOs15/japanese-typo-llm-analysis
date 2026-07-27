"""ExampleRecord: a single QA example before corruption."""

from __future__ import annotations

from pydantic import BaseModel, Field

from jp_typo_llm.utils.hashing import stable_id


class ExampleRecord(BaseModel):
    """One clean QA pair from the source dataset."""

    example_id: str = ""
    source: str
    question: str
    context: str = ""
    answer: str
    metadata: dict[str, str] = Field(default_factory=dict)

    def model_post_init(self, _context: object) -> None:
        if not self.example_id:
            self.example_id = stable_id(
                source=self.source,
                question=self.question,
                answer=self.answer,
            )
