"""TokenizationRecord: tokenization comparison between clean and perturbed text."""

from __future__ import annotations

from pydantic import BaseModel


class TokenizationRecord(BaseModel):
    """Tokenization comparison metrics for one clean/perturbed variant pair."""

    variant_id: str
    model_id: str
    model_revision: str
    tokenizer_class: str
    clean_token_count: int
    perturbed_token_count: int
    token_inflation_ratio: float
    boundary_change_rate: float
    typo_span_fragmentation_clean: int
    typo_span_fragmentation_perturbed: int
    token_edit_distance: int
    clean_token_ids_hash: str
    perturbed_token_ids_hash: str
