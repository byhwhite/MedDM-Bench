"""Strict model-output contracts used only during candidate structuring."""

from __future__ import annotations

from typing import Annotated, Literal, TypeAlias

from pydantic import Field, JsonValue, model_validator

from .normalization import EVENT_SOURCE_FIELDS_MAX, NormalizationAudit
from ..schemas import (
    ChoiceCriteria,
    ChoiceGold,
    ClinicalScenario,
    Difficulty,
    GoldGrade,
    NoulCriteria,
    NoulGold,
    OrganSystem,
    Primitive,
    ScoreCriteria,
    ScoreGold,
    SecondaryCategory,
    StrictModel,
    TaskType,
)


class ProposedEvidenceSpan(StrictModel):
    """A verbatim quote and offsets into one supplied candidate field."""

    field: str = Field(min_length=1, max_length=200, pattern=r"^[a-zA-Z0-9_.\[\]-]+$")
    quote: str = Field(min_length=1, max_length=8000)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def valid_span(self) -> ProposedEvidenceSpan:
        if self.end <= self.start:
            raise ValueError("evidence end must be greater than start")
        if self.end - self.start != len(self.quote):
            raise ValueError("evidence offsets must have exactly the quote length")
        return self


class CertaintySource(StrictModel):
    """Machine-checkable reason that a proposed gold may be accepted as G1/G2."""

    kind: Literal[
        "explicit_source_label",
        "deterministic_rule",
        "exact_documented_fact",
        "llm_semantic_judgment",
    ]
    field: str = Field(min_length=1, max_length=200, pattern=r"^[a-zA-Z0-9_.\[\]-]+$")
    value: JsonValue
    rule: str | None = Field(default=None, max_length=1000)


CriteriaDraft: TypeAlias = Annotated[
    ChoiceCriteria | NoulCriteria | ScoreCriteria, Field(discriminator="kind")
]
GoldCandidate: TypeAlias = Annotated[
    ChoiceGold | NoulGold | ScoreGold, Field(discriminator="kind")
]


class EventSegment(StrictModel):
    """Canonical source-grounded event segment used by all structuring modes."""

    sequence: int = Field(ge=1, le=50)
    source_fields: list[str] = Field(min_length=1, max_length=EVENT_SOURCE_FIELDS_MAX)
    summary: str = Field(min_length=1, max_length=2000)


class LeakageFlags(StrictModel):
    answer_in_question: bool
    answer_in_state: bool
    unsupported_external_fact: bool
    identifier_or_phi: bool
    temporal_leakage: bool
    notes: list[str] = Field(default_factory=list, max_length=20)

    def any_flagged(self) -> bool:
        return any(
            (
                self.answer_in_question,
                self.answer_in_state,
                self.unsupported_external_fact,
                self.identifier_or_phi,
                self.temporal_leakage,
            )
        )


class ExistingItemReview(StrictModel):
    """Model audit of a formal item; deliberately contains no gold field."""

    primary_organ: OrganSystem
    task_type: TaskType
    primitive: Primitive
    event_structure: list[EventSegment] = Field(min_length=1, max_length=50)
    question: str = Field(min_length=1, max_length=8000)
    criteria: CriteriaDraft
    state_fields: list[str] = Field(min_length=1, max_length=50)
    evidence: list[ProposedEvidenceSpan] = Field(min_length=1, max_length=20)
    difficulty: Difficulty
    secondary_categories: list[SecondaryCategory] = Field(default_factory=list, max_length=10)
    scenarios: list[ClinicalScenario] = Field(default_factory=list, max_length=20)
    leakage_flags: LeakageFlags
    requires_review: bool
    review_notes: list[str] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def internally_consistent(self) -> ExistingItemReview:
        if self.primitive.value != self.criteria.kind:
            raise ValueError("primitive and criteria must use the same kind")
        if len(self.state_fields) != len(set(self.state_fields)):
            raise ValueError("state_fields must be unique")
        sequences = [segment.sequence for segment in self.event_structure]
        if sequences != list(range(1, len(sequences) + 1)):
            raise ValueError("event_structure sequences must be contiguous and start at 1")
        if any(len(segment.source_fields) != len(set(segment.source_fields)) for segment in self.event_structure):
            raise ValueError("event source_fields must be unique")
        if isinstance(self.criteria, ScoreCriteria) and not 2 <= len(self.criteria.levels) <= 10:
            raise ValueError("score must define 2-10 ordered levels")
        if self.leakage_flags.any_flagged() and not self.requires_review:
            raise ValueError("flagged leakage requires review")
        return self


class StructureProposal(StrictModel):
    """Model structuring proposal. It is never trusted until local validation succeeds."""

    primary_organ: OrganSystem
    task_type: TaskType
    primitive: Primitive
    event_structure: list[EventSegment] = Field(min_length=1, max_length=50)
    question: str = Field(min_length=1, max_length=8000)
    criteria: CriteriaDraft
    state_fields: list[str] = Field(min_length=1, max_length=50)
    gold_candidate: GoldCandidate
    evidence: list[ProposedEvidenceSpan] = Field(min_length=1, max_length=20)
    gold_grade_suggestion: GoldGrade
    certainty_source: CertaintySource
    difficulty: Difficulty
    secondary_categories: list[SecondaryCategory] = Field(default_factory=list, max_length=10)
    scenarios: list[ClinicalScenario] = Field(default_factory=list, max_length=20)
    leakage_flags: LeakageFlags
    requires_review: bool

    @model_validator(mode="after")
    def internally_consistent(self) -> StructureProposal:
        if self.primitive.value != self.criteria.kind or self.primitive.value != self.gold_candidate.kind:
            raise ValueError("primitive, criteria, and gold_candidate must use the same kind")
        if len(self.state_fields) != len(set(self.state_fields)):
            raise ValueError("state_fields must be unique")
        sequences = [segment.sequence for segment in self.event_structure]
        if sequences != list(range(1, len(sequences) + 1)):
            raise ValueError("event_structure sequences must be contiguous and start at 1")
        if any(len(segment.source_fields) != len(set(segment.source_fields)) for segment in self.event_structure):
            raise ValueError("event source_fields must be unique")
        if len(self.secondary_categories) != len(set(self.secondary_categories)):
            raise ValueError("secondary_categories must be unique")
        if len(self.scenarios) != len(set(self.scenarios)):
            raise ValueError("scenarios must be unique")
        if isinstance(self.criteria, ChoiceCriteria) and isinstance(self.gold_candidate, ChoiceGold):
            option_ids = {option.id for option in self.criteria.options}
            answer_ids = {self.gold_candidate.option_id, *self.gold_candidate.acceptable_option_ids}
            if not answer_ids <= option_ids:
                raise ValueError("choice gold must refer only to criteria options")
        if isinstance(self.criteria, ScoreCriteria):
            if not 2 <= len(self.criteria.levels) <= 10:
                raise ValueError("score must define 2-10 ordered levels")
            assert isinstance(self.gold_candidate, ScoreGold)
            values = [level.value for level in self.criteria.levels]
            if self.gold_candidate.value not in values:
                raise ValueError("score gold must equal one configured level")
        if self.gold_grade_suggestion in {GoldGrade.G1, GoldGrade.G2} and self.certainty_source.kind == "llm_semantic_judgment":
            raise ValueError("pure LLM semantic judgment cannot suggest G1/G2")
        if self.gold_grade_suggestion == GoldGrade.G3 and not self.requires_review:
            raise ValueError("G3 proposals must require review")
        if self.leakage_flags.any_flagged() and not self.requires_review:
            raise ValueError("flagged leakage requires review")
        return self


class SafeProviderError(StrictModel):
    """Validation metadata safe to persist; never contains model input or response text."""

    loc: list[str | int] = Field(default_factory=list, max_length=20)
    type: str = Field(min_length=1, max_length=200)
    code: str = Field(min_length=1, max_length=200)


class StructuringReviewRecord(StrictModel):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_family: Literal["mimic", "pmc_patients"]
    status: Literal["review", "rejected", "review_only"]
    reasons: list[str] = Field(min_length=1, max_length=50)
    proposal: StructureProposal | ExistingItemReview | None = None
    original_item_id: str | None = Field(default=None, min_length=8, max_length=128)
    error_summary: list[SafeProviderError] = Field(default_factory=list, max_length=50)
    normalization_audit: NormalizationAudit | None = None
    retryable: bool = False
