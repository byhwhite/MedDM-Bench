"""Typed data contracts for public items, private provenance, gold, and model output."""

from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

SCHEMA_VERSION = "1.0.0"


class StrictModel(BaseModel):
    """Base model used by all persisted records."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Primitive(str, Enum):
    CHOICE = "choice"
    NOUL = "noul"
    SCORE = "score"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class GoldGrade(str, Enum):
    G1 = "G1"
    G2 = "G2"
    G3 = "G3"


class SourceFamily(str, Enum):
    MIMIC = "mimic"
    PMC = "pmc_patients"
    OTHER = "other"


class OrganSystem(str, Enum):
    CARDIOVASCULAR = "cardiovascular"
    RESPIRATORY = "respiratory"
    GASTROINTESTINAL = "gastrointestinal"
    HEPATOBILIARY = "hepatobiliary"
    PANCREATIC = "pancreatic"
    RENAL = "renal"
    URINARY = "urinary"
    REPRODUCTIVE_OBSTETRIC = "reproductive_obstetric"
    NEUROLOGIC = "neurologic"
    ENDOCRINE_METABOLIC = "endocrine_metabolic"
    HEMATOLOGIC = "hematologic"
    IMMUNE_RHEUMATOLOGIC = "immune_rheumatologic"
    MUSCULOSKELETAL = "musculoskeletal"
    DERMATOLOGIC = "dermatologic"
    OPHTHALMIC = "ophthalmic"
    OTOLARYNGOLOGIC_ORAL = "otolaryngologic_oral"


class TaskType(str, Enum):
    SCREENING_RISK = "screening_risk"
    DIAGNOSIS = "diagnosis"
    DIFFERENTIAL_DIAGNOSIS = "differential_diagnosis"
    INVESTIGATION_INTERPRETATION = "investigation_interpretation"
    TREATMENT_PROCEDURE = "treatment_procedure"
    MEDICATION = "medication"
    ADVERSE_EVENT_COMPLICATION = "adverse_event_complication"
    PROGNOSIS_OUTCOME = "prognosis_outcome"
    FOLLOW_UP_RECURRENCE = "follow_up_recurrence"


class SecondaryCategory(str, Enum):
    INFECTION = "infection"
    ONCOLOGY = "oncology"
    PSYCHIATRIC = "psychiatric"
    ICU = "icu"


class ClinicalScenario(str, Enum):
    ACS = "acs"
    STROKE = "stroke"
    SEPSIS = "sepsis"
    ADVERSE_DRUG_EVENT = "adverse_drug_event"


class ChoiceOption(StrictModel):
    id: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    label: str = Field(min_length=1, max_length=500)
    description: str | None = Field(default=None, max_length=2000)


class ChoiceCriteria(StrictModel):
    kind: Literal["choice"] = "choice"
    instructions: str = Field(min_length=1, max_length=4000)
    options: list[ChoiceOption] = Field(min_length=2, max_length=20)

    @model_validator(mode="after")
    def unique_option_ids(self) -> ChoiceCriteria:
        ids = [option.id for option in self.options]
        if len(ids) != len(set(ids)):
            raise ValueError("choice option ids must be unique")
        return self


class NoulCriteria(StrictModel):
    kind: Literal["noul"] = "noul"
    instructions: str = Field(min_length=1, max_length=4000)
    condition: str = Field(min_length=1, max_length=2000)
    yes_means: str = Field(min_length=1, max_length=2000)
    no_means: str = Field(min_length=1, max_length=2000)


class ScoreLevel(StrictModel):
    value: int
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)


class ScoreCriteria(StrictModel):
    kind: Literal["score"] = "score"
    instructions: str = Field(min_length=1, max_length=4000)
    levels: list[ScoreLevel] = Field(min_length=2, max_length=10)

    @model_validator(mode="after")
    def ordered_unique_levels(self) -> ScoreCriteria:
        values = [level.value for level in self.levels]
        if values != sorted(values) or len(values) != len(set(values)):
            raise ValueError("score levels must be strictly increasing")
        return self


Criteria: TypeAlias = Annotated[
    ChoiceCriteria | NoulCriteria | ScoreCriteria, Field(discriminator="kind")
]


class ItemMetadata(StrictModel):
    source_family: SourceFamily
    source_year: int | None = Field(default=None, ge=1800, le=2200)
    difficulty: Difficulty
    gold_grade: GoldGrade
    provenance_ref: str = Field(min_length=16, max_length=128, pattern=r"^[a-zA-Z0-9_.-]+$")
    cluster_id: str = Field(min_length=16, max_length=128, pattern=r"^[a-zA-Z0-9_.-]+$")
    tags: list[str] = Field(default_factory=list, max_length=50)
    secondary_categories: list[SecondaryCategory] = Field(default_factory=list, max_length=10)
    scenarios: list[ClinicalScenario] = Field(default_factory=list, max_length=20)
    generation_method: str = Field(default="deterministic", min_length=1, max_length=100)
    reviewed: bool = False
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)


class BenchmarkItem(StrictModel):
    """Public benchmark item. Gold answers and raw source identifiers are forbidden here."""

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    item_id: str = Field(min_length=8, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    primitive: Primitive
    organ: OrganSystem
    task_type: TaskType
    question: str = Field(min_length=1, max_length=8000)
    state: dict[str, JsonValue]
    criteria: Criteria
    metadata: ItemMetadata

    @model_validator(mode="after")
    def primitive_matches_criteria(self) -> BenchmarkItem:
        if self.primitive.value != self.criteria.kind:
            raise ValueError("primitive must match criteria.kind")
        return self


class EvidenceSpan(StrictModel):
    field: str = Field(min_length=1, max_length=200)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def valid_span(self) -> EvidenceSpan:
        if self.end <= self.start:
            raise ValueError("evidence end must be greater than start")
        return self


class ChoiceGold(StrictModel):
    kind: Literal["choice"] = "choice"
    option_id: str = Field(min_length=1, max_length=80)
    acceptable_option_ids: list[str] = Field(default_factory=list, max_length=20)


class NoulGold(StrictModel):
    kind: Literal["noul"] = "noul"
    probability: float = Field(ge=0.0, le=1.0)
    label: bool | None = None


class ScoreGold(StrictModel):
    kind: Literal["score"] = "score"
    value: float
    tolerance: float = Field(default=0.0, ge=0.0)


GoldAnswer: TypeAlias = Annotated[ChoiceGold | NoulGold | ScoreGold, Field(discriminator="kind")]


class GoldRecord(StrictModel):
    """Private/restricted answer record stored independently of public items."""

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    item_id: str = Field(min_length=8, max_length=128)
    answer: GoldAnswer
    grade: GoldGrade
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    rationale: str | None = Field(default=None, max_length=8000)
    reviewer: str | None = Field(default=None, max_length=200)
    policy_id: str | None = Field(default=None, min_length=1, max_length=200)
    rule_id: str | None = Field(default=None, min_length=1, max_length=200)
    rule_version: str | None = Field(default=None, min_length=1, max_length=100)
    rule_output: dict[str, JsonValue] = Field(default_factory=dict)


class ChoiceResponse(StrictModel):
    kind: Literal["choice"] = "choice"
    option_id: str = Field(min_length=1, max_length=80)
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def valid_probabilities(self) -> ChoiceResponse:
        if any(value < 0.0 or value > 1.0 for value in self.probabilities.values()):
            raise ValueError("choice probabilities must be in [0, 1]")
        if self.probabilities and abs(sum(self.probabilities.values()) - 1.0) > 1e-5:
            raise ValueError("choice probabilities must sum to 1")
        return self


class NoulResponse(StrictModel):
    kind: Literal["noul"] = "noul"
    probability: float = Field(ge=0.0, le=1.0)


class ScoreResponse(StrictModel):
    kind: Literal["score"] = "score"
    score: float
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def valid_probabilities(self) -> ScoreResponse:
        if any(value < 0.0 or value > 1.0 for value in self.probabilities.values()):
            raise ValueError("score probabilities must be in [0, 1]")
        if self.probabilities and abs(sum(self.probabilities.values()) - 1.0) > 1e-5:
            raise ValueError("score probabilities must sum to 1")
        return self


ModelResponse: TypeAlias = Annotated[
    ChoiceResponse | NoulResponse | ScoreResponse, Field(discriminator="kind")
]


class NormalizationAuditOperation(StrictModel):
    operation: str = Field(min_length=1, max_length=100)
    location: str = Field(min_length=1, max_length=200)
    input_count: int = Field(ge=0)
    output_count: int = Field(ge=0)


class ProviderNormalizationAudit(StrictModel):
    operations: list[NormalizationAuditOperation] = Field(default_factory=list, max_length=200)


class PrivateProvenanceRecord(StrictModel):
    """Private mapping. Never publish next to benchmark items."""

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    provenance_ref: str = Field(min_length=16, max_length=128)
    item_id: str = Field(min_length=8, max_length=128)
    source_family: SourceFamily
    source_record_id: str = Field(min_length=1, max_length=500)
    source_cluster_id: str = Field(min_length=1, max_length=500)
    source_path: str | None = Field(default=None, max_length=4000)
    locator: dict[str, JsonValue] = Field(default_factory=dict)
    normalization_audit: ProviderNormalizationAudit | None = None
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_id: str | None = Field(default=None, min_length=1, max_length=200)
    rule_id: str | None = Field(default=None, min_length=1, max_length=200)
    rule_version: str | None = Field(default=None, min_length=1, max_length=100)
    observation_window: dict[str, JsonValue] = Field(default_factory=dict)
    source_fact_hashes: list[str] = Field(default_factory=list, max_length=1000)
    censoring: dict[str, JsonValue] = Field(default_factory=dict)
    rule_output: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_source_fact_hashes(self) -> PrivateProvenanceRecord:
        if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in self.source_fact_hashes):
            raise ValueError("source_fact_hashes must contain SHA-256 hex digests")
        return self


class SafeValidationError(StrictModel):
    loc: list[str | int] = Field(default_factory=list, max_length=20)
    type: str = Field(min_length=1, max_length=200)
    code: str = Field(min_length=1, max_length=200)


class ValidationIssue(StrictModel):
    """Safe validation metadata. Never carries item IDs, values, context, or free text."""

    severity: Literal["error", "warning"]
    code: str = Field(min_length=1, max_length=200)
    loc: list[str | int] = Field(default_factory=list, max_length=20)
    type: str | None = Field(default=None, max_length=200)


class ValidationReport(StrictModel):
    valid: bool
    records_checked: int = Field(ge=0)
    issues: list[ValidationIssue] = Field(default_factory=list)
