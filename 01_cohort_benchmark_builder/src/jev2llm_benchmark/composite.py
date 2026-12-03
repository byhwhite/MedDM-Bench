"""Isolated multiselect research protocol; not a formal/clinical quality validator.

Labels are self-contained independent claims, never references to option letters.
4--6 options and 2--3 correct claims are generation preferences, not schema limits.
Public state must be prepared/masked upstream; private reports never enter requests.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from typing import Annotated, Any, Literal

from pydantic import Field, JsonValue, StrictStr, field_serializer, field_validator, model_validator

from .schemas import (
    BenchmarkItem, GoldRecord, ItemMetadata, PrivateProvenanceRecord, StrictModel,
    OrganSystem, TaskType,
)

COMPOSITE_VERSION = "research-composite-v1"
THRESHOLD = 0.5
PREFERRED_OPTION_COUNTS = (4, 5, 6)
PREFERRED_CORRECT_COUNTS = (2, 3)
OptionId = Annotated[StrictStr, Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
Text = Annotated[StrictStr, Field(min_length=1)]


class CompositeOption(StrictModel):
    id: OptionId
    label: Annotated[StrictStr, Field(min_length=1, max_length=2000)]


class CompositeCriteria(StrictModel):
    kind: Literal["multiselect"] = "multiselect"
    instructions: Text
    condition: Literal["each_option_is_an_independent_claim"] = "each_option_is_an_independent_claim"
    options: list[CompositeOption] = Field(min_length=3, max_length=20)

    @model_validator(mode="after")
    def unique_options(self) -> CompositeCriteria:
        if len({o.id for o in self.options}) != len(self.options):
            raise ValueError("duplicate_option_ids")
        if len({o.label.strip().casefold() for o in self.options}) != len(self.options):
            raise ValueError("duplicate_option_labels")
        if any(not o.label.strip() for o in self.options):
            raise ValueError("empty_option_claim")
        return self


class CompositeMetadata(ItemMetadata):
    gold_grade: Literal["G3"] = "G3"
    reviewed: Literal[False] = False
    generation_method: Literal["model-assisted-research"] = "model-assisted-research"


class CompositeItem(StrictModel):
    # Separate type intentionally prevents old BenchmarkItem consumers accepting it.
    schema_version: Literal["research-composite-v1"] = COMPOSITE_VERSION
    item_id: Annotated[StrictStr, Field(min_length=8, max_length=128, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
    primitive: Literal["multiselect"] = "multiselect"
    organ: OrganSystem
    task_type: TaskType
    question: Annotated[StrictStr, Field(min_length=1, max_length=8000)]
    state: dict[str, JsonValue]
    criteria: CompositeCriteria
    metadata: CompositeMetadata
    research_kind: Literal["evidence_multiselect", "report_linked_diagnostic"] = "evidence_multiselect"

    @model_validator(mode="after")
    def valid_research_kind(self) -> CompositeItem:
        if self.research_kind == "report_linked_diagnostic" and self.task_type != TaskType.DIAGNOSIS:
            raise ValueError("report_linked_diagnostic_requires_diagnosis_cell")
        return self


class CompositeAnswer(StrictModel):
    kind: Literal["multiselect"] = "multiselect"
    correct_option_ids: frozenset[OptionId] = Field(min_length=2)

    @field_validator("correct_option_ids", mode="before")
    @classmethod
    def no_duplicate_ids(cls, value: Any) -> Any:
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise ValueError("correct_option_ids_must_be_a_set_or_array")
        if any(not isinstance(v, str) for v in value) or len(value) != len(set(value)):
            raise ValueError("invalid_correct_option_ids")
        return value

    @field_serializer("correct_option_ids", when_used="json")
    def sorted_ids(self, value: frozenset[str]) -> list[str]:
        return sorted(value)


class CompositeGold(StrictModel):
    schema_version: Literal["research-composite-v1"] = COMPOSITE_VERSION
    item_id: Annotated[StrictStr, Field(min_length=8, max_length=128)]
    answer: CompositeAnswer
    grade: Literal["G3"] = "G3"
    reviewed: Literal[False] = False
    gold_basis: Literal["source_linked_model_assisted"] = "source_linked_model_assisted"


class OptionSupport(StrictModel):
    """Private explanation for inclusion OR exclusion plus an exact source quote.

    verified records GPT verification, not human review or a clinical guarantee.
    Structural validation cannot establish the truth of the explanation.
    """
    support: Text
    source_quote: Text
    verified: Literal[True]


class CompositePrivate(PrivateProvenanceRecord):
    schema_version: Literal["research-composite-v1"] = COMPOSITE_VERSION
    source_report: Text
    option_support: dict[OptionId, OptionSupport]
    verifier: Literal["gpt"] = "gpt"
    # Requested identity by default; do not invent an actual model from null receipts.
    verification_model: Text
    verification_model_basis: Literal["requested", "provider_reported"] = "requested"

    @model_validator(mode="after")
    def source_binding(self) -> CompositePrivate:
        digest = hashlib.sha256(self.source_report.encode("utf-8")).hexdigest()
        if self.content_sha256 != digest:
            raise ValueError("source_report_hash_mismatch")
        if any(not s.support.strip() or not s.source_quote.strip()
               or s.source_quote not in self.source_report for s in self.option_support.values()):
            raise ValueError("option_support_requires_exact_source_quote")
        return self


def _row(value: Mapping[str, Any] | str | bytes) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, entry in pairs:
            if key in result:
                raise ValueError("duplicate_json_key")
            result[key] = entry
        return result

    if isinstance(value, (str, bytes)):
        value = json.loads(value, object_pairs_hook=unique)
    if not isinstance(value, Mapping):
        raise ValueError("research_row_must_be_an_object")
    return dict(value)


def parse_research_item(value: Mapping[str, Any] | str | bytes) -> BenchmarkItem | CompositeItem:
    row = _row(value)
    cls = CompositeItem if row.get("primitive") == "multiselect" else BenchmarkItem
    return cls.model_validate(row)


def parse_research_gold(value: Mapping[str, Any] | str | bytes) -> GoldRecord | CompositeGold:
    row = _row(value)
    answer = row.get("answer")
    composite = isinstance(answer, Mapping) and answer.get("kind") == "multiselect"
    return (CompositeGold if composite else GoldRecord).model_validate(row)


def validate_composite_bundle(
    item: CompositeItem, gold: CompositeGold, private: CompositePrivate | None = None,
) -> None:
    """Check IDs/cardinality; with private also check evidence bindings. No quality inference."""
    options = {o.id for o in item.criteria.options}
    correct = gold.answer.correct_option_ids
    if item.item_id != gold.item_id or not correct <= options or not 2 <= len(correct) < len(options):
        raise ValueError("composite_gold_binding_invalid")
    if private is not None:
        # Revalidate mutable nested fields too, rather than trusting a previous load.
        private = CompositePrivate.model_validate(private.model_dump())
        if (private.item_id != item.item_id
                or private.provenance_ref != item.metadata.provenance_ref
                or private.source_family != item.metadata.source_family
                or set(private.option_support) != options):
            raise ValueError("composite_private_binding_invalid")
        if private.source_report in json.dumps(item.model_dump(mode="json"), ensure_ascii=False):
            raise ValueError("private_report_in_public_item")


def validate_probabilities(item: CompositeItem, probabilities: Any) -> dict[str, float]:
    """Independent probabilities: deliberately no simplex or cardinality constraint."""
    if not isinstance(probabilities, Mapping) or set(probabilities) != {o.id for o in item.criteria.options}:
        raise ValueError("probability_option_set_mismatch")
    for value in probabilities.values():
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
            raise ValueError("probability_must_be_finite_number_in_unit_interval")
    return dict(probabilities)


def selected_option_ids(item: CompositeItem, probabilities: Mapping[str, float]) -> frozenset[str]:
    return frozenset(key for key, value in validate_probabilities(item, probabilities).items() if value >= THRESHOLD)


def remap_options(
    item: CompositeItem, gold: CompositeGold, private: CompositePrivate, order: Sequence[str],
) -> tuple[CompositeItem, CompositeGold, CompositePrivate]:
    """Reorder complete claims and anonymize to A..T; synchronize gold and supports.

    order lists OLD IDs. Text is never rewritten: claims must not refer to IDs.
    Inputs are unchanged. A fresh item_id for derivative artifacts is the caller's job.
    """
    validate_composite_bundle(item, gold, private)
    options = {o.id: o for o in item.criteria.options}
    if len(order) != len(options) or set(order) != set(options):
        raise ValueError("option_order_must_be_a_permutation")
    mapping = {old: chr(65 + index) for index, old in enumerate(order)}
    public = item.model_dump(mode="json")
    public["criteria"]["options"] = [{"id": mapping[old], "label": options[old].label} for old in order]
    answer = gold.model_dump(mode="json")
    answer["answer"]["correct_option_ids"] = [mapping[old] for old in order if old in gold.answer.correct_option_ids]
    provenance = private.model_dump(mode="json")
    provenance["option_support"] = {mapping[old]: private.option_support[old].model_dump() for old in order}
    result = (CompositeItem.model_validate(public), CompositeGold.model_validate(answer),
              CompositePrivate.model_validate(provenance))
    validate_composite_bundle(*result)
    return result
