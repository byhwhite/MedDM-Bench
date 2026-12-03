"""Provider-neutral prompts and JSON Schema for candidate structuring."""

from __future__ import annotations

from enum import Enum
from typing import Any

from .. import _json_compat as orjson

from ..schemas import ClinicalScenario, Difficulty, GoldGrade, OrganSystem, Primitive, SecondaryCategory, TaskType
from .schemas import ExistingItemReview, StructureProposal

STRUCTURING_SYSTEM_PROMPT = """You structure medical benchmark candidates; you do not answer from medical knowledge.
Use only the supplied candidate_input. Every evidence quote MUST be copied byte-for-byte from a supplied string field, with exact zero-based Python string start/end offsets into that field. Never introduce an external medical fact, guideline, causal claim, diagnosis, treatment, or prognosis that is not explicitly present in the input.
The user payload contains the complete decoded_draft_json_schema, approved_enums, exact available_state_fields, exact available_evidence_string_fields, three complete format-only non-medical examples, and a mode-specific complete template. Those are binding. Never invent a field, enum value, or path. Omit no required field. additionalProperties=false applies at every object level.
Paths are relative to candidate_input. Never prefix them with candidate_input. For PMC, the main source string path is exactly text. For a formal MIMIC BenchmarkItem, state paths are exactly state.<key> (and list indices use [0]); a bare state key is invalid.
Use exactly one approved primary_organ and one approved task_type. If required_targets is present, primary_organ and task_type MUST equal it exactly; disagreement is invalid and will be rejected locally. secondary_categories and scenarios may contain only approved values.
Select state_fields only from available_state_fields and only when needed to answer the drafted question. Select evidence.field and certainty_source.field only from available_evidence_string_fields. Do not put gold answers, source identifiers, provenance, or future information into public state/question. For sliced PMC inputs, use selected_passages[i].text and offsets relative to that field; offset_mapping explicitly maps the slice to the full normalized source text.
Every event_structure entry has exactly sequence, source_fields, and summary. source_fields must use supplied available_state_fields or available_evidence_string_fields; do not create event/audit/rationale/finding wrappers.
Choice: gold_candidate.option_id and acceptable_option_ids must be listed criteria option IDs. Keep none_of_the_above distinct from insufficient_evidence: none means the evidence supports an unlisted answer; insufficient means the supplied evidence cannot decide.
Noul: probability is in [0,1], and label is true, false, or null. Score: define 2-10 strictly increasing concrete levels and choose one configured value as gold.
Suggest G1/G2 only when certainty_source identifies an explicit source label, deterministic rule, or exact documented fact. Any complex semantic judgment performed by the model is G3 and requires_review=true. Set leakage flags conservatively.
In review_existing_item_without_changing_gold mode, audit only the supplied item. The decoded object MUST be ExistingItemReview and MUST NOT contain gold_candidate, gold_grade_suggestion, certainty_source, item_id, mode, audit, summary, or any wrapper. Do not infer, restate, or alter gold.
In build_item_and_gold_proposal mode, the decoded object MUST be StructureProposal itself. It MUST NOT be a BenchmarkItem, summary, audit object, or wrapper.
Return exactly one JSON object without markdown or commentary. The outer response has exactly one field named draft_json. draft_json MUST be a JSON string, not an object. Decoding that string once MUST yield the complete mode-specific object itself, with all required fields and no extra fields."""


def _provider_strict_schema(node: Any) -> None:
    if isinstance(node, dict):
        properties = node.get("properties")
        if node.get("type") == "object" and isinstance(properties, dict):
            node["additionalProperties"] = False
            node["required"] = list(properties)
        for value in node.values():
            _provider_strict_schema(value)
    elif isinstance(node, list):
        for value in node:
            _provider_strict_schema(value)


def proposal_json_schema(*, review_only: bool = False) -> dict[str, Any]:
    """Return the complete local-validation contract for prompts and diagnostics."""

    model = ExistingItemReview if review_only else StructureProposal
    schema = model.model_json_schema()
    _provider_strict_schema(schema)
    return schema


def gateway_proposal_json_schema() -> dict[str, Any]:
    """Return a deliberately flat schema accepted by limited OpenAI-compatible gateways."""

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["draft_json"],
        "properties": {
            "draft_json": {
                "type": "string",
                "description": "Complete proposal encoded as one strict JSON object string.",
            }
        },
    }


def _enum_values(enum_type: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_type]


def _flatten_paths(value: Any, *, path: str, strings_only: bool, output: list[str]) -> None:
    if path and (not strings_only or isinstance(value, str)):
        output.append(path)
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten_paths(child, path=f"{path}.{key}" if path else str(key), strings_only=strings_only, output=output)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_paths(child, path=f"{path}[{index}]", strings_only=strings_only, output=output)


def _available_paths(candidate_input: dict[str, Any], *, strings_only: bool = False) -> list[str]:
    paths: list[str] = []
    _flatten_paths(candidate_input, path="", strings_only=strings_only, output=paths)
    return sorted(set(paths))


def _approved_enums() -> dict[str, list[str]]:
    return {
        "primary_organ": _enum_values(OrganSystem),
        "task_type": _enum_values(TaskType),
        "primitive": _enum_values(Primitive),
        "difficulty": _enum_values(Difficulty),
        "gold_grade_suggestion": _enum_values(GoldGrade),
        "secondary_categories": _enum_values(SecondaryCategory),
        "scenarios": _enum_values(ClinicalScenario),
        "certainty_source.kind": [
            "explicit_source_label",
            "deterministic_rule",
            "exact_documented_fact",
            "llm_semantic_judgment",
        ],
    }


def _format_examples() -> dict[str, Any]:
    common = {
        "primary_organ": "cardiovascular",
        "task_type": "investigation_interpretation",
        "event_structure": [
            {"sequence": 1, "source_fields": ["text"], "summary": "The source reports a measured value."}
        ],
        "state_fields": ["text"],
        "evidence": [{"field": "text", "quote": "blue marker", "start": 4, "end": 15}],
        "gold_grade_suggestion": "G2",
        "certainty_source": {
            "kind": "exact_documented_fact",
            "field": "text",
            "value": "The blue marker is at station 2.",
            "rule": "Use the exact documented source statement.",
        },
        "difficulty": "easy",
        "secondary_categories": [],
        "scenarios": [],
        "leakage_flags": {
            "answer_in_question": False,
            "answer_in_state": False,
            "unsupported_external_fact": False,
            "identifier_or_phi": False,
            "temporal_leakage": False,
            "notes": [],
        },
        "requires_review": False,
    }
    choice = {
        **common,
        "primitive": "choice",
        "question": "Which station is explicitly named for the blue marker?",
        "criteria": {
            "kind": "choice",
            "instructions": "Choose the station explicitly stated in the source.",
            "options": [
                {"id": "station_1", "label": "Station 1", "description": None},
                {"id": "station_2", "label": "Station 2", "description": None},
                {"id": "insufficient_evidence", "label": "Insufficient evidence", "description": None},
            ],
        },
        "gold_candidate": {"kind": "choice", "option_id": "station_2", "acceptable_option_ids": []},
    }
    noul = {
        **common,
        "primitive": "noul",
        "question": "Does the source explicitly place the blue marker at station 2?",
        "criteria": {
            "kind": "noul",
            "instructions": "Estimate whether the stated condition is true using only the source.",
            "condition": "The blue marker is at station 2.",
            "yes_means": "The source explicitly supports the condition.",
            "no_means": "The source explicitly contradicts the condition.",
        },
        "gold_candidate": {"kind": "noul", "probability": 1.0, "label": True},
    }
    score = {
        **common,
        "primitive": "score",
        "question": "What station number is explicitly assigned to the blue marker?",
        "criteria": {
            "kind": "score",
            "instructions": "Choose the explicitly documented station number.",
            "levels": [
                {"value": 1, "label": "Station 1", "description": "The source assigns station number 1."},
                {"value": 2, "label": "Station 2", "description": "The source assigns station number 2."},
                {"value": 3, "label": "Station 3", "description": "The source assigns station number 3."},
            ],
        },
        "gold_candidate": {"kind": "score", "value": 2, "tolerance": 0.0},
    }
    return {"choice": choice, "noul": noul, "score": score}


def _mode_template(*, review_only: bool, source_family: str, sliced_pmc: bool = False) -> dict[str, Any]:
    base: dict[str, Any] = {
        "primary_organ": "<approved primary_organ>",
        "task_type": "<approved task_type>",
        "primitive": "<choice|noul|score; must match criteria.kind>",
        "event_structure": [
            {"sequence": 1, "source_fields": ["<available path>"], "summary": "<source-grounded event summary>"}
        ],
        "question": "<question grounded only in candidate_input>",
        "criteria": "<one complete canonical criteria object from format_examples>",
        "state_fields": [
            "selected_passages[0].text"
            if source_family == "pmc_patients" and sliced_pmc
            else "text"
            if source_family == "pmc_patients"
            else "state.<key>"
        ],
        "evidence": [{"field": "<available string path>", "quote": "<exact substring>", "start": 0, "end": 1}],
        "difficulty": "<easy|medium|hard>",
        "secondary_categories": [],
        "scenarios": [],
        "leakage_flags": {
            "answer_in_question": False,
            "answer_in_state": False,
            "unsupported_external_fact": False,
            "identifier_or_phi": False,
            "temporal_leakage": False,
            "notes": [],
        },
        "requires_review": False,
    }
    if review_only:
        base["review_notes"] = []
    else:
        base.update(
            {
                "gold_candidate": "<one complete canonical gold object matching primitive>",
                "gold_grade_suggestion": "<G1|G2|G3>",
                "certainty_source": {
                    "kind": "<approved certainty kind>",
                    "field": "<available string path>",
                    "value": "<exact entire value at field path>",
                    "rule": None,
                },
            }
        )
    return base


def structuring_messages(
    candidate_input: dict[str, Any],
    *,
    source_family: str,
    review_only: bool,
    include_full_schema: bool = True,
) -> list[dict[str, str]]:
    del include_full_schema  # Full constraints are mandatory even when the gateway uses a flat outer schema.
    decoded_type = "ExistingItemReview" if review_only else "StructureProposal"
    payload = {
        "mode": "review_existing_item_without_changing_gold" if review_only else "build_item_and_gold_proposal",
        "source_family": source_family,
        "draft_json_contract": (
            f"draft_json is a JSON string. Decode it exactly once. The result must be the complete {decoded_type} "
            "object itself, not a summary/audit/wrapper, with every required field and no additional fields."
        ),
        "path_rules": {
            "root": "All paths are relative to candidate_input; never prefix candidate_input.",
            "pmc": "Unsliced input uses text. Balanced sliced input uses selected_passages[i].text; evidence offsets are relative to that exact field, and selected_passages[i].offset_mapping gives normalized-source offsets.",
            "mimic_formal_item": "BenchmarkItem state strings use state.<key>, for example state.summary.",
        },
        "required_targets": (
            {
                "primary_organ": candidate_input["target_organ"],
                "task_type": candidate_input["target_task_type"],
                "enforcement": "Both proposal fields must match exactly; local validation rejects disagreement.",
            }
            if isinstance(candidate_input.get("target_organ"), str)
            and isinstance(candidate_input.get("target_task_type"), str)
            else None
        ),
        "approved_enums": _approved_enums(),
        "available_state_fields": _available_paths(candidate_input),
        "available_evidence_string_fields": _available_paths(candidate_input, strings_only=True),
        "decoded_draft_json_schema": proposal_json_schema(review_only=review_only),
        "canonical_non_medical_format_examples": _format_examples(),
        "mode_specific_complete_template": _mode_template(
            review_only=review_only,
            source_family=source_family,
            sliced_pmc=isinstance(candidate_input.get("selected_passages"), list),
        ),
        "candidate_input": candidate_input,
    }
    return [
        {"role": "system", "content": STRUCTURING_SYSTEM_PROMPT},
        {"role": "user", "content": orjson.dumps(payload, option=orjson.OPT_SORT_KEYS).decode("utf-8")},
    ]
