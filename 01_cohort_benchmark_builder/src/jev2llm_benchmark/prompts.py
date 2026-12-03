"""Shared provider-neutral semantic tasks for benchmark answering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import _json_compat as orjson

from .composite import CompositeItem
from .schemas import BenchmarkItem, ChoiceCriteria, NoulCriteria, ScoreCriteria

SYSTEM_PROMPT = (
    "You are a medical benchmark answerer. Use only the supplied state and criteria. "
    "The primary organ and task_type use the fixed approved taxonomy; secondary_categories "
    "and scenarios are context only and must not replace those primary coordinates. Return "
    "exactly one JSON object matching the supplied JSON Schema. Do not include markdown, "
    "explanations, patient identifiers, or facts not supported by the state."
)


def multiselect_response_schema(item: CompositeItem) -> dict[str, Any]:
    """Return the strict response schema for a multiselect item.

    Mirrors ``providers.composite_typesafe.composite_request``: one independent
    yes/no judgment per option, which is what JEV answers with. Keeping the shape
    the same on both sides means the same 0.5-threshold readout applies, so an
    accuracy difference is attributable to the model rather than to the readout.
    """

    option_ids = [option.id for option in item.criteria.options]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["claims", "confidence"],
        "properties": {
            "claims": {
                "type": "object",
                "additionalProperties": False,
                "required": option_ids,
                "properties": {
                    value: {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["probability"],
                        "properties": {"probability": {"type": "number", "minimum": 0, "maximum": 1}},
                    }
                    for value in option_ids
                },
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def response_json_schema(item: BenchmarkItem | CompositeItem) -> dict[str, Any]:
    """Return the strict provider-neutral response schema for one benchmark item.

    Every ``const`` is paired with a ``type``. Some strict validators (some OpenAI-compatible
    gateway among them) reject a bare ``const`` with ``schema must have a 'type'
    key``, which would take down all three primitives at once. Adding ``type`` is
    backward compatible with any validator that accepts ``const`` on its own.
    """

    if isinstance(item, CompositeItem):
        return multiselect_response_schema(item)
    criteria = item.criteria
    if isinstance(criteria, ChoiceCriteria):
        option_ids = [option.id for option in criteria.options]
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "option_id", "probabilities", "confidence"],
            "properties": {
                "kind": {"type": "string", "const": "choice"},
                "option_id": {"type": "string", "enum": option_ids},
                "probabilities": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": option_ids,
                    "properties": {value: {"type": "number", "minimum": 0, "maximum": 1} for value in option_ids},
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        }
    if isinstance(criteria, NoulCriteria):
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "probability"],
            "properties": {
                "kind": {"type": "string", "const": "noul"},
                "probability": {"type": "number", "minimum": 0, "maximum": 1},
            },
        }
    if isinstance(criteria, ScoreCriteria):
        level_keys = [str(level.value) for level in criteria.levels]
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "score", "probabilities", "confidence"],
            "properties": {
                "kind": {"type": "string", "const": "score"},
                "score": {
                    "type": "number",
                    "minimum": criteria.levels[0].value,
                    "maximum": criteria.levels[-1].value,
                },
                "probabilities": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": level_keys,
                    "properties": {value: {"type": "number", "minimum": 0, "maximum": 1} for value in level_keys},
                },
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
        }
    raise TypeError(f"unsupported criteria: {type(criteria).__name__}")


def _state_paths(value: Any, prefix: str = "state") -> tuple[str, ...]:
    """Return concrete leaf paths that instructions can cite without copying state values."""

    paths: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}"
            child_paths = _state_paths(child, path)
            paths.extend(child_paths or (path,))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            path = f"{prefix}[{index}]"
            child_paths = _state_paths(child, path)
            paths.extend(child_paths or (path,))
    else:
        paths.append(prefix)
    return tuple(paths)


def state_path_reference(item: BenchmarkItem | CompositeItem) -> str:
    """Describe the exact evidence paths a question must use."""

    paths = _state_paths(item.state)
    if not paths:
        raise ValueError("benchmark item state must contain at least one evidence field")
    quoted = ", ".join(f"`{path}`" for path in paths)
    return f"Use only the evidence/context at these concrete state paths: {quoted}."


def primitive_name(item: BenchmarkItem | CompositeItem) -> str:
    """Return the primitive label for either item type.

    ``CompositeItem.primitive`` is a plain ``str`` while the legacy primitives are
    enums, so ``item.primitive.value`` works for one and not the other.
    """

    primitive = item.primitive
    return primitive.value if hasattr(primitive, "value") else primitive


def multiselect_true_false(item: CompositeItem) -> dict[str, str]:
    """Return the true/false framing for a multiselect claim.

    Same wording as ``providers.composite_typesafe.composite_request`` so the LLM
    and JEV are asked the identical question.
    """

    if item.research_kind == "report_linked_diagnostic":
        return {
            "true": "The source report explicitly links this claim, as specified by the question.",
            "false": "The source report does not explicitly link this claim, as specified by the question.",
        }
    return {
        "true": "The supplied evidence supports this claim.",
        "false": "The supplied evidence does not support this claim.",
    }


def question_instructions(item: BenchmarkItem | CompositeItem) -> dict[str, Any]:
    """Build complete, ID-independent instructions shared by all provider adapters."""

    criteria = item.criteria
    if isinstance(item, CompositeItem):
        return {
            "question": item.question,
            "task_instructions": criteria.instructions,
            "evidence_reference": state_path_reference(item),
            "condition": criteria.condition,
            "answer_semantics": multiselect_true_false(item),
        }
    instructions: dict[str, Any] = {
        "question": item.question,
        "task_instructions": criteria.instructions,
        "evidence_reference": state_path_reference(item),
    }
    if isinstance(criteria, NoulCriteria):
        instructions["condition"] = criteria.condition
        instructions["answer_semantics"] = {
            "yes": f"Return a high yes probability when this complete condition holds: {criteria.condition}. Yes means: {criteria.yes_means}",
            "no": f"Return a low yes probability when this complete condition does not hold: {criteria.condition}. No means: {criteria.no_means}",
        }
    return instructions


def provider_criteria(item: BenchmarkItem | CompositeItem) -> dict[str, Any] | list[dict[str, Any]]:
    """Build complete TypeSafe-compatible criteria while preserving benchmark semantics."""

    criteria = item.criteria
    if isinstance(item, CompositeItem):
        return {
            option.id: {"label": option.label, "description": f"This claim holds exactly when: {option.label}"}
            for option in criteria.options
        }
    if isinstance(criteria, ChoiceCriteria):
        return {
            option.id: {
                "label": option.label,
                "description": option.description or f"Select this option exactly when the answer is {option.label}.",
            }
            for option in criteria.options
        }
    if isinstance(criteria, NoulCriteria):
        return {
            "true": {
                "answer": "yes",
                "condition": criteria.condition,
                "definition": criteria.yes_means,
            },
            "false": {
                "answer": "no",
                "condition_not_satisfied": criteria.condition,
                "definition": criteria.no_means,
            },
        }
    if isinstance(criteria, ScoreCriteria):
        return [
            {"value": level.value, "label": level.label, "description": level.description}
            for level in criteria.levels
        ]
    raise TypeError(f"unsupported criteria: {type(criteria).__name__}")


def semantic_task(item: BenchmarkItem | CompositeItem) -> dict[str, Any]:
    """Build the provider-neutral inference task; question IDs are intentionally absent."""

    return {
        "state": item.state,
        "question": {
            "type": primitive_name(item),
            "instructions": question_instructions(item),
            "criteria": provider_criteria(item),
        },
    }


def structured_task(item: BenchmarkItem) -> dict[str, Any]:
    """Backward-compatible alias for the provider-neutral semantic task."""

    return semantic_task(item)


def openai_messages(item: BenchmarkItem) -> list[dict[str, str]]:
    """Build an OpenAI-compatible prompt without embedding gold or provenance IDs."""

    payload = orjson.dumps(structured_task(item), option=orjson.OPT_SORT_KEYS).decode("utf-8")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": payload},
    ]
