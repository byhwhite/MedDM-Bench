"""Strict deterministic normalization for untrusted provider structuring drafts."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal, Mapping

from pydantic import Field

from ..schemas import StrictModel

EVENT_SOURCE_FIELDS_MAX = 20


class NormalizationOperation(StrictModel):
    """Body-free record of one deterministic draft normalization operation."""

    operation: Literal[
        "evidence_offset_corrected",
        "event_source_fields_filtered",
        "event_source_fields_deduplicated",
        "event_source_fields_truncated",
    ]
    location: str = Field(min_length=1, max_length=200, pattern=r"^[a-z_]+(?:\[\d+\])?(?:\.[a-z_]+)?$")
    input_count: int = Field(ge=0)
    output_count: int = Field(ge=0)


class NormalizationAudit(StrictModel):
    """Private audit containing only structural locations, counts, and operations."""

    operations: list[NormalizationOperation] = Field(default_factory=list, max_length=200)

    @property
    def normalized(self) -> bool:
        return bool(self.operations)


class DraftNormalizationError(ValueError):
    """A provider draft cannot be normalized without guessing or changing content."""

    def __init__(
        self,
        location: list[str | int],
        error_type: str,
        *,
        operations: list[NormalizationOperation] | None = None,
    ) -> None:
        super().__init__("provider draft failed deterministic normalization")
        self.validation_errors = ({"loc": location, "type": error_type},)
        self.audit = NormalizationAudit(operations=list(operations or ()))


def _flatten_paths(
    value: Any,
    *,
    path: str,
    all_paths: set[str],
    string_values: dict[str, str],
) -> None:
    if path:
        all_paths.add(path)
    if isinstance(value, str):
        string_values[path] = value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            _flatten_paths(child, path=child_path, all_paths=all_paths, string_values=string_values)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_paths(
                child,
                path=f"{path}[{index}]",
                all_paths=all_paths,
                string_values=string_values,
            )


def _exact_occurrences(value: str, quote: str) -> list[int]:
    starts: list[int] = []
    offset = 0
    while True:
        start = value.find(quote, offset)
        if start < 0:
            return starts
        starts.append(start)
        offset = start + 1


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _raise(
    location: list[str | int],
    error_type: str,
    operations: list[NormalizationOperation],
) -> None:
    raise DraftNormalizationError(location, error_type, operations=operations)


def normalize_provider_draft(
    draft: Mapping[str, Any],
    candidate_input: Mapping[str, Any],
) -> tuple[dict[str, Any], NormalizationAudit]:
    """Normalize only exact locations/path lists; never rewrite semantic draft content."""

    normalized = deepcopy(dict(draft))
    all_paths: set[str] = set()
    string_values: dict[str, str] = {}
    _flatten_paths(candidate_input, path="", all_paths=all_paths, string_values=string_values)
    operations: list[NormalizationOperation] = []

    evidence = normalized.get("evidence")
    if isinstance(evidence, list):
        for index, raw_span in enumerate(evidence):
            if not isinstance(raw_span, dict):
                continue
            field = raw_span.get("field")
            if isinstance(field, str) and field not in string_values:
                _raise(["evidence", index, "field"], "value_error.field_path_missing", operations)
            quote = raw_span.get("quote")
            start = raw_span.get("start")
            end = raw_span.get("end")
            if not (
                isinstance(field, str)
                and isinstance(quote, str)
                and quote
                and _is_int(start)
                and _is_int(end)
                and field in string_values
            ):
                continue
            source_value = string_values[field]
            expected_end = start + len(quote)
            if start >= 0 and end == expected_end and source_value[start:end] == quote:
                continue
            occurrences = _exact_occurrences(source_value, quote)
            if not occurrences:
                _raise(["evidence", index, "quote"], "value_error.quote_not_found", operations)
            nearest_distance = min(abs(found - start) for found in occurrences)
            nearest = [found for found in occurrences if abs(found - start) == nearest_distance]
            if len(nearest) != 1:
                _raise(["evidence", index, "start"], "value_error.quote_location_ambiguous", operations)
            corrected_start = nearest[0]
            raw_span["start"] = corrected_start
            raw_span["end"] = corrected_start + len(quote)
            operations.append(
                NormalizationOperation(
                    operation="evidence_offset_corrected",
                    location=f"evidence[{index}]",
                    input_count=len(occurrences),
                    output_count=1,
                )
            )

    certainty_source = normalized.get("certainty_source")
    if isinstance(certainty_source, dict):
        certainty_field = certainty_source.get("field")
        if isinstance(certainty_field, str) and certainty_field not in string_values:
            _raise(["certainty_source", "field"], "value_error.field_path_missing", operations)

    required_paths: set[str] = set()
    state_fields = normalized.get("state_fields")
    if isinstance(state_fields, list):
        required_paths.update(field for field in state_fields if isinstance(field, str) and field in all_paths)
    if isinstance(evidence, list):
        required_paths.update(
            span["field"]
            for span in evidence
            if isinstance(span, dict)
            and isinstance(span.get("field"), str)
            and span["field"] in all_paths
        )

    event_structure = normalized.get("event_structure")
    if isinstance(event_structure, list):
        for index, raw_segment in enumerate(event_structure):
            if not isinstance(raw_segment, dict):
                continue
            source_fields = raw_segment.get("source_fields")
            if not isinstance(source_fields, list):
                continue
            location = f"event_structure[{index}].source_fields"
            existing = [field for field in source_fields if isinstance(field, str) and field in all_paths]
            if len(existing) != len(source_fields):
                operations.append(
                    NormalizationOperation(
                        operation="event_source_fields_filtered",
                        location=location,
                        input_count=len(source_fields),
                        output_count=len(existing),
                    )
                )
            unique: list[str] = []
            seen: set[str] = set()
            for field in existing:
                if field not in seen:
                    seen.add(field)
                    unique.append(field)
            if len(unique) != len(existing):
                operations.append(
                    NormalizationOperation(
                        operation="event_source_fields_deduplicated",
                        location=location,
                        input_count=len(existing),
                        output_count=len(unique),
                    )
                )
            selected = unique
            if len(unique) > EVENT_SOURCE_FIELDS_MAX:
                required = [field for field in unique if field in required_paths]
                optional = [field for field in unique if field not in required_paths]
                retained = set((required + optional)[:EVENT_SOURCE_FIELDS_MAX])
                selected = [field for field in unique if field in retained]
                operations.append(
                    NormalizationOperation(
                        operation="event_source_fields_truncated",
                        location=location,
                        input_count=len(unique),
                        output_count=len(selected),
                    )
                )
            raw_segment["source_fields"] = selected

    return normalized, NormalizationAudit(operations=operations)
