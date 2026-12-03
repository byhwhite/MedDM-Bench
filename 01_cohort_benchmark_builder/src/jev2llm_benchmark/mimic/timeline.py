"""Admission-relative clinical timeline and early-window utilities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

from .cohort import AdmissionRecord, parse_datetime


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    occurred_at: datetime
    kind: str
    label: str
    value: str | float | None = None
    unit: str | None = None
    metadata: Mapping[str, Any] | None = None

    def hours_from(self, start: datetime) -> float:
        return (self.occurred_at - start).total_seconds() / 3600.0


def event_from_row(
    row: Mapping[str, str],
    *,
    kind: str,
    time_fields: tuple[str, ...],
    label: str,
    value_field: str | None = None,
    unit_field: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> TimelineEvent | None:
    occurred_at = next((parse_datetime(row.get(field)) for field in time_fields if parse_datetime(row.get(field))), None)
    if occurred_at is None:
        return None
    raw_value = row.get(value_field, "") if value_field else ""
    value: str | float | None = raw_value or None
    if raw_value:
        try:
            value = float(raw_value)
        except ValueError:
            value = raw_value
    return TimelineEvent(
        occurred_at=occurred_at,
        kind=kind,
        label=label,
        value=value,
        unit=(row.get(unit_field, "") or None) if unit_field else None,
        metadata=metadata,
    )


def admission_timeline(admission: AdmissionRecord, events: Iterable[TimelineEvent]) -> tuple[TimelineEvent, ...]:
    end = admission.discharged_at or datetime.max
    return tuple(sorted((event for event in events if admission.admitted_at <= event.occurred_at <= end), key=lambda event: event.occurred_at))


def early_window(
    admission: AdmissionRecord,
    events: Iterable[TimelineEvent],
    *,
    hours: int = 24,
    include_pre_admission_hours: int = 0,
) -> tuple[TimelineEvent, ...]:
    start = admission.admitted_at - timedelta(hours=max(0, include_pre_admission_hours))
    end = admission.admitted_at + timedelta(hours=hours)
    if admission.discharged_at is not None:
        end = min(end, admission.discharged_at)
    return tuple(sorted((event for event in events if start <= event.occurred_at <= end), key=lambda event: event.occurred_at))


def public_timeline(admission: AdmissionRecord, events: Iterable[TimelineEvent], *, max_events: int = 40) -> list[dict[str, Any]]:
    """Return relative-time facts only; no source IDs or absolute dates."""

    result: list[dict[str, Any]] = []
    for event in sorted(events, key=lambda value: value.occurred_at)[:max_events]:
        entry: dict[str, Any] = {
            "hours_from_admission": round(event.hours_from(admission.admitted_at), 2),
            "kind": event.kind,
            "label": event.label,
        }
        if event.value not in (None, ""):
            entry["value"] = event.value
        if event.unit:
            entry["unit"] = event.unit
        if event.metadata:
            for key in ("route", "phase"):
                value = event.metadata.get(key)
                if value not in (None, ""):
                    entry[key] = value
        result.append(entry)
    return result
