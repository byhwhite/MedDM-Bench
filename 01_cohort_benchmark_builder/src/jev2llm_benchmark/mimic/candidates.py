"""Deterministic clinical candidate construction using approved taxonomy coordinates."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Iterable, Sequence

from .cohort import AdmissionRecord, CohortIndex
from .icd import DiagnosisLabel
from .policy import apply_state_policy, state_policy_for
from .timeline import TimelineEvent, early_window, public_timeline


LAB_FAMILY_PATTERNS: dict[str, tuple[str, ...]] = {
    "hepatic_pancreatic": (r"\blipase\b", r"\bamylase\b", r"\bbilirubin\b", r"\b(?:alt|alanine aminotransferase)\b", r"\b(?:ast|aspartate aminotransferase)\b", r"\balkaline phosphatase\b"),
    "renal_metabolic": (r"\bcreatinine\b", r"\b(?:urea|bun|urea nitrogen)\b", r"\bpotassium\b", r"\bsodium\b", r"\b(?:bicarbonate|total co2)\b", r"\bglucose\b", r"\bcalcium\b", r"\bmagnesium\b"),
    "hematologic_inflammatory": (r"\b(?:wbc|white blood cell(?: count)?)\b", r"\bhemoglobin\b", r"\bhematocrit\b", r"\bplatelet(?: count)?\b", r"\b(?:crp|c reactive protein)\b", r"\bprocalcitonin\b", r"\blactate\b"),
}

MEDICATION_FAMILY_PATTERNS: dict[str, tuple[str, ...]] = {
    "supportive": (r"\blactated ringer(?:s)?\b", r"\bnormal saline\b", r"\bsodium chloride\b", r"\bdextrose\b", r"\bacetaminophen\b", r"\bondansetron\b"),
    "antithrombotic": (r"\bheparin\b", r"\benoxaparin\b", r"\bwarfarin\b", r"\baspirin\b", r"\bclopidogrel\b", r"\bticagrelor\b", r"\bprasugrel\b", r"\bapixaban\b", r"\brivaroxaban\b", r"\bdabigatran\b", r"\bfondaparinux\b", r"\bargatroban\b"),
    "antimicrobial": (r"\bvancomycin\b", r"\bpiperacillin(?: tazobactam)?\b", r"\btazobactam\b", r"\bcef[a-z]+\b", r"\bmeropenem\b", r"\bertapenem\b", r"\bimipenem\b", r"\bazithromycin\b", r"\bdoxycycline\b", r"\blevofloxacin\b", r"\bciprofloxacin\b", r"\bamoxicillin\b", r"\bampicillin\b", r"\blinezolid\b", r"\bmetronidazole\b", r"\bfluconazole\b"),
}


@dataclass(frozen=True, slots=True)
class Candidate:
    scenario: str
    organ: str
    task_type: str
    admission_key: str
    subject_key: str
    state: dict[str, Any]
    target: str | bool | float
    quality_score: float = 0.8
    tags: tuple[str, ...] = field(default_factory=tuple)
    secondary_categories: tuple[str, ...] = field(default_factory=tuple)
    scenarios: tuple[str, ...] = field(default_factory=tuple)
    source_facts: tuple[str, ...] = field(default_factory=tuple)
    window: dict[str, Any] = field(default_factory=dict)
    censoring: dict[str, Any] = field(default_factory=dict)
    rule_output: dict[str, Any] = field(default_factory=dict)

    @property
    def outcome_class(self) -> str | None:
        if self.task_type in {"prognosis_outcome", "follow_up_recurrence"} and isinstance(self.target, bool):
            return "positive" if self.target else "negative"
        return None


def _matches(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _normalized_name(value: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", value.casefold())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _classify_name(value: str, dictionary: dict[str, tuple[str, ...]]) -> str | None:
    normalized = _normalized_name(value)
    if not normalized or normalized in {"laboratory test", "medication", "unknown"}:
        return None
    matches = [family for family, patterns in dictionary.items() if _matches(normalized, patterns)]
    return matches[0] if len(matches) == 1 else None


def classify_laboratory_family(labels: Sequence[str]) -> tuple[str, dict[str, Any]]:
    """Classify observed test names, never abnormality flags or result magnitude."""

    unique = tuple(dict.fromkeys(_normalized_name(label) for label in labels if _normalized_name(label)))
    counts: Counter[str] = Counter()
    unclassified = 0
    for label in unique:
        family = _classify_name(label, LAB_FAMILY_PATTERNS)
        if family is None:
            unclassified += 1
        else:
            counts[family] += 1
    if len(unique) < 2:
        target, tie_break = "insufficient", "fewer_than_two_distinct_tests"
    elif not counts:
        target, tie_break = "other", "no_strict_dictionary_match"
    else:
        maximum = max(counts.values())
        leaders = sorted(family for family, count in counts.items() if count == maximum)
        target, tie_break = (leaders[0], "unique_highest_family_count") if len(leaders) == 1 else ("mixed", "top_count_tie_across_families")
    return target, {
        "target": target,
        "family_counts": dict(sorted(counts.items())),
        "distinct_test_count": len(unique),
        "unclassified_test_count": unclassified,
        "tie_break": tie_break,
        "ambiguous": target in {"mixed", "other", "insufficient"},
    }


def classify_medication_family(names: Sequence[str]) -> tuple[str, dict[str, Any]]:
    """Classify documented medications with a strict family dictionary."""

    unique = tuple(dict.fromkeys(_normalized_name(name) for name in names if _normalized_name(name)))
    counts: Counter[str] = Counter()
    unclassified = 0
    for name in unique:
        family = _classify_name(name, MEDICATION_FAMILY_PATTERNS)
        if family is None:
            unclassified += 1
        else:
            counts[family] += 1
    recognized = sorted(counts)
    if not unique:
        target, tie_break = "insufficient", "no_informative_medication_name"
    elif len(recognized) > 1:
        target, tie_break = "mixed", "multiple_recognized_families_are_mixed"
    elif len(recognized) == 1:
        target, tie_break = recognized[0], "single_recognized_family"
    else:
        target, tie_break = "other", "no_strict_dictionary_match"
    return target, {
        "target": target,
        "family_counts": dict(sorted(counts.items())),
        "distinct_medication_count": len(unique),
        "unclassified_medication_count": unclassified,
        "tie_break": tie_break,
        "ambiguous": target in {"mixed", "other", "insufficient"},
    }


def _primary_organ(diagnoses: Sequence[DiagnosisLabel]) -> str:
    return next((diagnosis.organ for diagnosis in diagnoses if diagnosis.organ), "")


def _secondary(diagnoses: Sequence[DiagnosisLabel], *extra: str) -> tuple[str, ...]:
    return tuple(sorted({value for diagnosis in diagnoses for value in diagnosis.secondary_categories} | {value for value in extra if value}))


def _lab_summary(events: Iterable[TimelineEvent]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for event in events:
        if event.kind != "laboratory":
            continue
        entry: dict[str, Any] = {"test": event.label, "value": event.value}
        if event.unit:
            entry["unit"] = event.unit
        values.append(entry)
    return values[:20]


def _named(events: Iterable[TimelineEvent], kind: str, *, limit: int | None = 20) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for event in events:
        if event.kind == kind and event.label and event.label not in seen:
            seen.add(event.label)
            result.append(event.label)
    return result[:limit] if limit is not None else result


def _chief_complaints(events: Iterable[TimelineEvent]) -> list[str]:
    return _named(events, "chief_complaint")


def _vital_summary(events: Iterable[TimelineEvent]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for event in events:
        if event.kind != "vital":
            continue
        entry: dict[str, Any] = {"measure": event.label, "value": event.value}
        if event.unit:
            entry["unit"] = event.unit
        values.append(entry)
    return values[:20]


def _base_state(admission: AdmissionRecord, events: Sequence[TimelineEvent], hours: int, *, task_type: str, scenario: str = "") -> dict[str, Any]:
    # Extraction gold has a strict 0..hours window. Preadmission facts remain
    # available only to the separately defined prospective observation states.
    pre_hours = 0 if task_type in {"investigation_interpretation", "medication", "treatment_procedure"} else 6
    early = early_window(admission, events, hours=hours, include_pre_admission_hours=pre_hours)
    raw_state = {
        "observation_window_hours": hours,
        "admission_context": {"type": admission.admission_type or "unknown", "source": admission.admission_location or "unknown"},
        "early_timeline": public_timeline(admission, early, max_events=30),
        "early_laboratory_results": _lab_summary(early) if task_type != "investigation_interpretation" else [
            {"test": event.label, "value": event.value, **({"unit": event.unit} if event.unit else {})}
            for event in early if event.kind == "laboratory"
        ],
        "early_vital_signs": _vital_summary(early),
        "chief_complaints": _chief_complaints(early),
        "early_medications": _named(early, "medication", limit=None if task_type == "medication" else 20),
        "early_procedures": _named(early, "procedure", limit=None if task_type == "treatment_procedure" else 20),
    }
    return apply_state_policy(raw_state, state_policy_for(task_type, scenario))


def _event_fact(admission: AdmissionRecord, event: TimelineEvent) -> str:
    return f"{event.kind}|{event.hours_from(admission.admitted_at):.2f}|{event.label}|{event.value}|{event.unit}"


def _has_sufficient_early_evidence(events: Sequence[TimelineEvent], admission: AdmissionRecord, hours: int) -> bool:
    early = early_window(admission, events, hours=hours, include_pre_admission_hours=6)
    informative = [event for event in early if event.kind in {"laboratory", "vital", "chief_complaint"}]
    return len(informative) >= 2


def generate_laboratory_candidates(admission: AdmissionRecord, diagnoses: Sequence[DiagnosisLabel], events: Sequence[TimelineEvent], *, hours: int = 24) -> list[Candidate]:
    organ = _primary_organ(diagnoses)
    early_labs = [event for event in early_window(admission, events, hours=hours) if event.kind == "laboratory" and event.label]
    if not organ or not early_labs or len(early_labs) > 1000:
        return []
    state = _base_state(admission, events, hours, task_type="investigation_interpretation", scenario="laboratory_family")
    visible_labs = state.get("early_laboratory_results", [])
    if len(visible_labs) != len(early_labs) or [entry["test"] for entry in visible_labs] != [event.label for event in early_labs]:
        return []
    target, rule_output = classify_laboratory_family([entry["test"] for entry in visible_labs])
    if rule_output["ambiguous"] or rule_output["unclassified_test_count"]:
        return []
    return [Candidate(
        "laboratory_family", organ, "investigation_interpretation", admission.admission_key, admission.subject_key,
        state, target,
        tags=("early_window", "strict_test_family"), secondary_categories=_secondary(diagnoses),
        source_facts=tuple(_event_fact(admission, event) for event in early_labs),
        window={"anchor": "admission", "start_hours": 0, "end_hours": hours}, censoring={"status": "not_applicable"}, rule_output=rule_output,
    )]


def generate_medication_candidates(admission: AdmissionRecord, diagnoses: Sequence[DiagnosisLabel], events: Sequence[TimelineEvent], *, hours: int = 24) -> list[Candidate]:
    organ = _primary_organ(diagnoses)
    early_medication_events = [event for event in early_window(admission, events, hours=hours) if event.kind == "medication" and event.label]
    if not organ or not early_medication_events or len(early_medication_events) > 1000:
        return []
    state = _base_state(admission, events, hours, task_type="medication", scenario="medication_family")
    visible_medications = state.get("early_medications", [])
    if visible_medications != _named(early_medication_events, "medication", limit=None):
        return []
    target, rule_output = classify_medication_family(visible_medications)
    if rule_output["ambiguous"] or rule_output["unclassified_medication_count"]:
        return []
    return [Candidate(
        "medication_family", organ, "medication", admission.admission_key, admission.subject_key,
        state, target,
        tags=("early_window", "strict_medication_family"), secondary_categories=_secondary(diagnoses),
        source_facts=tuple(_event_fact(admission, event) for event in early_medication_events),
        window={"anchor": "admission", "start_hours": 0, "end_hours": hours}, censoring={"status": "not_applicable"}, rule_output=rule_output,
    )]


def generate_procedure_candidates(admission: AdmissionRecord, diagnoses: Sequence[DiagnosisLabel], events: Sequence[TimelineEvent], *, hours: int = 48) -> list[Candidate]:
    organ = _primary_organ(diagnoses)
    # Procedures ICD are date-only. A date cannot establish which side of a
    # partial-day admission/window/discharge boundary a procedure occurred on.
    # No procedure row also cannot establish a negative capture claim.
    if not organ or admission.discharged_at is None:
        return []
    end = min(admission.admitted_at + timedelta(hours=hours), admission.discharged_at)
    procedures_in_window = [
        event for event in events if event.kind == "procedure"
        and event.metadata and event.metadata.get("time_precision") == "date"
        and admission.admitted_at.date() < event.occurred_at.date() < end.date()
    ]
    if not procedures_in_window or len(procedures_in_window) > 1000:
        return []
    # Keep the public procedure list and event timeline to the same unambiguous
    # interior dates; never expose date-only midnight as a false event hour.
    safe_events = [event for event in events if event.kind != "procedure" or event in procedures_in_window]
    state = _base_state(admission, safe_events, hours, task_type="treatment_procedure", scenario="procedure_presence")
    state["early_timeline"] = []  # Date-only ICD rows have no defensible relative hour.
    state["early_procedures"] = _named(procedures_in_window, "procedure", limit=None)
    state["documented_procedures"] = _named(procedures_in_window, "procedure", limit=None)
    # Publish only calendar-day offsets, never absolute (potentially shifted) dates
    # or fabricated hours. The day bound makes the strict interior comparison
    # independently checkable from the public state.
    state["intervention_end_calendar_day_from_admission"] = (end.date() - admission.admitted_at.date()).days
    state["documented_procedure_calendar_days"] = [
        {"procedure": name, "calendar_day_from_admission": day}
        for name, day in dict.fromkeys(
            (event.label, (event.occurred_at.date() - admission.admitted_at.date()).days)
            for event in procedures_in_window
        )
    ]
    return [Candidate(
        "procedure_presence", organ, "treatment_procedure", admission.admission_key, admission.subject_key, state, True,
        tags=("intervention", "date_only_interior_presence"), secondary_categories=_secondary(diagnoses),
        source_facts=tuple(_event_fact(admission, event) for event in procedures_in_window),
        window={"anchor": "admission", "start_hours": 0, "end_hours": hours}, censoring={"status": "positive_date_only_interior"},
        rule_output={"target": True, "procedure_count": len(state["documented_procedures"]), "ambiguous": False},
    )]


def generate_outcome_candidates(admission: AdmissionRecord, diagnoses: Sequence[DiagnosisLabel], events: Sequence[TimelineEvent], *, hours: int = 24) -> list[Candidate]:
    organ = _primary_organ(diagnoses)
    observation_end = admission.admitted_at + timedelta(hours=hours)
    if not organ or admission.discharged_at is None or admission.discharged_at <= observation_end:
        return []
    # Do not assign a negative death label from flag=0 when the discharge
    # disposition says DIED. Missing/invalid flags are unknown, not negative.
    # Contradictory or untimed deaths cannot support prospective outcomes.
    disposition = admission.discharge_location.strip().casefold()
    death_disposition = disposition == "died"
    home_disposition = disposition in {"home", "home health care"}
    if (admission.hospital_expire is None
            or death_disposition and admission.hospital_expire is False
            or home_disposition and admission.hospital_expire is True
            or admission.death_at is not None and (
                admission.hospital_expire is False
                or admission.death_at <= observation_end
                or admission.death_at > admission.discharged_at
            )
            or admission.hospital_expire is True and admission.death_at is None):
        return []
    secondary = _secondary(diagnoses)
    outcomes: list[Candidate] = []
    death_timing_valid = (
        admission.hospital_expire is False and admission.death_at is None and not death_disposition
        or admission.hospital_expire is True and admission.death_at is not None
        and observation_end < admission.death_at <= admission.discharged_at
    )
    if death_timing_valid:
        outcomes.append(Candidate(
            "in_hospital_death", organ, "prognosis_outcome", admission.admission_key, admission.subject_key,
            _base_state(admission, events, hours, task_type="prognosis_outcome", scenario="in_hospital_death"), admission.hospital_expire,
            tags=("in_hospital", "death"), secondary_categories=secondary, source_facts=(f"hospital_expire={admission.hospital_expire}",),
            window={"anchor": "admission", "observation_end": "hospital_discharge"}, censoring={"status": "complete", "basis": "admission_disposition"},
            rule_output={"target": admission.hospital_expire, "ambiguous": False},
        ))
    icu_events = [event for event in events if event.kind in {"transfer", "location"} and "icu" in event.label.casefold() and admission.admitted_at + timedelta(hours=hours) < event.occurred_at <= admission.discharged_at]
    if icu_events:
        outcomes.append(Candidate(
        "icu_transfer", organ, "prognosis_outcome", admission.admission_key, admission.subject_key,
        _base_state(admission, events, hours, task_type="prognosis_outcome", scenario="icu_transfer"), bool(icu_events), quality_score=0.7,
        tags=("icu", "outcome", "review_required"), secondary_categories=_secondary(diagnoses, "icu" if icu_events else ""),
        source_facts=tuple(_event_fact(admission, event) for event in icu_events) or ("icu_transfer_event_count=0",),
        window={"anchor": "admission", "observation_end": "hospital_discharge"}, censoring={"status": "requires_source_completeness_review"},
        rule_output={"target": bool(icu_events), "icu_event_count": len(icu_events), "ambiguous": not bool(icu_events)},
    ))
    non_home = bool(admission.discharge_location and admission.discharge_location.casefold() not in {"home", "home health care"})
    if not admission.discharge_location:
        return outcomes
    outcomes.append(Candidate(
        "non_home_disposition", organ, "prognosis_outcome", admission.admission_key, admission.subject_key,
        _base_state(admission, events, hours, task_type="prognosis_outcome", scenario="non_home_disposition"), non_home, quality_score=0.7,
        tags=("disposition", "outcome", "review_required"), secondary_categories=secondary, source_facts=(f"non_home_disposition={non_home}",),
        window={"anchor": "admission", "observation_end": "hospital_discharge"}, censoring={"status": "complete", "basis": "admission_disposition"},
        rule_output={"target": non_home, "ambiguous": False},
    ))
    return outcomes


def generate_readmission_candidates(index: CohortIndex, admission: AdmissionRecord, events: Sequence[TimelineEvent], *, days: int = 30, hours: int = 24) -> list[Candidate]:
    diagnoses = index.diagnoses.get(admission.admission_key, ())
    organ = _primary_organ(diagnoses)
    if admission.discharged_at is None or not organ or admission.discharged_at <= admission.admitted_at + timedelta(hours=hours):
        return []
    next_visit = index.next_admission(admission)
    horizon_end = admission.discharged_at + timedelta(days=days)
    readmitted = bool(next_visit and admission.discharged_at < next_visit.admitted_at <= horizon_end)
    # The global last admission/discharge date is not a patient-level capture
    # guarantee. Only observed positive readmissions have verifiable labels.
    if not readmitted:
        return []
    follow_up_days = (next_visit.admitted_at - admission.discharged_at).total_seconds() / 86400.0
    state = _base_state(admission, events, hours, task_type="follow_up_recurrence", scenario="readmission")
    state["prediction_horizon_days"] = days
    return [Candidate(
        f"readmission_{days}d", organ, "follow_up_recurrence", admission.admission_key, admission.subject_key, state, readmitted,
        # Selection/censoring are private provenance, not public item metadata.
        tags=("post_discharge", f"horizon_{days}d"), secondary_categories=_secondary(diagnoses),
        source_facts=(f"readmitted_within_horizon={readmitted}", f"horizon_days={days}"),
        window={"anchor": "discharge", "start_days": 0, "end_days": days}, censoring={"status": "observed_positive", "observed_follow_up_days": follow_up_days},
        rule_output={"target": readmitted, "horizon_days": days, "ambiguous": False},
    )]


def generate_high_risk_candidates(admission: AdmissionRecord, diagnoses: Sequence[DiagnosisLabel], events: Sequence[TimelineEvent], *, hours: int = 24) -> list[Candidate]:
    """Create review-only ICD-derived diagnosis candidates; never derive treatment."""

    if not _has_sufficient_early_evidence(events, admission, hours):
        return []
    detected = {scenario for diagnosis in diagnoses for scenario in diagnosis.scenarios}
    result: list[Candidate] = []
    early_facts = tuple(_event_fact(admission, event) for event in early_window(admission, events, hours=hours, include_pre_admission_hours=6) if event.kind in {"laboratory", "vital", "chief_complaint"})
    for scenario in sorted(detected & {"acs", "stroke", "sepsis"}):
        organ = "cardiovascular" if scenario == "acs" else "neurologic" if scenario == "stroke" else _primary_organ(diagnoses)
        if not organ:
            continue
        result.append(Candidate(
            scenario, organ, "diagnosis", admission.admission_key, admission.subject_key,
            _base_state(admission, events, hours, task_type="diagnosis", scenario=scenario), scenario, quality_score=0.6,
            tags=("high_risk", scenario, "icd_derived", "review_required"), secondary_categories=_secondary(diagnoses, "infection" if scenario == "sepsis" else ""), scenarios=(scenario,),
            source_facts=early_facts, window={"anchor": "admission", "start_hours": -6, "end_hours": hours}, censoring={"status": "not_applicable"},
            rule_output={"target": scenario, "basis": "icd_derived", "ambiguous": True},
        ))
    if any(diagnosis.organ == "pancreatic" for diagnosis in diagnoses):
        result.append(Candidate(
            "pancreatic_diagnosis", "pancreatic", "diagnosis", admission.admission_key, admission.subject_key,
            _base_state(admission, events, hours, task_type="diagnosis", scenario="pancreatic_diagnosis"), "pancreatic_disease", quality_score=0.6,
            tags=("high_risk", "pancreatic", "icd_derived", "review_required"), secondary_categories=_secondary(diagnoses), source_facts=early_facts,
            window={"anchor": "admission", "start_hours": -6, "end_hours": hours}, censoring={"status": "not_applicable"},
            rule_output={"target": "pancreatic_disease", "basis": "icd_derived", "ambiguous": True},
        ))
    return result


def generate_candidates(index: CohortIndex, admission: AdmissionRecord, events: Sequence[TimelineEvent], *, early_hours: int = 24, readmission_days: int | Sequence[int] = 30) -> list[Candidate]:
    diagnoses = index.diagnoses.get(admission.admission_key, ())
    result: list[Candidate] = []
    result.extend(generate_high_risk_candidates(admission, diagnoses, events, hours=early_hours))
    result.extend(generate_laboratory_candidates(admission, diagnoses, events, hours=early_hours))
    result.extend(generate_medication_candidates(admission, diagnoses, events, hours=early_hours))
    result.extend(generate_procedure_candidates(admission, diagnoses, events))
    result.extend(generate_outcome_candidates(admission, diagnoses, events, hours=early_hours))
    horizons = (readmission_days,) if isinstance(readmission_days, int) else tuple(readmission_days)
    for days in horizons:
        result.extend(generate_readmission_candidates(index, admission, events, days=days, hours=early_hours))
    return result
