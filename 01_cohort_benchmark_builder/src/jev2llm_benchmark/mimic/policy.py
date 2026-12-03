"""Per-question public-state policies for MIMIC benchmark items.

The policy separates retrospective extraction from prospective prediction and keeps
post-anchor labels, outcomes, and answer-bearing note sections out of public state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class QuestionClass(str, Enum):
    FACTUAL = "factual"
    RETROSPECTIVE_EXTRACTION = "retrospective_extraction"
    PROSPECTIVE = "prospective"


_COMMON_FIELDS = frozenset({"observation_window_hours", "admission_context"})
_ALWAYS_FORBIDDEN = frozenset(
    {
        "diagnosis_titles",
        "diagnosis_codes",
        "diagnoses",
        "icd_code",
        "icd_codes",
        "target_icd",
        "target_diagnosis",
        "final_diagnosis",
        "discharge_diagnosis",
        "discharge_diagnoses",
        "discharge_summary_excerpt",
        "hospital_course",
        "brief_hospital_course",
        "hospital_expire",
        "hospital_expire_flag",
        "deathtime",
        "death_at",
        "discharge_location",
        "impression",
        "outcome",
        "gold",
        "answer",
    }
)


@dataclass(frozen=True, slots=True)
class StatePolicy:
    question_class: QuestionClass
    allowed_fields: frozenset[str]
    forbidden_fields: frozenset[str]
    allowed_event_kinds: frozenset[str]
    allow_notes: bool = False
    allowed_note_fields: frozenset[str] = frozenset()
    hidden_note_sections: frozenset[str] = frozenset(
        {"discharge diagnosis", "final diagnosis", "hospital course", "brief hospital course", "impression"}
    )


def state_policy_for(
    task_type: str,
    scenario: str = "",
    *,
    explicit_note_extraction: bool = False,
    note_kind: str | None = None,
) -> StatePolicy:
    """Return the temporal and field policy for one generated question.

    Notes are denied by default. The only currently supported opt-in is a radiology
    investigation extraction, where ``impression`` remains hidden as the answer
    section and only indication/findings may be supplied.
    """

    if task_type in {"screening_risk", "diagnosis", "differential_diagnosis", "prognosis_outcome", "follow_up_recurrence"}:
        question_class = QuestionClass.PROSPECTIVE
    elif task_type == "adverse_event_complication":
        question_class = QuestionClass.PROSPECTIVE
    elif task_type in {"investigation_interpretation", "medication", "treatment_procedure"}:
        question_class = QuestionClass.RETROSPECTIVE_EXTRACTION
    else:
        question_class = QuestionClass.FACTUAL

    allowed_fields = set(_COMMON_FIELDS)
    allowed_event_kinds: set[str] = set()
    forbidden_fields = set(_ALWAYS_FORBIDDEN)

    if task_type == "investigation_interpretation":
        allowed_fields.update({"early_timeline", "early_laboratory_results"})
        allowed_event_kinds.add("laboratory")
        forbidden_fields.update({"flag", "abnormal_flag", "abnormal_flags", "laboratory_abnormal_flags", "follow_up_diagnosis"})
    elif task_type == "medication":
        allowed_fields.update({"early_timeline", "early_medications"})
        allowed_event_kinds.add("medication")
        forbidden_fields.update({"stop_time", "stoptime", "future_medications", "post_anchor_medications"})
    elif task_type == "treatment_procedure" and question_class != QuestionClass.PROSPECTIVE:
        allowed_fields.update({"early_timeline", "early_procedures", "documented_procedures", "documented_procedure_calendar_days", "intervention_end_calendar_day_from_admission"})
        allowed_event_kinds.add("procedure")
    elif task_type == "adverse_event_complication":
        allowed_fields.update({"early_timeline", "early_laboratory_results", "early_vital_signs", "chief_complaints"})
        allowed_event_kinds.update({"laboratory", "vital", "chief_complaint"})
    else:
        # Prospective diagnosis, treatment, prognosis, and follow-up states are
        # deliberately limited to observations available by the question anchor.
        allowed_fields.update({"early_timeline", "early_laboratory_results", "early_vital_signs", "chief_complaints"})
        allowed_event_kinds.update({"laboratory", "vital", "chief_complaint"})
        if task_type == "follow_up_recurrence":
            allowed_fields.add("prediction_horizon_days")

    allow_notes = False
    allowed_note_fields: set[str] = set()
    if explicit_note_extraction and task_type == "investigation_interpretation" and note_kind == "radiology":
        allow_notes = True
        allowed_fields.add("radiology_report_excerpts")
        allowed_note_fields.update({"indication", "findings"})
        # The target-bearing interpretation is always hidden.
        forbidden_fields.add("impression")

    return StatePolicy(
        question_class=question_class,
        allowed_fields=frozenset(allowed_fields),
        forbidden_fields=frozenset(forbidden_fields),
        allowed_event_kinds=frozenset(allowed_event_kinds),
        allow_notes=allow_notes,
        allowed_note_fields=frozenset(allowed_note_fields),
    )


def _filtered_value(value: Any, policy: StatePolicy) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _filtered_value(child, policy)
            for key, child in value.items()
            if str(key).casefold().replace(" ", "_") not in policy.forbidden_fields
        }
    if isinstance(value, list):
        return [_filtered_value(child, policy) for child in value]
    if isinstance(value, tuple):
        return [_filtered_value(child, policy) for child in value]
    return value


def apply_state_policy(state: Mapping[str, Any], policy: StatePolicy) -> dict[str, Any]:
    """Project a candidate state onto its allowlist and temporal evidence kinds."""

    public: dict[str, Any] = {}
    for key, raw_value in state.items():
        normalized_key = str(key).casefold().replace(" ", "_")
        if normalized_key not in policy.allowed_fields or normalized_key in policy.forbidden_fields:
            continue
        value = _filtered_value(raw_value, policy)
        if normalized_key == "early_timeline" and isinstance(value, list):
            value = [
                event
                for event in value
                if isinstance(event, Mapping) and str(event.get("kind", "")) in policy.allowed_event_kinds
            ]
        elif normalized_key == "radiology_report_excerpts" and isinstance(value, list):
            if not policy.allow_notes:
                continue
            value = [
                {
                    str(section): text
                    for section, text in report.items()
                    if str(section).casefold().replace("_", " ") in policy.allowed_note_fields
                }
                for report in value
                if isinstance(report, Mapping)
            ]
            value = [report for report in value if report]
        public[normalized_key] = value
    return public
