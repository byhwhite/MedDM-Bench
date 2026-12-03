from __future__ import annotations

import csv
import gzip
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from jev2llm_benchmark.io import iter_jsonl
from jev2llm_benchmark.mimic.balance import balance_candidates, reservoir_sample, select_balanced_admissions
from jev2llm_benchmark.mimic.candidates import (
    Candidate,
    classify_laboratory_family,
    classify_medication_family,
    generate_high_risk_candidates,
    generate_laboratory_candidates,
    generate_medication_candidates,
    generate_outcome_candidates,
    generate_procedure_candidates,
    generate_readmission_candidates,
)
from jev2llm_benchmark.mimic.cohort import AdmissionRecord, CohortIndex, build_cohort_index
from jev2llm_benchmark.mimic.icd import DiagnosisLabel, infer_organ, infer_scenarios, infer_secondary_categories
from jev2llm_benchmark.leakage import detect_structural_leakage
from jev2llm_benchmark.mimic.notes import minimal_discharge_slice, minimal_radiology_slice
from jev2llm_benchmark.cli import _write_run_manifest, build_parser
from jev2llm_benchmark.mimic.pipeline import _admission_record, _censoring_report, _medication_events, _write_records
from jev2llm_benchmark.mimic.policy import QuestionClass, apply_state_policy, state_policy_for
from jev2llm_benchmark.mimic.config import MimicSourceConfig
from jev2llm_benchmark.mimic.streaming import iter_csv_rows
from jev2llm_benchmark.mimic.templates import generate_record, template_policy_for
from jev2llm_benchmark.mimic.timeline import TimelineEvent, early_window, public_timeline
from jev2llm_benchmark.privacy import scan_record
from jev2llm_benchmark.providers.http import ProviderError
from jev2llm_benchmark.review import SemanticReviewer
from jev2llm_benchmark.schemas import Primitive
from jev2llm_benchmark.validation import LATEST_V2_CONTRACTS, validate_gold_pair, validate_item


def _write_gzip_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_streaming_gzip_reader_is_bounded(tmp_path: Path) -> None:
    path = tmp_path / "rows.csv.gz"
    _write_gzip_csv(path, [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}])
    assert list(iter_csv_rows(path, columns={"a"}, limit=1)) == [{"a": "1"}]


def test_icd_mapping_covers_priority_scenarios() -> None:
    assert infer_organ("Acute pancreatitis", "K859", "10") == "pancreatic"
    assert "acs" in infer_scenarios("Acute myocardial infarction")
    assert "stroke" in infer_scenarios("Cerebral infarction")
    assert "sepsis" in infer_scenarios("Septic shock")
    assert "infection" in infer_secondary_categories("Septic shock")
    assert "adverse_drug_event" in infer_scenarios("Adverse effect of anticoagulants")


def test_high_risk_candidates_are_review_only_and_do_not_derive_treatment() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1, 12), datetime(2024, 1, 3), None, "URGENT", "ED", "HOME", "", "", False)
    diagnoses = [
        DiagnosisLabel("I21", "10", "Acute myocardial infarction", "cardiovascular", (), ("acs",)),
        DiagnosisLabel("K85", "10", "Acute pancreatitis", "pancreatic", (), ()),
    ]
    events = [
        TimelineEvent(datetime(2024, 1, 1, 12, 30), "chief_complaint", "Chest pain"),
        TimelineEvent(datetime(2024, 1, 1, 13), "laboratory", "Troponin", 2.4, "ng/mL"),
    ]
    candidates = generate_high_risk_candidates(admission, diagnoses, events)
    assert {candidate.task_type for candidate in candidates} == {"diagnosis"}
    assert all("review_required" in candidate.tags for candidate in candidates)
    assert all(template_policy_for(candidate.task_type, candidate.scenario).automatic_release is False for candidate in candidates)


def test_early_window_uses_relative_time_only() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1, 12), datetime(2024, 1, 3), None, "URGENT", "ED", "HOME", "", "", False)
    events = [
        TimelineEvent(datetime(2024, 1, 1, 13), "laboratory", "Lipase", 900.0, "U/L"),
        TimelineEvent(datetime(2024, 1, 3, 1), "laboratory", "Lipase", 300.0, "U/L"),
    ]
    selected = early_window(admission, events, hours=24)
    assert len(selected) == 1
    public = public_timeline(admission, selected)
    assert public[0]["hours_from_admission"] == 1.0
    assert "2024" not in str(public)


def test_note_slicing_is_opt_in_and_hides_answer_sections() -> None:
    discharge = "HISTORY OF PRESENT ILLNESS:\nSeen [**Name**] on 2024-01-02.\nHOSPITAL COURSE:\nImproved with fluids.\nDISCHARGE DIAGNOSIS:\nAcute pancreatitis."
    assert minimal_discharge_slice(discharge) == {}
    sliced = minimal_discharge_slice(discharge, extraction_task=True)
    assert "[**Name**]" not in str(sliced)
    assert "2024-01-02" not in str(sliced)
    assert "hospital_course" not in sliced
    assert "discharge_diagnosis" not in sliced
    radiology = minimal_radiology_slice(
        "INDICATION:\nPain\nFINDINGS:\nMild edema.\nIMPRESSION:\nAcute pancreatitis.",
        extraction_task=True,
    )
    assert radiology == {"indication": "Pain", "findings": "Mild edema."}


def test_templates_are_schema_valid_and_public_ids_are_hashed() -> None:
    state = {
        "observation_window_hours": 24,
        "diagnosis_titles": ["Acute pancreatitis"],
        "hospital_expire": True,
        "discharge_summary_excerpt": {"discharge_diagnosis": "Acute pancreatitis"},
        "early_timeline": [{"hours_from_admission": 1.0, "kind": "laboratory", "label": "Lipase", "value": 900.0}],
    }
    candidate = Candidate("acs", "cardiovascular", "diagnosis", "123456", "999999", state, "acs", 0.95, ("high_risk",), (), ("acs",))
    record = generate_record(candidate, salt="unit-test-secret", reviewed=True, reviewer="unit-test-reviewer")
    assert record.item.primitive == Primitive.CHOICE
    public = record.item.model_dump(mode="json")
    assert "Acute pancreatitis" not in str(public)
    assert "diagnosis_titles" not in public["state"]
    assert "hospital_expire" not in public["state"]
    assert "discharge_summary_excerpt" not in public["state"]
    assert "123456" not in str(public)
    assert "999999" not in str(public)
    assert not scan_record(public)
    assert record.provenance.source_record_id.startswith("sha256:")
    assert record.provenance.source_cluster_id.startswith("sha256:")
    assert record.gold.rule_id == "mimic.diagnosis.icd_review"
    assert record.gold.rule_version
    assert record.provenance.locator["task_type"] == "diagnosis"
    assert record.provenance.locator["template_id"] == "diagnosis.high_risk_family"
    assert record.provenance.rule_id == record.gold.rule_id


@pytest.mark.parametrize(
    ("task_type", "scenario", "target", "primitive", "automatic_release"),
    [
        ("diagnosis", "acs", "acs", Primitive.CHOICE, False),
        ("diagnosis", "stroke", "stroke", Primitive.CHOICE, False),
        ("diagnosis", "sepsis", "sepsis", Primitive.CHOICE, False),
        ("diagnosis", "pancreatic_diagnosis", "pancreatic_disease", Primitive.CHOICE, False),
        ("investigation_interpretation", "laboratory_family", "mixed", Primitive.CHOICE, True),
        ("medication", "medication_family", "supportive", Primitive.CHOICE, True),
        ("treatment_procedure", "procedure_presence", True, Primitive.NOUL, True),
        ("prognosis_outcome", "in_hospital_death", False, Primitive.NOUL, True),
        ("prognosis_outcome", "icu_transfer", True, Primitive.NOUL, False),
        ("prognosis_outcome", "non_home_disposition", True, Primitive.NOUL, False),
        ("follow_up_recurrence", "readmission_30d", False, Primitive.NOUL, False),
    ],
)
def test_templates_are_task_first_for_every_supported_task_scenario(
    task_type: str, scenario: str, target: str | bool, primitive: Primitive, automatic_release: bool
) -> None:
    policy = template_policy_for(task_type, scenario)
    assert policy.primitive == primitive
    assert policy.automatic_release is automatic_release
    candidate = Candidate(scenario, "respiratory", task_type, f"a-{task_type}-{scenario}", f"p-{scenario}", {"observation_window_hours": 24}, target)
    kwargs = {"reviewed": True, "reviewer": "unit-test-reviewer"} if not automatic_release else {}
    record = generate_record(candidate, salt="unit-test-secret", **kwargs)
    assert record.item.task_type.value == task_type
    assert record.item.primitive == primitive


def test_target_not_in_choice_options_is_hard_rejected() -> None:
    candidate = Candidate("medication_family", "respiratory", "medication", "a-invalid", "p-invalid", {"observation_window_hours": 24}, "not-an-option")
    with pytest.raises(ValueError, match="is not an option"):
        generate_record(candidate, salt="unit-test-secret")


def test_scenario_cannot_take_over_another_task_template() -> None:
    with pytest.raises(ValueError, match="unsupported MIMIC task/scenario"):
        generate_record(Candidate("acs", "respiratory", "medication", "a", "p", {}, "antithrombotic"), salt="unit-test-secret")


def test_strict_lab_family_count_and_tie_break() -> None:
    assert classify_laboratory_family(["Lipase", "Creatinine"])[0] == "mixed"
    assert classify_laboratory_family(["Lipase", "Amylase", "Creatinine"])[0] == "hepatic_pancreatic"
    assert classify_laboratory_family(["Troponin", "BNP"])[0] == "other"
    assert classify_laboratory_family(["Lipase"])[0] == "insufficient"


def test_strict_medication_family_and_combination_rule() -> None:
    assert classify_medication_family(["Lactated Ringers"])[0] == "supportive"
    assert classify_medication_family(["Heparin"])[0] == "antithrombotic"
    assert classify_medication_family(["Vancomycin"])[0] == "antimicrobial"
    assert classify_medication_family(["Heparin", "Vancomycin"])[0] == "mixed"
    assert classify_medication_family(["Unmapped drug"])[0] == "other"


def test_family_gold_uses_all_visible_window_facts_without_preadmission_or_truncation() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1, 12), datetime(2024, 1, 3, 12), None, "URGENT", "ED", "HOME", "", "", False)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    prior = admission.admitted_at - timedelta(hours=2)
    start = admission.admitted_at
    labs = [TimelineEvent(prior, "laboratory", "Lipase")] + [TimelineEvent(start + timedelta(minutes=i), "laboratory", "Creatinine") for i in range(35)] + [TimelineEvent(start + timedelta(hours=23), "laboratory", "Sodium")]
    lab = generate_laboratory_candidates(admission, diagnoses, labs)[0]
    assert lab.target == "renal_metabolic"
    assert {entry["test"] for entry in lab.state["early_laboratory_results"]} == {"Creatinine", "Sodium"}
    assert len(lab.state["early_laboratory_results"]) == 36
    assert len(lab.state["early_timeline"]) == 30
    assert len(lab.source_facts) == 36
    assert all(entry["hours_from_admission"] >= 0 for entry in lab.state["early_timeline"])
    meds = [TimelineEvent(prior, "medication", "Vancomycin")] + [TimelineEvent(start + timedelta(minutes=i), "medication", "Heparin") for i in range(35)] + [TimelineEvent(start + timedelta(hours=23), "medication", "Warfarin")]
    medication = generate_medication_candidates(admission, diagnoses, meds)[0]
    assert medication.target == "antithrombotic"
    assert medication.state["early_medications"] == ["Heparin", "Warfarin"]
    assert len(medication.source_facts) == 36
    assert all(entry["hours_from_admission"] >= 0 for entry in medication.state["early_timeline"])
    assert generate_medication_candidates(admission, diagnoses, meds + [TimelineEvent(start + timedelta(hours=23), "medication", "Vancomycin")]) == []
    many_unique = [TimelineEvent(start + timedelta(minutes=i), "medication", f"Heparin strength {i}") for i in range(35)]
    many_unique.append(TimelineEvent(start + timedelta(hours=23), "medication", "Vancomycin"))
    assert generate_medication_candidates(admission, diagnoses, many_unique) == []
    assert generate_laboratory_candidates(admission, diagnoses, [TimelineEvent(start, "laboratory", "Lipase"), TimelineEvent(start + timedelta(hours=1), "laboratory", "Creatinine")]) == []
    assert generate_laboratory_candidates(admission, diagnoses, [TimelineEvent(start, "laboratory", "Lipase")]) == []
    assert generate_laboratory_candidates(admission, diagnoses, labs + [TimelineEvent(start, "laboratory", "Unmapped test")]) == []
    assert generate_medication_candidates(admission, diagnoses, meds + [TimelineEvent(start, "medication", "Unmapped drug")]) == []


def test_prospective_state_policy_has_explicit_allow_and_forbid_lists() -> None:
    policy = state_policy_for("diagnosis", "acs")
    assert policy.question_class == QuestionClass.PROSPECTIVE
    assert "early_laboratory_results" in policy.allowed_fields
    assert "diagnosis_titles" in policy.forbidden_fields
    assert not policy.allow_notes
    public = apply_state_policy(
        {
            "observation_window_hours": 24,
            "diagnosis_titles": ["Acute myocardial infarction"],
            "hospital_expire": True,
            "early_timeline": [
                {"kind": "laboratory", "label": "Troponin", "value": 2.4},
                {"kind": "medication", "label": "Heparin"},
                {"kind": "procedure", "label": "PCI"},
            ],
            "discharge_summary_excerpt": {"discharge_diagnosis": "Acute myocardial infarction"},
        },
        policy,
    )
    assert public["early_timeline"] == [{"kind": "laboratory", "label": "Troponin", "value": 2.4}]
    assert "Acute myocardial infarction" not in str(public)
    assert "hospital_expire" not in public


def test_adverse_event_prospective_state_does_not_use_target_derived_medications() -> None:
    policy = state_policy_for("adverse_event_complication", "adverse_drug_event")
    public = apply_state_policy(
        {
            "early_timeline": [
                {"kind": "medication", "label": "Warfarin"},
                {"kind": "laboratory", "label": "INR", "value": 6.0},
            ],
            "early_medications": ["Warfarin"],
            "early_laboratory_results": [{"test": "INR", "value": 6.0}],
        },
        policy,
    )
    assert public["early_timeline"] == [{"kind": "laboratory", "label": "INR", "value": 6.0}]
    assert "early_medications" not in public


def test_investigation_policy_keeps_values_but_forbids_gold_abnormal_flags() -> None:
    policy = state_policy_for("investigation_interpretation", "laboratory_pattern")
    public = apply_state_policy(
        {
            "early_laboratory_results": [{"test": "Lipase", "value": 900.0, "flag": "abnormal"}],
            "early_timeline": [{"kind": "laboratory", "label": "Lipase", "value": 900.0, "abnormal_flag": True}],
            "follow_up_diagnosis": "Acute pancreatitis",
        },
        policy,
    )
    assert public["early_laboratory_results"] == [{"test": "Lipase", "value": 900.0}]
    assert public["early_timeline"] == [{"kind": "laboratory", "label": "Lipase", "value": 900.0}]
    assert "follow_up_diagnosis" not in public


def test_high_risk_candidates_require_multiple_early_facts() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1, 12), datetime(2024, 1, 3), None, "URGENT", "ED", "HOME", "", "", False)
    diagnoses = [DiagnosisLabel("I21", "10", "Acute myocardial infarction", "cardiovascular", (), ("acs",))]
    assert generate_high_risk_candidates(admission, diagnoses, []) == []
    one_event = [TimelineEvent(datetime(2024, 1, 1, 13), "laboratory", "Troponin", 2.4, "ng/mL")]
    assert generate_high_risk_candidates(admission, diagnoses, one_event) == []


def test_prescriptions_use_starttime_only_and_do_not_move_future_status_early(tmp_path: Path) -> None:
    source = tmp_path / "mimic"
    _write_gzip_csv(
        source / "hosp/prescriptions.csv.gz",
        [
            {
                "hadm_id": "a1",
                "starttime": "2024-01-03 12:00:00",
                "stoptime": "2024-01-01 13:00:00",
                "drug": "Future drug",
                "route": "IV",
                "dose_val_rx": "1",
                "dose_unit_rx": "mg",
            },
            {
                "hadm_id": "a1",
                "starttime": "",
                "stoptime": "2024-01-01 14:00:00",
                "drug": "Stop-only drug",
                "route": "IV",
                "dose_val_rx": "1",
                "dose_unit_rx": "mg",
            },
        ],
    )
    events = [event for _, event in _medication_events(MimicSourceConfig(root=source), {"a1"})]
    assert [event.label for event in events] == ["Future drug"]
    assert events[0].occurred_at == datetime(2024, 1, 3, 12)
    assert events[0].metadata == {"route": "IV", "phase": "started"}


def test_structural_leakage_validator_detects_target_bearing_fields() -> None:
    findings = detect_structural_leakage(
        {
            "diagnosis_titles": ["Acute pancreatitis"],
            "discharge": {"discharge_diagnosis": "Acute pancreatitis"},
            "radiology": {"impression": "Acute stroke"},
            "hospital_expire_flag": 1,
        }
    )
    answers = {finding.answer for finding in findings}
    assert {"diagnosis_titles", "discharge_diagnosis", "impression", "hospital_expire"} <= answers


def test_outcomes_are_independent_noul_templates_not_mixed_score() -> None:
    base_state = {"observation_window_hours": 24, "early_timeline": []}
    readmission = generate_record(Candidate("readmission_30d", "respiratory", "follow_up_recurrence", "a", "p", base_state, True), salt="unit-test-secret")
    death = generate_record(Candidate("in_hospital_death", "respiratory", "prognosis_outcome", "b", "q", base_state, False), salt="unit-test-secret")
    assert readmission.item.primitive == Primitive.NOUL
    assert death.item.primitive == Primitive.NOUL
    with pytest.raises(ValueError, match="unsupported MIMIC task/scenario"):
        generate_record(Candidate("icu_prognosis", "respiratory", "prognosis_outcome", "c", "r", base_state, 3.0), salt="unit-test-secret")


def test_procedure_date_only_requires_unambiguous_interior_positive() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1, 12), datetime(2024, 1, 4, 12), None, "URGENT", "ED", "HOME", "", "", False)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    date_only = {"time_precision": "date"}
    assert generate_procedure_candidates(admission, diagnoses, []) == []
    assert generate_procedure_candidates(admission, diagnoses, [TimelineEvent(datetime(2024, 1, 1), "procedure", "Ambiguous admission day", metadata=date_only)]) == []
    assert generate_procedure_candidates(admission, diagnoses, [TimelineEvent(datetime(2024, 1, 3), "procedure", "Outside 48h", metadata=date_only)]) == []
    positive = generate_procedure_candidates(admission, diagnoses, [TimelineEvent(datetime(2024, 1, 2), "procedure", "Bronchoscopy", metadata=date_only)])
    assert positive[0].target is True
    record = generate_record(positive[0], salt="unit-test-secret")
    assert "clinically significant" not in record.item.question.casefold()
    assert record.item.state["early_timeline"] == []
    assert record.item.state["documented_procedures"] == ["Bronchoscopy"]
    assert record.item.state["intervention_end_calendar_day_from_admission"] == 2
    assert record.item.state["documented_procedure_calendar_days"] == [
        {"procedure": "Bronchoscopy", "calendar_day_from_admission": 1}
    ]
    assert all(
        0 < row["calendar_day_from_admission"] < record.item.state["intervention_end_calendar_day_from_admission"]
        for row in record.item.state["documented_procedure_calendar_days"]
    )
    assert not scan_record(record.item.model_dump(mode="json"))
    assert record.gold.grade.value == "G2"
    repeated = generate_procedure_candidates(admission, diagnoses, [
        TimelineEvent(datetime(2024, 1, 2), "procedure", "Bronchoscopy", metadata=date_only),
        TimelineEvent(datetime(2024, 1, 2), "procedure", "Bronchoscopy", metadata=date_only),
    ])[0]
    assert repeated.state["documented_procedures"] == ["Bronchoscopy"]
    assert repeated.rule_output["procedure_count"] == 1
    repeated_record = generate_record(repeated, salt="unit-test-secret")
    assert repeated_record.gold.rule_output["procedure_count"] == len(repeated_record.item.state["documented_procedures"])
    assert len(repeated_record.item.state["documented_procedure_calendar_days"]) == 1


def test_procedure_dates_remain_visible_even_when_public_event_timeline_is_empty() -> None:
    admitted = datetime(2024, 1, 1, 23)
    admission = AdmissionRecord("synthetic-p", "synthetic-a", admitted, admitted + timedelta(days=5), None,
                                "URGENT", "ED", "HOME", "", "", False)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    events = [TimelineEvent(datetime(2024, 1, 2), "procedure", "Bronchoscopy", metadata={"time_precision": "date"})]
    candidate = generate_procedure_candidates(admission, diagnoses, events, hours=72)[0]
    record = generate_record(candidate, salt="unit-test-secret")
    assert record.item.state["early_timeline"] == []
    assert record.item.state["intervention_end_calendar_day_from_admission"] == 3
    assert record.item.state["documented_procedure_calendar_days"] == [
        {"procedure": "Bronchoscopy", "calendar_day_from_admission": 1}
    ]
    assert "2024" not in str(record.item.state)
    assert not validate_item(record.item) and not validate_gold_pair(record.item, record.gold)


def test_readmission_only_emits_observed_positive_not_global_end_negative() -> None:
    admitted = datetime(2024, 1, 1)
    admission = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=2), None, "URGENT", "ED", "HOME", "", "", False)
    later = AdmissionRecord("p1", "a2", admitted + timedelta(days=10), admitted + timedelta(days=12), None, "URGENT", "ED", "HOME", "", "", False)
    diagnoses = {"a1": (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ()),)}
    end = admitted + timedelta(days=100)
    incomplete = CohortIndex({"a1": admission}, {"p1": (admission,)}, diagnoses, data_end_at=end)
    assert not incomplete.has_complete_follow_up(admission, days=30)
    assert generate_readmission_candidates(incomplete, admission, [], days=30) == []
    observed = CohortIndex({"a1": admission}, {"p1": (admission, later)}, diagnoses, data_end_at=end)
    candidates = generate_readmission_candidates(observed, admission, [], days=30)
    assert candidates[0].target is True
    assert candidates[0].censoring["status"] == "observed_positive"
    record = generate_record(candidates[0], salt="unit-test-secret")
    assert "will" in record.item.question.casefold()
    assert record.gold.rule_id == "mimic.readmission.observed_positive_only"


@pytest.mark.parametrize("scenario", ["readmission_30d", "readmission_90d", "readmission_365d"])
def test_readmission_public_criteria_do_not_disclose_gold_selection(scenario: str) -> None:
    # Synthetic negative exercises the wording only; source generation still
    # emits observed positives, never an unverified negative gold record.
    state = {"observation_window_hours": 24, "prediction_horizon_days": int(scenario.split("_")[1][:-1])}
    records = [
        generate_record(
            Candidate(scenario, "respiratory", "follow_up_recurrence", "synthetic-admission", "synthetic-subject", state, target),
            salt="unit-test-secret",
        )
        for target in (True, False)
    ]
    public_wording = [
        (record.item.question, record.item.criteria.model_dump(mode="json"))
        for record in records
    ]
    assert public_wording[0] == public_wording[1]
    assert records[0].gold.answer.label is True
    assert records[1].gold.answer.label is False
    assert all(record.gold.rule_id == "mimic.readmission.observed_positive_only" for record in records)
    for question, criteria in public_wording:
        assert "distinct subsequent hospital admission" in criteria["condition"]
        assert "horizon" in criteria["condition"]
        assert "No distinct subsequent hospital admission" in criteria["no_means"]
        public_text = f"{question} {criteria}".casefold()
        assert not any(
            leaked in public_text
            for leaked in (
                "gold", "positive-only", "observed positive", "automatically generated",
                "patient-level capture", "inpatient status", "prediction_horizon_days",
                "hadm_id", "subject_id", "rule_id",
            )
        )


def test_generated_follow_up_passes_unchanged_outbound_privacy_gate() -> None:
    admitted = datetime(2024, 1, 1)
    first = AdmissionRecord("synthetic-p", "synthetic-a1", admitted, admitted + timedelta(days=2),
                            None, "URGENT", "ED", "HOME", "", "", False)
    subsequent = AdmissionRecord("synthetic-p", "synthetic-a2", admitted + timedelta(days=9),
                                 admitted + timedelta(days=10), None, "URGENT", "ED", "HOME", "", "", False)
    cohort = CohortIndex({"synthetic-a1": first, "synthetic-a2": subsequent},
                         {"synthetic-p": (first, subsequent)},
                         {"synthetic-a1": (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ()),)})
    candidate = generate_readmission_candidates(cohort, first, [], days=30)[0]
    record = generate_record(candidate, salt="unit-test-secret")
    assert record.gold.answer.label is True
    assert record.gold.rule_id == "mimic.readmission.observed_positive_only"
    assert record.provenance.censoring["status"] == "observed_positive"
    assert "observed_positive" not in record.item.metadata.tags
    assert template_policy_for(candidate.task_type, candidate.scenario).automatic_release is False
    assert (record.item.metadata.generation_method, record.gold.rule_version) == LATEST_V2_CONTRACTS["mimic"][:2]
    assert not validate_item(record.item) and not validate_gold_pair(record.item, record.gold)
    assert "distinct subsequent hospital admission" in record.item.criteria.condition
    assert "hadm_id" not in record.item.criteria.condition
    adapter = SemanticReviewer(base_url="https://example.invalid/v1", model="synthetic-model")
    payload = adapter.request_payload(record.item, source_family="mimic")
    assert "distinct subsequent hospital admission" in payload["messages"][1]["content"]
    assert "hadm_id" not in str(payload)

    unsafe = record.item.model_copy(deep=True)
    unsafe.criteria.condition += " subject_id: 12345678"
    with pytest.raises(ProviderError) as error:
        adapter.request_payload(unsafe, source_family="mimic")
    assert error.value.error_code == "review.input_unsafe"


@pytest.mark.parametrize("admission_type", [
    "AMBULATORY OBSERVATION", "DIRECT EMER.", "DIRECT OBSERVATION", "ELECTIVE",
    "EU OBSERVATION", "EW EMER.", "OBSERVATION ADMIT",
    "SURGICAL SAME DAY ADMISSION", "URGENT",
])
def test_subsequent_admission_does_not_assert_inpatient_status(admission_type: str) -> None:
    admitted = datetime(2024, 1, 1)
    first = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=2), None, "URGENT", "ED", "HOME", "", "", False)
    overlapping = AdmissionRecord("p1", "overlap", admitted + timedelta(days=1), admitted + timedelta(days=3), None, "EW EMER.", "ED", "HOME", "", "", False)
    following = AdmissionRecord("p1", "a2", admitted + timedelta(days=10), admitted + timedelta(days=11), None, admission_type, "ED", "HOME", "", "", False)
    # The official MIMIC-IV schema defines a hadm_id as a hospital admission,
    # but admission_type classifies urgency and does not certify inpatient status.
    cohort = CohortIndex({"a1": first, "overlap": overlapping, "a2": following}, {"p1": (first, overlapping, following)},
                         {"a1": (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ()),)})
    assert cohort.next_admission(first) == following
    candidates = generate_readmission_candidates(cohort, first, [], days=30)
    assert len(candidates) == 1
    assert candidates[0].target is True
    record = generate_record(candidates[0], salt="unit-test-secret")
    assert "hospital admission" in record.item.question
    assert "inpatient" not in record.item.question.casefold()
    assert "inpatient" not in record.item.criteria.condition.casefold()
    assert record.gold.rule_version == "mimic-gold-policy-4.3.0"
    assert record.item.metadata.generation_method == "mimic_deterministic_v4_3"


def test_short_interval_readmission_preserves_positive_follow_up_duration() -> None:
    admitted = datetime(2024, 1, 1)
    discharged = admitted + timedelta(days=2)
    first = AdmissionRecord("p1", "a1", admitted, discharged, None, "URGENT", "ED", "HOME", "", "", False)
    next_visit = AdmissionRecord("p1", "a2", discharged + timedelta(seconds=30), discharged + timedelta(days=1), None,
                                 "EW EMER.", "ED", "HOME", "", "", False)
    cohort = CohortIndex({"a1": first, "a2": next_visit}, {"p1": (first, next_visit)},
                         {"a1": (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ()),)})
    candidate = generate_readmission_candidates(cohort, first, [])[0]
    assert candidate.censoring["observed_follow_up_days"] == pytest.approx(30 / 86400)
    assert candidate.censoring["observed_follow_up_days"] > 0
    assert generate_record(candidate, salt="unit-test-secret").provenance.censoring["observed_follow_up_days"] > 0


def test_readmission_requires_distinct_admission_id() -> None:
    first = AdmissionRecord("p1", "a1", datetime(2024, 1, 1), datetime(2024, 1, 3), None, "URGENT", "ED", "HOME", "", "", False)
    duplicate = AdmissionRecord("p1", "a1", datetime(2024, 1, 10), datetime(2024, 1, 11), None, "URGENT", "ED", "HOME", "", "", False)
    cohort = CohortIndex({"a1": first}, {"p1": (first, duplicate)}, {"a1": (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ()),)})
    assert cohort.next_admission(first) is None
    assert generate_readmission_candidates(cohort, first, []) == []


def test_outcome_generation_splits_death_icu_and_disposition() -> None:
    admission = AdmissionRecord("p1", "a1", datetime(2024, 1, 1), datetime(2024, 1, 4), datetime(2024, 1, 3), "URGENT", "ED", "REHAB", "", "", True)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    events = [TimelineEvent(datetime(2024, 1, 3), "transfer", "Medical ICU")]
    candidates = generate_outcome_candidates(admission, diagnoses, events)
    assert {candidate.scenario for candidate in candidates} == {"in_hospital_death", "icu_transfer", "non_home_disposition"}
    assert all(isinstance(candidate.target, bool) for candidate in candidates)
    early_icu = [TimelineEvent(datetime(2024, 1, 1, 10), "transfer", "Medical ICU")]
    assert "icu_transfer" not in {candidate.scenario for candidate in generate_outcome_candidates(admission, diagnoses, early_icu)}


@pytest.mark.parametrize(
    ("death_hour", "hospital_expire", "mortality_expected"),
    [
        (1, True, False),    # Death before the 24-hour observation window closes.
        (24, True, False),   # A death exactly at the window end is already observed.
        (25, True, True),    # A supported future in-hospital death.
        (73, True, False),  # Death after discharge conflicts with in-hospital flag.
        (25, False, False), # A death time contradicts the negative death flag.
        (None, True, False), # No timestamp verifies a positive future outcome.
        (None, False, True), # A home discharge with explicit flag=0 supports negative gold.
    ],
)
def test_mortality_forecast_excludes_past_and_uncertain_deaths(
    death_hour: int | None, hospital_expire: bool, mortality_expected: bool
) -> None:
    admitted = datetime(2024, 1, 1)
    death_at = admitted + timedelta(hours=death_hour) if death_hour is not None else None
    admission = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=3), death_at,
                                "URGENT", "ED", "DIED" if hospital_expire else "HOME", "", "", hospital_expire)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    candidates = generate_outcome_candidates(admission, diagnoses, [], hours=24)
    mortality = [candidate for candidate in candidates if candidate.scenario == "in_hospital_death"]
    assert bool(mortality) is mortality_expected
    if mortality:
        assert mortality[0].target is hospital_expire
    if death_hour is not None and death_hour <= 24:
        # No other prospective outcome is valid after the recorded death.
        assert candidates == []


@pytest.mark.parametrize("flag", ["0", "", "unknown"])
def test_died_disposition_never_becomes_negative_death_gold(flag: str) -> None:
    # Synthetic conflicting/unknown sources must not produce a false G2 negative
    # or an automatically derived outcome from a postmortem disposition.
    row = {
        "subject_id": "synthetic-p", "hadm_id": "synthetic-a",
        "admittime": "2024-01-01 00:00:00", "dischtime": "2024-01-04 00:00:00",
        "deathtime": "", "discharge_location": "DIED", "hospital_expire_flag": flag,
    }
    admission = build_cohort_index([row]).admission("synthetic-a")
    assert admission is not None
    assert _admission_record(row) == admission  # Balanced and unbalanced scans agree.
    if flag != "0":
        assert admission.hospital_expire is None
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    assert generate_outcome_candidates(admission, diagnoses, []) == []


@pytest.mark.parametrize("flag", ["", "invalid"])
def test_unknown_death_flag_never_certifies_negative_at_home(flag: str) -> None:
    admission = build_cohort_index([{
        "subject_id": "synthetic-p", "hadm_id": "synthetic-a",
        "admittime": "2024-01-01", "dischtime": "2024-01-04",
        "deathtime": "", "discharge_location": "HOME", "hospital_expire_flag": flag,
    }]).admission("synthetic-a")
    assert admission is not None and admission.hospital_expire is None
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    assert generate_outcome_candidates(admission, diagnoses, []) == []


def test_death_flag_contradicting_home_disposition_is_rejected() -> None:
    admitted = datetime(2024, 1, 1)
    admission = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=3),
                                admitted + timedelta(days=2), "URGENT", "ED", "HOME", "", "", True)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    assert generate_outcome_candidates(admission, diagnoses, []) == []


def test_consistent_death_disposition_retains_timed_positive_gold() -> None:
    admitted = datetime(2024, 1, 1)
    admission = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=3),
                                admitted + timedelta(days=2), "URGENT", "ED", "DIED", "", "", True)
    diagnoses = [DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", (), ())]
    mortality = [c for c in generate_outcome_candidates(admission, diagnoses, []) if c.scenario == "in_hospital_death"]
    assert len(mortality) == 1 and mortality[0].target is True
    record = generate_record(mortality[0], salt="unit-test-secret")
    assert record.gold.grade.value == "G2"
    assert record.gold.rule_version == "mimic-gold-policy-4.3.0"
    assert record.item.metadata.generation_method == "mimic_deterministic_v4_3"


def test_provenance_ref_is_unique_across_templates_and_scenarios() -> None:
    state = {"observation_window_hours": 24}
    death = generate_record(Candidate("in_hospital_death", "respiratory", "prognosis_outcome", "same", "p", state, False), salt="unit-test-secret")
    readmission = generate_record(Candidate("readmission_30d", "respiratory", "follow_up_recurrence", "same", "p", state, False), salt="unit-test-secret")
    assert death.item.metadata.provenance_ref != readmission.item.metadata.provenance_ref


def test_reservoir_is_fixed_seed_and_not_first_n() -> None:
    first = reservoir_sample(range(100), size=8, seed=73)
    second = reservoir_sample(range(100), size=8, seed=73)
    assert first == second
    assert first != tuple(range(8))
    assert max(first) >= 50


def test_balanced_admission_reservoir_covers_late_organs_and_scenarios() -> None:
    admissions: dict[str, AdmissionRecord] = {}
    diagnoses: dict[str, tuple[DiagnosisLabel, ...]] = {}
    for index in range(40):
        hadm = f"a{index}"
        admissions[hadm] = AdmissionRecord(
            f"p{index}", hadm, datetime(2024, 1, 1), None, None, "URGENT", "ED", "HOME", "", "", False
        )
        if index < 30:
            diagnoses[hadm] = (DiagnosisLabel("J18", "10", "Pneumonia", "respiratory", ("infection",), ()),)
        else:
            diagnoses[hadm] = (DiagnosisLabel("I21", "10", "Acute myocardial infarction", "cardiovascular", (), ("acs",)),)
    selected = select_balanced_admissions(admissions, diagnoses, per_organ=3, per_scenario=2, seed=9)
    assert any(int(value[1:]) >= 30 for value in selected.admission_ids)
    assert selected.report["coverage"]["organ/cardiovascular"]["selected"] == 3
    assert selected.report["coverage"]["scenario/acs"]["selected"] == 2


def test_candidate_balance_reports_unsupported_shortage() -> None:
    candidates = [
        Candidate("in_hospital_death", "respiratory", "prognosis_outcome", f"a{index}", f"p{index}", {}, bool(index % 2))
        for index in range(10)
    ]
    balanced = balance_candidates(candidates, per_cell=2, seed=5)
    assert len(balanced.candidates) == 2
    unsupported = balanced.report["coverage"]["respiratory/screening_risk"]
    assert unsupported["shortage"] == 2
    assert unsupported["reason"] == "unsupported_no_auto_publishable_g2_rule"



def test_balance_enforces_caps_class_support_and_cross_task_state_dedup() -> None:
    candidates = [
        Candidate("in_hospital_death", "respiratory", "prognosis_outcome", "a1", "p1", {"facts": ["alpha", "beta", "gamma", "delta"]}, True),
        Candidate("in_hospital_death", "respiratory", "prognosis_outcome", "a2", "p1", {"facts": ["epsilon", "zeta", "eta", "theta"]}, False),
        Candidate("in_hospital_death", "respiratory", "prognosis_outcome", "a3", "p2", {"facts": ["iota", "kappa", "lambda", "mu"]}, False),
        Candidate("readmission_30d", "respiratory", "follow_up_recurrence", "a4", "p3", {"facts": ["alpha", "beta", "gamma", "delta"]}, True),
        Candidate("readmission_30d", "respiratory", "follow_up_recurrence", "a5", "p4", {"facts": ["nu", "xi", "omicron", "pi"]}, False),
    ]
    balanced = balance_candidates(
        candidates, per_cell=3, seed=17, max_per_patient=1, max_per_cell_patient=1,
        max_per_admission=1, max_same_state_across_tasks=1, state_similarity_threshold=0.95,
    )
    assert max(Counter(candidate.subject_key for candidate in balanced.candidates).values()) == 1
    assert max(Counter(candidate.admission_key for candidate in balanced.candidates).values()) == 1
    support = balanced.report["class_support"]["respiratory/prognosis_outcome"]
    assert support["selected"]["positive"] >= 1
    assert support["selected"]["negative"] >= 1
    assert balanced.report["cluster_concentration"]["overall"]["max_share"] <= 0.5
    assert balanced.report["cap_rejections"].get("same_state_across_tasks", 0) + balanced.report["cap_rejections"].get("near_duplicate_state_across_tasks", 0) >= 1


def test_censoring_report_supports_all_horizons() -> None:
    admitted = datetime(2024, 1, 1)
    first = AdmissionRecord("p1", "a1", admitted, admitted + timedelta(days=2), None, "URGENT", "ED", "HOME", "", "", False)
    later = AdmissionRecord("p1", "a2", admitted + timedelta(days=80), admitted + timedelta(days=82), None, "URGENT", "ED", "HOME", "", "", False)
    cohort = CohortIndex({"a1": first}, {"p1": (first, later)}, {}, data_end_at=admitted + timedelta(days=200))
    report = _censoring_report(cohort, (30, 90, 365))
    assert report["30"]["negative"] == 0
    assert report["30"]["censored"] == 1
    assert report["90"]["positive"] == 1
    assert report["365"]["positive"] == 1
    assert report["365"]["censored"] == 0


def test_run_manifest_records_hash_rule_command_seed_and_source_manifest(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    source_manifest = tmp_path / "source_manifest.json"
    source_manifest.write_text('{"manifest_sha256":"abc123"}', encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    args = build_parser().parse_args([
        "mimic-balance", "--source", str(source), "--output", str(output),
        "--source-manifest", str(source_manifest), "--seed", "41",
    ])
    config = MimicSourceConfig(root=source, readmission_days=(30, 90, 365))
    path = _write_run_manifest(output, config=config, args=args)
    manifest = __import__("json").loads(path.read_text(encoding="utf-8"))
    assert manifest["seed"] == 41
    assert manifest["rule_version"] == "mimic_formal_balance_v3"
    assert len(manifest["config_sha256"]) == 64
    assert len(manifest["command_sha256"]) == 64
    assert manifest["source_manifest"]["manifest_sha256"] == "abc123"

def test_secondary_mapping_uses_clinical_boundaries() -> None:
    assert infer_secondary_categories("Depression fracture of skull") == ()
    assert infer_secondary_categories("Malignant hypertension") == ()
    assert infer_secondary_categories("Anxiety disorder") == ("psychiatric",)
    assert infer_secondary_categories("Malignant neoplasm of lung") == ("oncology",)
    assert infer_secondary_categories("Septic shock") == ("infection",)
    assert infer_secondary_categories("Mechanical ventilation dependence") == ("icu",)


def test_binary_outcome_values_are_not_exact_answer_leakage() -> None:
    record = generate_record(
        Candidate(
            "in_hospital_death",
            "respiratory",
            "prognosis_outcome",
            "outcome-admission",
            "outcome-patient",
            {"observation_window_hours": 24, "early_laboratory_results": [{"test": "Creatinine", "value": 3.0}]},
            False,
        ),
        salt="unit-test-secret",
    )
    from jev2llm_benchmark.validation import validate_gold_pair

    assert not any(issue.code == "leakage.exact" for issue in validate_gold_pair(record.item, record.gold))


def test_writer_rejects_leakage_before_items_and_gold(tmp_path: Path) -> None:
    record = generate_record(
        Candidate(
            "acs",
            "cardiovascular",
            "diagnosis",
            "leaky-admission",
            "leaky-patient",
            {
                "observation_window_hours": 24,
                "early_timeline": [{"kind": "chief_complaint", "label": "Acute coronary syndrome"}],
                "chief_complaints": ["Acute coronary syndrome"],
            },
            "acs",
        ),
        salt="unit-test-secret",
        reviewed=True,
        reviewer="unit-test-reviewer",
    )
    stats = _write_records(
        [record],
        item_path=tmp_path / "items.jsonl",
        gold_path=tmp_path / "gold.jsonl",
        provenance_path=tmp_path / "provenance.jsonl",
        rejected_path=tmp_path / "rejected.jsonl",
        admissions_indexed=1,
        coverage=None,
        resume=False,
    )
    assert stats.records_written == 0
    assert stats.records_rejected == 1
    assert stats.rejection_counts["leakage.exact"] >= 1
    assert list(iter_jsonl(tmp_path / "items.jsonl")) == []
    assert list(iter_jsonl(tmp_path / "gold.jsonl")) == []
    rejected = list(iter_jsonl(tmp_path / "rejected.jsonl"))
    assert rejected[0]["codes"] == ["leakage.exact"]
