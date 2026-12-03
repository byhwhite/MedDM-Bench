"""Offline MIMIC-to-Jev candidate pipeline.

The implementation is intentionally scan-based: it holds only a bounded cohort and
its events in memory, while large fact tables are streamed once and filtered by the
cohort's admission identifiers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from ..io import AppendOnlyJsonlWriter
from ..validation import validate_gold_pair, validate_item
from .balance import CandidateBalance, balance_candidates, select_balanced_admissions
from .candidates import Candidate, generate_candidates
from .cohort import AdmissionRecord, CohortIndex, build_cohort_index, parse_datetime, parse_hospital_expire
from .config import MimicSourceConfig
from .icd import DiagnosisLabel, build_title_index, label_diagnoses
from .streaming import iter_csv_rows, iter_matching_rows
from .templates import GeneratedRecord, generate_record, template_policy_for
from .timeline import TimelineEvent, event_from_row


@dataclass(frozen=True, slots=True)
class BuildStats:
    admissions_indexed: int
    candidates_generated: int
    records_written: int
    records_rejected: int
    rejection_counts: dict[str, int]
    coverage: dict[str, Any] | None = None

    @property
    def records_rejected_privacy(self) -> int:
        return sum(count for code, count in self.rejection_counts.items() if code.startswith("privacy."))


def _rows(config: MimicSourceConfig, table: str, columns: set[str] | None = None) -> Iterator[dict[str, str]]:
    path = config.table_path(table)
    if path is None:
        return iter(())
    return iter_csv_rows(path, columns=columns, limit=config.max_rows_per_table)


def _diagnoses(config: MimicSourceConfig, admission_ids: set[str]) -> dict[str, tuple[DiagnosisLabel, ...]]:
    dictionary_path = config.table_path("d_icd_diagnoses")
    diagnosis_path = config.table_path("diagnoses_icd")
    if dictionary_path is None or diagnosis_path is None:
        return {}
    title_index = build_title_index(
        iter_csv_rows(dictionary_path, columns={"icd_code", "icd_version", "long_title"})
    )
    raw_by_admission: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in iter_matching_rows(
        diagnosis_path,
        key="hadm_id",
        values=admission_ids,
        columns={"hadm_id", "icd_code", "icd_version", "seq_num"},
        limit=config.max_rows_per_table,
    ):
        raw_by_admission[row["hadm_id"]].append(row)
    return {
        hadm: tuple(label_diagnoses(sorted(rows, key=lambda row: int(row.get("seq_num") or 9999)), title_index))
        for hadm, rows in raw_by_admission.items()
    }


def _admission_record(row: Mapping[str, str]) -> AdmissionRecord | None:
    subject = str(row.get("subject_id", "")).strip()
    hadm = str(row.get("hadm_id", "")).strip()
    admitted = parse_datetime(row.get("admittime"))
    if not subject or not hadm or admitted is None:
        return None
    return AdmissionRecord(
        subject_key=subject,
        admission_key=hadm,
        admitted_at=admitted,
        discharged_at=parse_datetime(row.get("dischtime")),
        death_at=parse_datetime(row.get("deathtime")),
        admission_type=str(row.get("admission_type", "")).strip(),
        admission_location=str(row.get("admission_location", "")).strip(),
        discharge_location=str(row.get("discharge_location", "")).strip(),
        insurance=str(row.get("insurance", "")).strip(),
        race=str(row.get("race", "")).strip(),
        hospital_expire=parse_hospital_expire(row.get("hospital_expire_flag")),
    )


def _balanced_cohort(
    config: MimicSourceConfig,
    *,
    per_organ: int,
    per_scenario: int,
    seed: int,
) -> tuple[CohortIndex, dict[str, Any]]:
    """Scan compact admissions/diagnoses first, then retain only a bounded hadm union."""

    admission_path = config.table_path("admissions", required=True)
    dictionary_path = config.table_path("d_icd_diagnoses", required=True)
    diagnosis_path = config.table_path("diagnoses_icd", required=True)
    assert admission_path is not None and dictionary_path is not None and diagnosis_path is not None
    admission_columns = {
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type",
        "admission_location", "discharge_location", "insurance", "race", "hospital_expire_flag",
    }
    admissions: dict[str, AdmissionRecord] = {}
    data_end_at = None
    for row in iter_csv_rows(admission_path, columns=admission_columns):
        record = _admission_record(row)
        if record is not None:
            admissions[record.admission_key] = record
            for observed_at in (record.admitted_at, record.discharged_at, record.death_at):
                if observed_at is not None and (data_end_at is None or observed_at > data_end_at):
                    data_end_at = observed_at
    title_index = build_title_index(
        iter_csv_rows(dictionary_path, columns={"icd_code", "icd_version", "long_title"})
    )
    current_hadm = ""
    current_rows: list[dict[str, str]] = []

    def grouped_diagnoses() -> Iterator[tuple[str, tuple[DiagnosisLabel, ...]]]:
        nonlocal current_hadm, current_rows
        for row in iter_csv_rows(
            diagnosis_path,
            columns={"hadm_id", "icd_code", "icd_version", "seq_num"},
        ):
            hadm = row.get("hadm_id", "")
            if not hadm or hadm not in admissions:
                continue
            if current_hadm and hadm != current_hadm:
                yield current_hadm, tuple(label_diagnoses(current_rows, title_index))
                current_rows = []
            current_hadm = hadm
            current_rows.append(row)
        if current_hadm:
            yield current_hadm, tuple(label_diagnoses(current_rows, title_index))

    selected = select_balanced_admissions(
        admissions,
        grouped_diagnoses(),
        per_organ=per_organ,
        per_scenario=per_scenario,
        seed=seed,
    )
    selected_admissions = {
        hadm: value for hadm, value in admissions.items() if hadm in selected.admission_ids
    }
    selected_subjects = {value.subject_key for value in selected_admissions.values()}
    by_subject_work: dict[str, list[AdmissionRecord]] = defaultdict(list)
    for value in admissions.values():
        if value.subject_key in selected_subjects:
            by_subject_work[value.subject_key].append(value)
    cohort = CohortIndex(
        admissions=selected_admissions,
        by_subject={
            subject: tuple(sorted(values, key=lambda value: value.admitted_at))
            for subject, values in by_subject_work.items()
        },
        diagnoses=_diagnoses(config, set(selected.admission_ids)),
        data_end_at=data_end_at,
    )
    return cohort, selected.report


def build_cohort(config: MimicSourceConfig, *, admission_limit: int | None = None) -> CohortIndex:
    path = config.table_path("admissions", required=True)
    assert path is not None
    limit = admission_limit if admission_limit is not None else config.max_rows_per_table
    admission_rows = list(
        iter_csv_rows(
            path,
            columns={
                "subject_id",
                "hadm_id",
                "admittime",
                "dischtime",
                "deathtime",
                "admission_type",
                "admission_location",
                "discharge_location",
                "insurance",
                "race",
                "hospital_expire_flag",
            },
            limit=limit,
        )
    )
    admission_ids = {row["hadm_id"] for row in admission_rows if row.get("hadm_id")}
    return build_cohort_index(admission_rows, _diagnoses(config, admission_ids))


def _lab_events(config: MimicSourceConfig, admission_ids: set[str]) -> Iterator[tuple[str, TimelineEvent]]:
    fact_path = config.table_path("labevents")
    if fact_path is None:
        return
    labels: dict[str, tuple[str, str]] = {}
    dimension_path = config.table_path("d_labitems")
    if dimension_path is not None:
        for row in iter_csv_rows(dimension_path, columns={"itemid", "label", "fluid"}):
            labels[row["itemid"]] = (row["label"] or "Laboratory test", row["fluid"])
    for row in iter_matching_rows(
        fact_path,
        key="hadm_id",
        values=admission_ids,
        columns={"hadm_id", "itemid", "charttime", "storetime", "valuenum", "value", "valueuom", "flag"},
        limit=config.max_rows_per_table,
    ):
        label, fluid = labels.get(row["itemid"], (f"Laboratory item {row['itemid']}", ""))
        event = event_from_row(
            row,
            kind="laboratory",
            time_fields=("charttime", "storetime"),
            label=f"{label} ({fluid})" if fluid else label,
            value_field="valuenum" if row.get("valuenum") else "value",
            unit_field="valueuom",
        )
        if event is not None:
            yield row["hadm_id"], event


def _medication_events(config: MimicSourceConfig, admission_ids: set[str]) -> Iterator[tuple[str, TimelineEvent]]:
    path = config.table_path("prescriptions")
    if path is None:
        return
    for row in iter_matching_rows(
        path,
        key="hadm_id",
        values=admission_ids,
        columns={"hadm_id", "starttime", "stoptime", "drug", "route", "dose_val_rx", "dose_unit_rx"},
        limit=config.max_rows_per_table,
    ):
        # A prescription becomes observable at starttime. Stoptime is a future
        # medication-state label and must never be used as the early event anchor.
        if not row.get("starttime"):
            continue
        event = event_from_row(
            row,
            kind="medication",
            time_fields=("starttime",),
            label=row["drug"] or "Medication",
            value_field="dose_val_rx",
            unit_field="dose_unit_rx",
            metadata={"route": row.get("route", ""), "phase": "started"},
        )
        if event is not None:
            yield row["hadm_id"], event


def _procedure_events(config: MimicSourceConfig, admission_ids: set[str]) -> Iterator[tuple[str, TimelineEvent]]:
    path = config.table_path("procedures_icd")
    if path is None:
        return
    title_index: dict[tuple[str, str], str] = {}
    dimension = config.table_path("d_icd_procedures")
    if dimension is not None:
        title_index = build_title_index(iter_csv_rows(dimension, columns={"icd_code", "icd_version", "long_title"}))
    for row in iter_matching_rows(
        path,
        key="hadm_id",
        values=admission_ids,
        columns={"hadm_id", "chartdate", "icd_code", "icd_version", "seq_num"},
        limit=config.max_rows_per_table,
    ):
        code_key = (row["icd_code"].replace(".", "").upper(), row["icd_version"])
        event = event_from_row(
            row, kind="procedure", time_fields=("chartdate",),
            label=title_index.get(code_key, "Documented procedure"),
            metadata={"time_precision": "date"},
        )
        if event is not None:
            yield row["hadm_id"], event


def _location_events(config: MimicSourceConfig, admission_ids: set[str]) -> Iterator[tuple[str, TimelineEvent]]:
    for table, time_fields in (("transfers", ("intime", "outtime")), ("icustays", ("intime", "outtime"))):
        path = config.table_path(table)
        if path is None:
            continue
        available_columns = {"hadm_id", *time_fields, "careunit", "eventtype", "first_careunit", "last_careunit"}
        try:
            rows = iter_matching_rows(path, key="hadm_id", values=admission_ids, columns=available_columns, limit=config.max_rows_per_table)
            for row in rows:
                label = row.get("careunit") or row.get("first_careunit") or row.get("last_careunit") or row.get("eventtype") or "Hospital location"
                event = event_from_row(row, kind="transfer", time_fields=time_fields, label=label)
                if event is not None:
                    yield row["hadm_id"], event
        except ValueError:
            # MIMIC versions differ slightly in transfer columns; retry a minimal projection.
            for row in iter_matching_rows(path, key="hadm_id", values=admission_ids, columns={"hadm_id", *time_fields}, limit=config.max_rows_per_table):
                event = event_from_row(row, kind="transfer", time_fields=time_fields, label="ICU" if table == "icustays" else "Hospital transfer")
                if event is not None:
                    yield row["hadm_id"], event


def load_events(config: MimicSourceConfig, admission_ids: set[str]) -> dict[str, tuple[TimelineEvent, ...]]:
    events: dict[str, list[TimelineEvent]] = defaultdict(list)
    for iterator in (_lab_events(config, admission_ids), _medication_events(config, admission_ids), _procedure_events(config, admission_ids), _location_events(config, admission_ids)):
        for hadm, event in iterator:
            events[hadm].append(event)
    return {hadm: tuple(sorted(values, key=lambda event: event.occurred_at)) for hadm, values in events.items()}


def _censoring_report(cohort: CohortIndex, horizons: Iterable[int]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for days in horizons:
        eligible = positive = negative = censored = missing_discharge = 0
        for admission in cohort.admissions.values():
            if admission.discharged_at is None:
                missing_discharge += 1
                continue
            next_visit = cohort.next_admission(admission)
            horizon_end = admission.discharged_at + timedelta(days=days)
            if next_visit is not None and admission.discharged_at < next_visit.admitted_at <= horizon_end:
                eligible += 1
                positive += 1
            else:
                # Dataset-wide last date cannot prove individual non-readmission.
                censored += 1
        report[str(days)] = {
            "horizon_days": days,
            "eligible": eligible,
            "positive": positive,
            "negative": negative,
            "censored": censored,
            "missing_discharge": missing_discharge,
            "censored_shortage": censored,
        }
    return report


def _iter_candidates(config: MimicSourceConfig, cohort: CohortIndex) -> Iterator[Candidate]:
    admission_ids = set(cohort.admissions)
    events = load_events(config, admission_ids)
    for admission in sorted(cohort.admissions.values(), key=lambda value: (value.admitted_at, value.admission_key)):
        yield from generate_candidates(
            cohort,
            admission,
            events.get(admission.admission_key, ()),
            early_hours=config.early_window_hours,
            readmission_days=config.readmission_days,
        )


def _auto_publishable_candidates(candidates: Iterable[Candidate]) -> Iterator[Candidate]:
    """Formal and smoke outputs contain only templates approved for automatic G2 release."""

    for candidate in candidates:
        policy = template_policy_for(candidate.task_type, candidate.scenario)
        if policy.automatic_release:
            yield candidate


def iter_generated_records(
    config: MimicSourceConfig,
    *,
    admission_limit: int | None = None,
    max_candidates: int | None = None,
) -> Iterator[GeneratedRecord]:
    """Development/smoke iterator; ``admission_limit`` intentionally reads the first N."""

    cohort = build_cohort(config, admission_limit=admission_limit)
    emitted = 0
    for candidate in _auto_publishable_candidates(_iter_candidates(config, cohort)):
        yield generate_record(candidate, salt=config.provenance_secret(), source_path="mimic")
        emitted += 1
        if max_candidates is not None and emitted >= max_candidates:
            return


def _rejection_record(record: GeneratedRecord, issues: list[Any]) -> dict[str, Any]:
    return {
        "item_id": record.item.item_id,
        "organ": record.item.organ.value,
        "task_type": record.item.task_type.value,
        "scenarios": [value.value for value in record.item.metadata.scenarios],
        "codes": sorted({issue.code for issue in issues}),
        "issues": [issue.model_dump(mode="json") for issue in issues],
    }


def _write_records(
    records: Iterable[GeneratedRecord],
    *,
    item_path: str | Path,
    gold_path: str | Path,
    provenance_path: str | Path,
    rejected_path: str | Path,
    admissions_indexed: int,
    coverage: dict[str, Any] | None,
    resume: bool,
) -> BuildStats:
    generated = written = rejected = 0
    rejection_counts: Counter[str] = Counter()
    accepted_organs: Counter[str] = Counter()
    accepted_tasks: Counter[str] = Counter()
    accepted_scenarios: Counter[str] = Counter()
    rejected_cells: Counter[str] = Counter()
    with (
        AppendOnlyJsonlWriter(item_path, resume=resume) as item_writer,
        AppendOnlyJsonlWriter(gold_path, resume=resume) as gold_writer,
        AppendOnlyJsonlWriter(provenance_path, resume=resume) as provenance_writer,
        AppendOnlyJsonlWriter(rejected_path, resume=resume) as rejected_writer,
    ):
        for record in records:
            generated += 1
            issues = [*validate_item(record.item), *validate_gold_pair(record.item, record.gold)]
            errors = [issue for issue in issues if issue.severity == "error"]
            if errors:
                rejected += 1
                rejection_counts.update(issue.code for issue in errors)
                rejected_cells[f"{record.item.organ.value}/{record.item.task_type.value}"] += 1
                rejected_writer.append(_rejection_record(record, errors))
                continue
            appended = item_writer.append(record.item)
            gold_writer.append(record.gold)
            provenance_writer.append(record.provenance)
            if appended:
                written += 1
                accepted_organs[record.item.organ.value] += 1
                accepted_tasks[record.item.task_type.value] += 1
                accepted_scenarios.update(value.value for value in record.item.metadata.scenarios)
    if coverage is not None:
        coverage["writer"] = {
            "accepted_distribution": {
                "organ": dict(sorted(accepted_organs.items())),
                "task_type": dict(sorted(accepted_tasks.items())),
                "scenario": dict(sorted(accepted_scenarios.items())),
            },
            "rejected_by_cell": dict(sorted(rejected_cells.items())),
            "rejection_counts": dict(sorted(rejection_counts.items())),
        }
    return BuildStats(
        admissions_indexed=admissions_indexed,
        candidates_generated=generated,
        records_written=written,
        records_rejected=rejected,
        rejection_counts=dict(sorted(rejection_counts.items())),
        coverage=coverage,
    )


def build_to_jsonl(
    config: MimicSourceConfig,
    *,
    item_path: str | Path,
    gold_path: str | Path,
    provenance_path: str | Path,
    rejected_path: str | Path | None = None,
    admission_limit: int | None = None,
    max_candidates: int | None = None,
    resume: bool = True,
) -> BuildStats:
    """Build a smoke/development sample; formal pilots must use ``build_balanced_to_jsonl``."""

    cohort = build_cohort(config, admission_limit=admission_limit)
    records = (
        generate_record(candidate, salt=config.provenance_secret(), source_path="mimic")
        for candidate in _auto_publishable_candidates(_iter_candidates(config, cohort))
    )
    if max_candidates is not None:
        def bounded() -> Iterator[GeneratedRecord]:
            for index, record in enumerate(records):
                if index >= max_candidates:
                    break
                yield record
        selected_records: Iterable[GeneratedRecord] = bounded()
    else:
        selected_records = records
    return _write_records(
        selected_records,
        item_path=item_path,
        gold_path=gold_path,
        provenance_path=provenance_path,
        rejected_path=rejected_path or Path(item_path).with_name("rejected_audit.jsonl.gz"),
        admissions_indexed=len(cohort.admissions),
        coverage={"mode": "smoke_first_n", "admission_limit": admission_limit},
        resume=resume,
    )


def build_balanced_to_jsonl(
    config: MimicSourceConfig,
    *,
    item_path: str | Path,
    gold_path: str | Path,
    provenance_path: str | Path,
    rejected_path: str | Path,
    per_organ: int,
    per_scenario: int,
    per_cell: int,
    seed: int,
    max_per_patient: int = 8,
    max_per_cell_patient: int = 2,
    max_per_admission: int = 4,
    max_same_state_across_tasks: int = 1,
    state_similarity_threshold: float = 0.98,
    resume: bool = True,
) -> BuildStats:
    """Build a formal fixed-seed pilot without selecting the first N admissions."""

    if config.max_rows_per_table is not None:
        raise ValueError("balanced MIMIC builds cannot use max_rows_per_table; it would reintroduce front-of-file bias")
    cohort, cohort_report = _balanced_cohort(
        config,
        per_organ=per_organ,
        per_scenario=per_scenario,
        seed=seed,
    )
    balanced: CandidateBalance = balance_candidates(
        _auto_publishable_candidates(_iter_candidates(config, cohort)),
        per_cell=per_cell,
        seed=seed,
        max_per_patient=max_per_patient,
        max_per_cell_patient=max_per_cell_patient,
        max_per_admission=max_per_admission,
        max_same_state_across_tasks=max_same_state_across_tasks,
        state_similarity_threshold=state_similarity_threshold,
    )
    records = (
        generate_record(candidate, salt=config.provenance_secret(), source_path="mimic")
        for candidate in balanced.candidates
    )
    coverage = {
        "mode": "balanced_reservoir",
        "cohort": cohort_report,
        "censoring": {"readmission": _censoring_report(cohort, config.readmission_days)},
        "candidates": balanced.report,
    }
    return _write_records(
        records,
        item_path=item_path,
        gold_path=gold_path,
        provenance_path=provenance_path,
        rejected_path=rejected_path,
        admissions_indexed=len(cohort.admissions),
        coverage=coverage,
        resume=resume,
    )
