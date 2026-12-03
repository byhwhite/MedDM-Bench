"""Small in-memory patient/admission indexes built from streamed MIMIC rows."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Mapping

from .icd import DiagnosisLabel


def parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    for parser in (datetime.fromisoformat,):
        try:
            return parser(text)
        except ValueError:
            pass
    return None


def parse_hospital_expire(value: str | None) -> bool | None:
    """Only explicit 0/1 flags certify death status; missing/invalid is unknown."""
    flag = str(value or "").strip()
    return {"0": False, "1": True}.get(flag)


@dataclass(frozen=True, slots=True)
class AdmissionRecord:
    subject_key: str
    admission_key: str
    admitted_at: datetime
    discharged_at: datetime | None
    death_at: datetime | None
    admission_type: str
    admission_location: str
    discharge_location: str
    insurance: str
    race: str
    hospital_expire: bool | None


@dataclass(frozen=True, slots=True)
class CohortIndex:
    admissions: dict[str, AdmissionRecord]
    by_subject: dict[str, tuple[AdmissionRecord, ...]]
    diagnoses: dict[str, tuple[DiagnosisLabel, ...]]
    data_end_at: datetime | None = None

    def admission(self, admission_key: str) -> AdmissionRecord | None:
        return self.admissions.get(admission_key)

    def next_admission(self, admission: AdmissionRecord) -> AdmissionRecord | None:
        visits = self.by_subject.get(admission.subject_key, ())
        # An overlapping transfer/stay is not a post-discharge readmission.
        # Continue searching rather than allowing it to mask a later true one.
        anchor = admission.discharged_at or admission.admitted_at
        for visit in visits:
            if visit.admission_key != admission.admission_key and visit.admitted_at > anchor:
                return visit
        return None

    def has_complete_follow_up(self, admission: AdmissionRecord, *, days: int) -> bool:
        """No negative capture guarantee is derivable from a dataset-wide end date."""
        return False


def build_cohort_index(
    admission_rows: Iterable[Mapping[str, str]],
    diagnoses_by_admission: Mapping[str, Iterable[DiagnosisLabel]] | None = None,
) -> CohortIndex:
    admissions: dict[str, AdmissionRecord] = {}
    by_subject_work: dict[str, list[AdmissionRecord]] = defaultdict(list)
    data_end_at: datetime | None = None
    for row in admission_rows:
        subject = str(row.get("subject_id", "")).strip()
        hadm = str(row.get("hadm_id", "")).strip()
        admitted = parse_datetime(row.get("admittime"))
        if not subject or not hadm or admitted is None:
            continue
        record = AdmissionRecord(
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
        admissions[hadm] = record
        by_subject_work[subject].append(record)
        for observed_at in (record.admitted_at, record.discharged_at, record.death_at):
            if observed_at is not None and (data_end_at is None or observed_at > data_end_at):
                data_end_at = observed_at
    by_subject = {
        subject: tuple(sorted(visits, key=lambda item: item.admitted_at)) for subject, visits in by_subject_work.items()
    }
    diagnoses = {
        hadm: tuple(values) for hadm, values in (diagnoses_by_admission or {}).items() if hadm in admissions
    }
    return CohortIndex(admissions=admissions, by_subject=by_subject, diagnoses=diagnoses, data_end_at=data_end_at)
