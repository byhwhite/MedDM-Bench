from __future__ import annotations

import csv
import gzip
from pathlib import Path

from jev2llm_benchmark.io import iter_jsonl
from jev2llm_benchmark.mimic import MimicSourceConfig, build_to_jsonl


def _write(root: Path, relative: str, rows: list[dict[str, str]]) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_tiny_end_to_end_smoke(tmp_path: Path) -> None:
    source = tmp_path / "mimic"
    _write(source, "hosp/admissions.csv.gz", [{
        "subject_id": "11", "hadm_id": "101", "admittime": "2020-01-01 00:00:00", "dischtime": "2020-01-04 00:00:00",
        "deathtime": "", "admission_type": "URGENT", "admission_location": "EMERGENCY ROOM", "discharge_location": "HOME",
        "insurance": "Other", "race": "OTHER", "hospital_expire_flag": "0",
    }])
    _write(source, "hosp/d_icd_diagnoses.csv.gz", [{"icd_code": "K859", "icd_version": "10", "long_title": "Acute pancreatitis"}])
    _write(source, "hosp/diagnoses_icd.csv.gz", [{"subject_id": "11", "hadm_id": "101", "seq_num": "1", "icd_code": "K859", "icd_version": "10"}])
    _write(source, "hosp/d_labitems.csv.gz", [
        {"itemid": "1", "label": "Lipase", "fluid": "Blood"},
        {"itemid": "2", "label": "Creatinine", "fluid": "Blood"},
    ])
    _write(source, "hosp/labevents.csv.gz", [
        {"subject_id": "11", "hadm_id": "101", "itemid": "1", "charttime": "2020-01-01 02:00:00", "storetime": "", "value": "900", "valuenum": "900", "valueuom": "U/L", "flag": "abnormal"},
        {"subject_id": "11", "hadm_id": "101", "itemid": "2", "charttime": "2020-01-01 03:00:00", "storetime": "", "value": "1.1", "valuenum": "1.1", "valueuom": "mg/dL", "flag": ""},
    ])
    _write(source, "hosp/prescriptions.csv.gz", [{
        "subject_id": "11", "hadm_id": "101", "starttime": "2020-01-01 01:00:00", "stoptime": "2020-01-02 00:00:00",
        "drug": "Lactated Ringers", "route": "IV", "dose_val_rx": "1000", "dose_unit_rx": "mL",
    }])
    output = tmp_path / "out"
    stats = build_to_jsonl(
        MimicSourceConfig(root=source, provenance_salt="smoke-test-secret"),
        item_path=output / "items.jsonl.gz",
        gold_path=output / "gold.jsonl.gz",
        provenance_path=output / "provenance.jsonl.gz",
        admission_limit=1,
        max_candidates=5,
    )
    assert stats.admissions_indexed == 1
    items = list(iter_jsonl(output / "items.jsonl.gz"))
    provenance = list(iter_jsonl(output / "provenance.jsonl.gz"))
    assert items
    assert all("subject_id" not in str(item) and "hadm_id" not in str(item) for item in items)
    assert all(value["source_record_id"].startswith("sha256:") for value in provenance)
