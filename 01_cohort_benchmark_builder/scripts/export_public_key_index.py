#!/usr/bin/env python3
"""Export DUA-compliant Pure MIMIC Primary-Key CSVs from private staging artifacts.

Run this script once in the private staging environment (where ``private.jsonl.gz``
and ``cases_private.jsonl.gz`` reside) to produce:
  - mimic_primary_key_index.csv
  - excluded_pilot_subjects.csv
  - perturbation_donor_map.csv (optional, if --counterfactual-manifest is passed)

Strict DUA guard: only MIMIC primary-key identifiers, task name, primitive, and
patient-grouped 5-fold assignment are written. Clinical text, notes, reports,
and ground-truth outcome labels (y/gold) are never read into output columns.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any


INDEX_COLUMNS = (
    "record_id",
    "task",
    "primitive",
    "subject_id",
    "hadm_id",
    "stay_id",
    "study_id",
    "dicom_id",
    "fold",
)
PILOT_COLUMNS = ("subject_id",)
DONOR_COLUMNS = ("record_id", "task", "donor_e2_dicom_id", "donor_e3_study_id")
FORBIDDEN_FRAGMENTS = ("gold", "label", "answer", "report", "findings", "impression", "state", "text", "chief")


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _iter_jsonl(path: Path):
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _extract_int_id(value: Any, prefix: str | None = None) -> str:
    if value is None or value == "":
        return ""
    text = str(value).strip()
    if prefix and text.startswith(prefix):
        text = text[len(prefix):]
    m = re.search(r"(\d+)", text)
    return m.group(1) if m else ""


def _extract_dicom_id(image_rel: Any) -> str:
    if not image_rel:
        return ""
    return Path(str(image_rel)).stem


def _deterministic_fold(subject_id: str) -> int:
    digest = hashlib.sha256(f"meddm-bench-fold-v1|subject:{subject_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 5


def _assert_dua_safe_columns(columns: tuple[str, ...], allowed: tuple[str, ...]) -> None:
    assert columns == allowed, f"Column mismatch: {columns} != {allowed}"
    for col in columns:
        low = col.lower()
        assert not any(bad in low for bad in FORBIDDEN_FRAGMENTS), f"Forbidden column name: {col}"


def export_indexes(
    *,
    selection_registry: Path,
    private_jsonl: Path,
    cases_private_jsonl: Path,
    excluded_pilot: Path | None,
    fold_map_csv: Path | None,
    counterfactual_manifest: Path | None,
    out_dir: Path,
) -> dict[str, int]:
    _assert_dua_safe_columns(INDEX_COLUMNS, INDEX_COLUMNS)
    _assert_dua_safe_columns(PILOT_COLUMNS, PILOT_COLUMNS)
    _assert_dua_safe_columns(DONOR_COLUMNS, DONOR_COLUMNS)

    registry_raw = json.loads(selection_registry.read_text(encoding="utf-8"))
    if isinstance(registry_raw, dict):
        registry_rows = registry_raw.get("items") or registry_raw.get("records") or list(registry_raw.values())
    else:
        registry_rows = registry_raw
    selected_by_id: dict[str, dict[str, Any]] = {}
    for row in registry_rows:
        iid = str(row.get("item_id") or row.get("record_id") or "")
        if iid:
            selected_by_id[iid] = row
    if not selected_by_id:
        raise ValueError(f"No records loaded from {selection_registry}")

    # Load case_id -> (subject_id, study_id, dicom_id, encounter)
    cases_by_id: dict[str, dict[str, Any]] = {}
    cases_by_study: dict[str, dict[str, Any]] = {}
    for crow in _iter_jsonl(cases_private_jsonl):
        cid = str(crow.get("case_id", ""))
        cases_by_id[cid] = crow
        sid = str(crow.get("study_id", ""))
        if sid:
            cases_by_study[sid] = crow

    # Optional explicit fold map (item_id or subject_id -> fold)
    explicit_folds: dict[str, int] = {}
    if fold_map_csv and fold_map_csv.is_file():
        with fold_map_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = r.get("record_id") or r.get("item_id") or r.get("subject_id")
                if k is not None and r.get("fold") is not None:
                    explicit_folds[str(k)] = int(r["fold"])

    # Read private provenance records for primary keys ONLY
    priv_by_item: dict[str, dict[str, Any]] = {}
    item_to_subject: dict[str, str] = {}
    for prow in _iter_jsonl(private_jsonl):
        iid = str(prow.get("item_id", ""))
        src_cluster = str(prow.get("source_cluster_id", ""))
        subj = _extract_int_id(prow.get("subject_id") or src_cluster, "subject:")
        if iid and subj:
            item_to_subject[iid] = subj
        if iid in selected_by_id:
            priv_by_item[iid] = prow

    # Pilot clusters are excluded from the selection registry, so resolve them
    # through the full assembly items (metadata.cluster_id) sitting next to the
    # private provenance file.
    cluster_to_subject: dict[str, str] = {}
    full_items = private_jsonl.parent / "items.jsonl.gz"
    if full_items.is_file():
        for irow in _iter_jsonl(full_items):
            cid = str(irow.get("metadata", {}).get("cluster_id", ""))
            subj = item_to_subject.get(str(irow.get("item_id", "")), "")
            if cid and subj:
                cluster_to_subject[cid] = subj

    out_dir.mkdir(parents=True, exist_ok=True)
    index_out = out_dir / "mimic_primary_key_index.csv"
    written_rows = 0
    with index_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        for iid, reg in selected_by_id.items():
            prow = priv_by_item.get(iid, {})
            cid = str(reg.get("case_id") or prow.get("case_id") or "")
            crow = cases_by_id.get(cid, {})
            if not crow and prow.get("source_record_id", "").startswith("study:"):
                crow = cases_by_study.get(_extract_int_id(prow["source_record_id"], "study:"), {})

            subject_id = _extract_int_id(crow.get("subject_id") or prow.get("source_cluster_id"), "subject:")
            study_id = _extract_int_id(crow.get("study_id") or prow.get("source_record_id"), "study:")
            encounter = str(crow.get("encounter") or prow.get("encounter") or "")
            hadm_id = _extract_int_id(crow.get("hadm_id") or prow.get("hadm_id") or (encounter if encounter.startswith("hadm_id:") else ""))
            stay_id = _extract_int_id(crow.get("stay_id") or prow.get("stay_id") or (encounter if encounter.startswith("stay_id:") else ""))
            dicom_id = str(crow.get("dicom_id") or _extract_dicom_id(crow.get("image")))

            if not subject_id:
                raise ValueError(f"Missing subject_id for item {iid}")
            fold = explicit_folds.get(iid, explicit_folds.get(subject_id, _deterministic_fold(subject_id)))
            writer.writerow({
                "record_id": iid,
                "task": str(reg.get("task", "")),
                "primitive": str(reg.get("primitive", "")),
                "subject_id": subject_id,
                "hadm_id": hadm_id,
                "stay_id": stay_id,
                "study_id": study_id,
                "dicom_id": dicom_id,
                "fold": fold,
            })
            written_rows += 1

    pilot_written = 0
    if excluded_pilot and excluded_pilot.is_file():
        pilot_raw = json.loads(excluded_pilot.read_text(encoding="utf-8"))
        cids = pilot_raw.get("cluster_ids", []) if isinstance(pilot_raw, dict) else pilot_raw
        pilot_out = out_dir / "excluded_pilot_subjects.csv"
        subjects = sorted({
            _extract_int_id(c if str(c).isdigit() or str(c).startswith("subject:") else cluster_to_subject.get(str(c), ""))
            for c in cids
        } - {""}, key=int)
        with pilot_out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=PILOT_COLUMNS)
            writer.writeheader()
            for s in subjects:
                writer.writerow({"subject_id": s})
                pilot_written += 1

    donor_written = 0
    if counterfactual_manifest and counterfactual_manifest.is_file():
        donor_out = out_dir / "perturbation_donor_map.csv"
        with donor_out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=DONOR_COLUMNS)
            writer.writeheader()
            for row in _iter_jsonl(counterfactual_manifest):
                iid = str(row.get("item_id") or row.get("record_id") or "")
                e2_cid = str(row.get("e2_donor_case_id") or "")
                e3_cid = str(row.get("e3_donor_case_id") or "")
                e2_crow = cases_by_id.get(e2_cid, {})
                e3_crow = cases_by_id.get(e3_cid, {})
                writer.writerow({
                    "record_id": iid,
                    "task": str(row.get("task", "")),
                    "donor_e2_dicom_id": str(row.get("donor_e2_dicom_id") or _extract_dicom_id(e2_crow.get("image"))),
                    "donor_e3_study_id": _extract_int_id(row.get("donor_e3_study_id") or e3_crow.get("study_id")),
                })
                donor_written += 1

    return {"index_rows": written_rows, "pilot_subjects": pilot_written, "donor_rows": donor_written}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export DUA-safe Pure MIMIC Primary-Key CSVs.")
    parser.add_argument("--selection-registry", type=Path, required=True)
    parser.add_argument("--private-jsonl", type=Path, required=True)
    parser.add_argument("--cases-private-jsonl", type=Path, required=True)
    parser.add_argument("--excluded-pilot", type=Path, default=None)
    parser.add_argument("--fold-map-csv", type=Path, default=None)
    parser.add_argument("--counterfactual-manifest", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "indexes")
    args = parser.parse_args()

    stats = export_indexes(
        selection_registry=args.selection_registry,
        private_jsonl=args.private_jsonl,
        cases_private_jsonl=args.cases_private_jsonl,
        excluded_pilot=args.excluded_pilot,
        fold_map_csv=args.fold_map_csv,
        counterfactual_manifest=args.counterfactual_manifest,
        out_dir=args.out_dir,
    )
    print(json.dumps({"status": "ok", "out_dir": str(args.out_dir), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
