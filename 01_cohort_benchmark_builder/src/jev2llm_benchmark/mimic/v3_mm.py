"""MIMIC v3 multimodal track: v3 prognosis questions + CheXpert perception questions on one CXR per case.

A *case* is one encounter (ED stay or hospital admission) paired with its first frontal chest
radiograph (ED: acquired between ED arrival and departure; inpatient: within [-12 h, +24 h] of
admission). Every item is condition-free: its ``state`` is the v3 text state. Input conditions
are applied by the runner (``runs/run_mm_v3.py``) from the case record:

    text          state only
    text_report   state + the matched radiology report (FINDINGS / IMPRESSION only)
    text_image    state + the image (VLMs only)
    reading       state + a structured image reading produced by a VLM (JEV-VLM combination)

Gold is rule-derived exactly as in v3 (prognosis) or taken from the CheXpert labeler
(perception: 1 = positive; 0, or blank with "No Finding" = 1, = negative; -1 and other blanks
excluded). No LLM is involved.

Outputs (``--out``):
    items.jsonl.gz          BenchmarkItem records (public)
    gold.jsonl.gz           GoldRecord records (restricted)
    private.jsonl.gz        PrivateProvenanceRecord records (restricted)
    cases.jsonl.gz          case_id, track, view, report text (restricted MIMIC content, no IDs)
    cases_private.jsonl.gz  case_id -> image relative path, study/encounter locators (restricted)
    assembly_manifest.json

Usage:
    python -m jev2llm_benchmark.mimic.v3_mm --mode smoke --image-root <dir> --out <dir>
    python -m jev2llm_benchmark.mimic.v3_mm --mode full --image-root <dir with files/pXX/...> --out <dir>
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from PIL import Image

from ..privacy import scan_text
from ..schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord
from ..validation import validate_gold_pair, validate_item
from . import v3

ROOT = v3.ROOT
META = Path(os.environ.get("MEDDM_CXR_META", str(v3.MIMIC / "mimic-cxr-jpg/2.0.0")))
NOTE = v3._resolve_subdir(v3.MIMIC, ("mimic-iv-note/2.2/note", "mimic-iv-2.2-note/note", "note"))
SELECTION = Path(os.environ.get("MEDDM_CXR_SELECTION", str(ROOT / "indexes/mimic_primary_key_index.csv")))
KEY_PATH = Path(os.environ.get("MEDDM_HMAC_KEY_PATH", "")) if os.environ.get("MEDDM_HMAC_KEY_PATH") else None
SEED = v3.SEED + 11
REPORT_WINDOW = pd.Timedelta(hours=2)

# task -> (gold column, stratum column used for balanced selection)
PROGNOSIS = {
    "ed_critical": ("critical", "critical"),
    "ed_disposition": ("disposition_cat", "disposition_cat"),
    "ed_acuity": ("acuity", "acuity_cat"),
    "ed_return_72h": ("return_72h", "return_72h"),
    "inp_death": ("inp_death", "inp_death"),
    "inp_icu_after_24h": ("inp_icu_after_24h", "inp_icu_after_24h"),
}
FINDINGS = {  # CheXpert column -> (organ, plain-language statement)
    "Cardiomegaly": ("cardiovascular", "The heart is enlarged (cardiomegaly)."),
    "Edema": ("respiratory", "Pulmonary edema is present."),
    "Pleural Effusion": ("respiratory", "A pleural effusion is present."),
    "Lung Opacity": ("respiratory", "A lung opacity is present."),
    "Atelectasis": ("respiratory", "Atelectasis is present."),
    "Consolidation": ("respiratory", "Consolidation is present."),
    "Pneumothorax": ("respiratory", "A pneumothorax is present."),
    "Support Devices": ("respiratory", "A support device (tube, line, catheter, pacemaker or similar) is present."),
}
ED_SETTING = "Emergency department visit: triage information, plus the first chest radiograph obtained during the visit"
INP_ANCHOR = "Information available up to 24 hours after hospital admission, plus a chest radiograph obtained within that window"


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- CXR linkage
def studies() -> pd.DataFrame:
    """One frontal (PA preferred, else AP) image per MIMIC-CXR study, with acquisition time."""
    m = pd.read_csv(META / "mimic-cxr-2.0.0-metadata.csv.gz",
                    usecols=["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime"])
    hhmmss = m.StudyTime.astype(float).astype(int).astype(str).str.zfill(6)
    m["study_time"] = pd.to_datetime(m.StudyDate.astype(str) + hhmmss, format="%Y%m%d%H%M%S", errors="coerce")
    frontal = m[m.ViewPosition.isin(["PA", "AP"])]
    frontal = frontal.sort_values(["study_id", "ViewPosition"], ascending=[True, False]).drop_duplicates("study_id")
    return frontal[["study_id", "subject_id", "study_time", "dicom_id", "ViewPosition"]].reset_index(drop=True)


def link_ed(ed: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    j = ed[["stay_id", "subject_id", "intime", "outtime"]].merge(st, on="subject_id")
    j = j[(j.study_time >= j.intime) & (j.study_time <= j.outtime)].sort_values("study_time").drop_duplicates("stay_id")
    out = ed.merge(j[["stay_id", "study_id", "dicom_id", "ViewPosition", "study_time"]], on="stay_id")
    out["acuity_cat"] = out.acuity.map({1.0: 1, 2.0: 2, 3.0: 3, 4.0: "4-5", 5.0: "4-5"})
    out["encounter"] = "stay_id:" + out.stay_id.astype("int64").astype(str)
    return out


def link_inpatient(inp: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    k = inp[["hadm_id", "subject_id", "admittime"]].merge(st, on="subject_id")
    k = k[(k.study_time >= k.admittime - pd.Timedelta(hours=12)) & (k.study_time <= k.admittime + pd.Timedelta(hours=v3.WINDOW_H))]
    k = k.sort_values("study_time").drop_duplicates("hadm_id")
    out = inp.merge(k[["hadm_id", "study_id", "dicom_id", "ViewPosition", "study_time"]], on="hadm_id")
    out["encounter"] = "hadm_id:" + out.hadm_id.astype("int64").astype(str)
    return out


def image_relpath(subject_id: int, study_id: int, dicom_id: str) -> str:
    return f"files/p{str(subject_id)[:2]}/p{subject_id}/s{study_id}/{dicom_id}.jpg"


def resolve_image(root: Path, subject_id: int, study_id: int, dicom_id: str, *, any_in_study: bool) -> str | None:
    """Return the image path relative to ``root`` (``files/`` prefix optional), or None."""
    for prefix in ("files/", ""):
        rel = image_relpath(subject_id, study_id, dicom_id).removeprefix("files/")
        if (root / (prefix + rel)).is_file():
            return prefix + rel
        if any_in_study:
            folder = root / (prefix + str(Path(rel).parent))
            if folder.is_dir():
                jpgs = sorted(folder.glob("*.jpg"))
                if jpgs:
                    return str(jpgs[0].relative_to(root))
    return None


def readable(path: Path) -> tuple[bool, tuple[int, int] | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()  # JPEG header verification alone misses truncated pixel data
            return True, image.size
    except Exception:  # unreadable image is a dropped case, recorded in the manifest
        return False, None


# --------------------------------------------------------------------------- reports
_SECTION = re.compile(r"^\s*(FINDINGS|IMPRESSION)\s*:\s*", re.MULTILINE)
_ANY_HEADER = re.compile(r"^\s*[A-Z][A-Z /&]{2,40}:\s*", re.MULTILINE)


def report_sections(text: str) -> str | None:
    """FINDINGS and IMPRESSION only; examination name, indication and comparison are dropped."""
    parts = []
    for match in _SECTION.finditer(text):
        start = match.end()
        nxt = _ANY_HEADER.search(text, start)
        body = " ".join(text[start: nxt.start() if nxt else len(text)].split())
        if body:
            parts.append(f"{match.group(1).title()}: {body}")
    return "\n".join(parts) if parts else None


def redact(text: str) -> tuple[str, int]:
    findings = scan_text(text)
    for finding in sorted(findings, key=lambda f: f.start, reverse=True):
        text = text[: finding.start] + "[redacted]" + text[finding.end:]
    return text, len(findings)


def match_reports(cases: pd.DataFrame) -> tuple[dict[str, str], dict[str, dict]]:
    """Closest chest-radiograph report of the same subject within +-2 h of the study time."""
    detail = pd.read_csv(NOTE / "radiology_detail.csv.gz", usecols=["note_id", "field_name", "field_value"])
    exam = detail[detail.field_name == "exam_name"]
    chest = set(exam[exam.field_value.str.contains("CHEST", na=False)
                     & ~exam.field_value.str.contains(r"\bCT\b|\bMR|\bUS\b|CTA", na=False, regex=True)].note_id)
    subjects = set(cases.subject_id.astype("int64"))
    columns = {"note_id": pa.string(), "subject_id": pa.int64(), "charttime": pa.timestamp("s"), "text": pa.string()}
    reader = pacsv.open_csv(NOTE / "radiology.csv.gz", read_options=pacsv.ReadOptions(block_size=1 << 26),
                            parse_options=pacsv.ParseOptions(newlines_in_values=True),
                            convert_options=pacsv.ConvertOptions(include_columns=list(columns), column_types=columns,
                                                                 timestamp_parsers=["%Y-%m-%d %H:%M:%S"]))
    keyset = pa.array(sorted(subjects), type=pa.int64())
    parts = [batch.filter(pc.is_in(batch["subject_id"], value_set=keyset)) for batch in reader]
    rad = pa.Table.from_batches(parts).to_pandas()
    rad = rad[rad.note_id.isin(chest)]
    j = cases[["case_id", "subject_id", "study_time"]].merge(rad, on="subject_id")
    j["gap"] = (j.charttime - j.study_time).abs()
    j = j[j.gap <= REPORT_WINDOW].sort_values(["gap", "note_id"])
    candidates = j.groupby("case_id").size().to_dict()
    j = j.drop_duplicates("case_id")
    out, matches = {}, {}
    for row in j.itertuples():
        body = report_sections(str(row.text))
        if body:
            out[row.case_id] = body
            matches[row.case_id] = {
                "note_id": row.note_id,
                "charttime": row.charttime.isoformat(),
                "minutes_from_image": round((row.charttime - row.study_time).total_seconds() / 60, 4),
                "candidates_within_2h": int(candidates[row.case_id]),
                "method": "same_subject_nearest_chest_report_within_2h",
            }
    return out, matches


# --------------------------------------------------------------------------- selection
def select_full(edl: pd.DataFrame, inl: pd.DataFrame, index_csv: Path | None = None) -> pd.DataFrame:
    sel_path = index_csv or SELECTION
    sel = pd.read_csv(sel_path)
    rows = []
    # Support both Pure MIMIC Primary-Key Index (hadm_id/stay_id/study_id, no label)
    # and legacy internal selection.csv (encounter/label/study_id).
    if "encounter" in sel.columns and "label" in sel.columns:
        for task, group in sel.groupby("task"):
            pool = edl if task.startswith("ed_") else inl
            indexed = pool.set_index("encounter")
            picked = indexed.loc[group.encounter].reset_index()
            picked["task"] = task
            stratum = picked[PROGNOSIS[task][1]].astype(str).to_numpy()
            assert (stratum == group.label.astype(str).to_numpy()).all(), f"stratum drift in {task}"
            assert (picked.study_id.to_numpy() == group.study_id.to_numpy()).all(), f"study drift in {task}"
            rows.append(picked)
    else:
        prog_sel = sel[sel["task"].isin(PROGNOSIS)].copy()
        for task, group in prog_sel.groupby("task"):
            pool = edl if task.startswith("ed_") else inl
            if task.startswith("ed_") and "stay_id" in group.columns and group["stay_id"].notna().any():
                keys = [f"stay_id:{int(x)}" for x in group["stay_id"].dropna()]
                indexed = pool.set_index("encounter")
                picked = indexed.loc[keys].reset_index()
            elif "hadm_id" in group.columns and group["hadm_id"].notna().any():
                keys = [f"hadm_id:{int(x)}" for x in group["hadm_id"].dropna()]
                indexed = pool.set_index("encounter")
                picked = indexed.loc[keys].reset_index()
            else:
                picked = pool[pool["study_id"].isin(group["study_id"].astype("int64"))].copy()
            picked["task"] = task
            rows.append(picked)
    return pd.concat(rows, ignore_index=True)


def select_smoke(edl: pd.DataFrame, inl: pd.DataFrame, local_studies: set[int]) -> pd.DataFrame:
    """Every task label available on the locally present (224 px) studies; for plumbing only."""
    rows = []
    for task, (gold_col, _) in PROGNOSIS.items():
        pool = edl if task.startswith("ed_") else inl
        sub = pool[pool.study_id.isin(local_studies) & pool[gold_col].notna()].copy()
        sub["task"] = task
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    return out.drop_duplicates(["task", "encounter"])


def sampling_cells(selected: pd.DataFrame, edl: pd.DataFrame, inl: pd.DataFrame) -> dict:
    """IPW weight per (task, stratum, organ) = image-linked cohort count / selected count."""
    cells = {}
    for task, group in selected.groupby("task"):
        pool = edl if task.startswith("ed_") else inl
        col = PROGNOSIS[task][1]
        pool = pool[pool[PROGNOSIS[task][0]].notna()]
        counts = pool.groupby([pool[col].astype(str), "organ"]).size()
        chosen = group.groupby([group[col].astype(str), "organ"]).size()
        for (stratum, organ), n in chosen.items():
            cells[(task, stratum, organ)] = {"pool": int(counts.get((stratum, organ), 0)), "selected": int(n)}
    return cells


def perception_labels(chex: pd.DataFrame, study_ids) -> pd.DataFrame:
    c = chex.reindex(list(study_ids))
    labels = pd.DataFrame(index=c.index)
    no_finding = c["No Finding"] == 1
    for finding in FINDINGS:
        lab = pd.Series(pd.NA, index=c.index, dtype="object")
        lab[c[finding] == 1] = True
        lab[(c[finding] == 0) | (c[finding].isna() & no_finding)] = False
        labels[finding] = lab
    return labels


# --------------------------------------------------------------------------- rendering
def perception_item(case: dict, finding: str, label: bool, keyer, weight: dict) -> tuple:
    organ, statement = FINDINGS[finding]
    item_id = "v3mm-" + keyer(f"item|perception|{finding}|{case['case_id']}")[:26]
    provenance = "v3mmprov-" + keyer(f"prov|perception|{finding}|{case['case_id']}")[:38]
    item = {"item_id": item_id, "primitive": "noul", "organ": organ, "task_type": "investigation_interpretation",
            "question": "Does the chest radiograph obtained in this encounter show the following finding?",
            "state": case["state"],
            "criteria": {"kind": "noul", "instructions": "Judge one radiographic finding on the chest radiograph of this encounter.",
                         "condition": statement, "yes_means": "The finding is present on the radiograph.",
                         "no_means": "The finding is absent on the radiograph."},
            "metadata": {"source_family": "mimic", "difficulty": "medium", "gold_grade": "G2", "provenance_ref": provenance,
                         "cluster_id": case["cluster_id"], "generation_method": v3.GENERATION_METHOD, "reviewed": False,
                         "quality_score": 0.8, "tags": ["v3mm", "family:perception", f"task:cxr_{finding.lower().replace(' ', '_')}",
                                                         f"case:{case['case_id']}", f"track:{case['track']}"]}}
    rule_output = {"task": f"cxr_{finding.lower().replace(' ', '_')}", "label": label, "family": "perception",
                   "case_id": case["case_id"], "chexpert_column": finding, "sampling": weight}
    gold = {"item_id": item_id, "answer": {"kind": "noul", "probability": 1.0 if label else 0.0, "label": label},
            "grade": "G2", "policy_id": "v3mm.cxr.chexpert_finding", "rule_id": "mimic_cxr.chexpert.finding",
            "rule_version": v3.RULE_VERSION, "rule_output": rule_output}
    private = {"provenance_ref": provenance, "item_id": item_id, "source_family": "mimic",
               "source_record_id": f"study:{case['study_id']}", "source_cluster_id": f"subject:{case['subject_id']}",
               "locator": {"subject_id": case["subject_id"], "study_id": case["study_id"]},
               "content_sha256": hashlib.sha256(json.dumps(case["state"], sort_keys=True).encode()).hexdigest(),
               "policy_id": gold["policy_id"], "rule_id": gold["rule_id"], "rule_version": v3.RULE_VERSION,
               "observation_window": {"anchor": "chest_radiograph"}, "rule_output": rule_output}
    return (BenchmarkItem.model_validate(item), GoldRecord.model_validate(gold),
            PrivateProvenanceRecord.model_validate(private))


def prognosis_item(row, keyer, organ_rng) -> tuple:
    item, gold, private = v3.render(row, lambda text: keyer("mm|" + text), organ_rng, 0)
    record = item.model_dump(mode="json")
    state = record["state"]
    if row.task.startswith("ed_"):
        state["setting"] = ED_SETTING
        record["criteria"]["instructions"] = record["criteria"]["instructions"].replace(
            "using only the triage information", "using only the supplied information")
    else:
        state["time_anchor"] = INP_ANCHOR
    record["item_id"] = record["item_id"].replace("v3-", "v3mm-", 1)
    record["metadata"]["tags"] = ["v3mm", "family:prognosis", f"task:{row.task}", f"case:{row.case_id}",
                                  "track:" + ("ed" if row.task.startswith("ed_") else "inpatient")]
    g = gold.model_dump(mode="json")
    g["item_id"] = record["item_id"]
    g["rule_output"].update(family="prognosis", case_id=row.case_id, stratum=str(row.stratum))
    p = private.model_dump(mode="json")
    p["item_id"] = record["item_id"]
    p["rule_output"] = g["rule_output"]
    p["content_sha256"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return (BenchmarkItem.model_validate(record), GoldRecord.model_validate(g), PrivateProvenanceRecord.model_validate(p))


# --------------------------------------------------------------------------- main
def _write_gz(path: Path, lines) -> str:
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for line in lines:
            stream.write(line + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--perception-per-label", type=int, default=150)
    parser.add_argument("--index-csv", type=Path, default=None,
                        help="Optional mimic_primary_key_index.csv to align exactly to the 10,021 formal keys")
    parser.add_argument("--exclude-subjects-csv", type=Path, default=None,
                        help="Optional excluded_pilot_subjects.csv containing pilot subject_id exclusions")
    parser.add_argument("--hmac-key-file", type=Path, default=KEY_PATH,
                        help="Optional local HMAC key file; if omitted, uses deterministic public SHA-256 IDs")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    key = args.hmac_key_file.read_bytes() if (args.hmac_key_file and args.hmac_key_file.is_file()) else None

    def keyer(text: str) -> str:
        if key is not None:
            digest = hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
        else:
            digest = hashlib.sha256(f"meddm-bench-v1|{text}".encode()).hexdigest()
        return digest.translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))

    excluded_subjects: set[int] = set()
    if args.exclude_subjects_csv and args.exclude_subjects_csv.is_file():
        ex_df = pd.read_csv(args.exclude_subjects_csv)
        excluded_subjects = set(int(x) for x in ex_df["subject_id"].dropna())
        _log(f"Loaded {len(excluded_subjects)} excluded pilot subject_ids from {args.exclude_subjects_csv}")

    stats: dict = {"mode": args.mode, "image_root": str(args.image_root.resolve())}
    patients = v3.load_patients()
    if excluded_subjects:
        patients = patients[~patients.index.isin(excluded_subjects)]
    adm = pd.read_csv(v3.HOSP / "admissions.csv.gz", usecols=[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "admission_location",
        "discharge_location", "hospital_expire_flag"])
    for col in ("admittime", "dischtime", "deathtime"):
        adm[col] = v3._dt(adm[col])
    adm["gender"] = adm.subject_id.map(patients.gender)
    icu = pd.read_csv(v3.ICU / "icustays.csv.gz", usecols=["hadm_id", "intime"])
    icu["intime"] = v3._dt(icu.intime)
    ed = v3.build_ed_pool(patients, adm, icu)
    inp = v3.build_inpatient_pool(patients, adm, icu)
    st = studies()
    edl, inl = link_ed(ed, st), link_inpatient(inp, st)
    stats["linked_cohort"] = {"ed_stays": int(len(edl)), "admissions": int(len(inl))}

    if args.mode == "full":
        selected = select_full(edl, inl, index_csv=args.index_csv)
    else:
        local = {int(p.name[1:]) for p in args.image_root.glob("p1*/p*/s*")}
        selected = select_smoke(edl, inl, local)
    stats["selected_rows_before_checks"] = int(len(selected))
    # A post-image outcome question cannot include an ICU event/death already
    # recorded at or before acquisition. Keep original frozen selection on disk.
    first_icu = icu.groupby("hadm_id").intime.min()
    death_at = selected.hadm_id.map(adm.set_index("hadm_id").deathtime)
    icu_at = selected.hadm_id.map(first_icu)
    already_critical = (selected.task == "ed_critical") & (
        (death_at.notna() & (death_at <= selected.study_time))
        | (icu_at.notna() & (icu_at <= selected.study_time)))
    stats["dropped_ed_critical_outcome_before_image"] = int(already_critical.sum())
    selected = selected[~already_critical].copy()

    # Inpatient: v3 state features and v3 exclusions (>=5 panel labs; ICU task premise vs transfers).
    inp_rows = selected[~selected.task.str.startswith("ed_")]
    cache_dir = Path(os.environ.get("MEDDM_CACHE_DIR", str(out / "cache")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    feats = v3.inpatient_features(inp_rows.drop_duplicates("hadm_id"), cache_dir).set_index("hadm_id")
    n_labs = feats.labs.apply(lambda v: len(v) if isinstance(v, list) else 0)
    for col in ("labs", "meds", "care_unit_24h"):
        selected[col] = selected.hadm_id.map(feats[col])
    is_inp = ~selected.task.str.startswith("ed_")
    few_labs = is_inp & selected.hadm_id.map(n_labs).fillna(0).lt(5)
    icu_24 = (selected.task == "inp_icu_after_24h") & selected.care_unit_24h.fillna("").str.contains(r"Intensive Care|\bICU\b", regex=True)
    stats["dropped_inpatient_lt5_labs"] = int(few_labs.sum())
    stats["dropped_icu_task_icu_at_24h"] = int(icu_24.sum())
    selected = selected[~few_labs & ~icu_24].copy()

    # Images: resolve and verify each distinct study once.
    image_of, size_of, missing, unreadable = {}, {}, 0, 0
    for subject, study, dicom in selected[["subject_id", "study_id", "dicom_id"]].drop_duplicates("study_id").itertuples(index=False):
        rel = resolve_image(args.image_root, int(subject), int(study), dicom, any_in_study=args.mode == "smoke")
        if rel is None:
            missing += 1
            continue
        ok, size = readable(args.image_root / rel)
        if not ok:
            unreadable += 1
            continue
        image_of[int(study)], size_of[int(study)] = rel, size
    stats["images"] = {"distinct_studies": int(selected.study_id.nunique()), "missing": missing, "unreadable": unreadable,
                       "sizes": dict(Counter(f"{w}x{h}" for w, h in size_of.values()).most_common(5))}
    if args.mode == "full" and missing:
        raise RuntimeError(f"Formal build requires all selected paths: missing={missing}")
    if args.mode == "full" and unreadable > max(1, int(selected.study_id.nunique() * .01)):
        raise RuntimeError(f"More than 1% of selected images are unreadable: {unreadable}")
    selected = selected[selected.study_id.isin(image_of)].copy()

    # Cases.
    selected["case_id"] = ["cxr-" + keyer(f"case|{e}|{s}")[:24] for e, s in zip(selected.encounter, selected.study_id)]
    selected["stratum"] = [r[PROGNOSIS[t][1]] for t, (_, r) in zip(selected.task, selected.iterrows())]
    selected["label"] = [r[PROGNOSIS[t][0]] for t, (_, r) in zip(selected.task, selected.iterrows())]
    selected["label"] = [int(v) if t == "ed_acuity" else v for t, v in zip(selected.task, selected.label)]
    cells = sampling_cells(selected, edl, inl)
    selected["sampling"] = [{"cell": [t, str(s), o], **cells[(t, str(s), o)],
                             "weight": round(cells[(t, str(s), o)]["pool"] / cells[(t, str(s), o)]["selected"], 4)}
                            for t, s, o in zip(selected.task, selected.stratum, selected.organ)]
    inp_sel = selected[~selected.task.str.startswith("ed_")]
    ed_pres = v3.ed_presentation(inp_sel, ed)
    selected["inp_state"] = [v3.inpatient_state(r, ed_pres) if not r.task.startswith("ed_") else None
                             for r in selected.itertuples()]
    selected = selected.iloc[np.random.default_rng(SEED).permutation(len(selected))].reset_index(drop=True)

    _log("matching radiology reports ...")
    case_frame = selected.drop_duplicates("case_id")[["case_id", "subject_id", "study_time"]]
    reports, report_matches = match_reports(case_frame)
    redactions = 0
    for case_id in list(reports):
        reports[case_id], n = redact(reports[case_id])
        redactions += n
    stats["reports"] = {"cases": int(len(case_frame)), "matched": len(reports), "redacted_spans": redactions}

    organ_rng = np.random.default_rng(SEED + 1)
    items, golds, privates, rejected = [], [], [], Counter()
    case_state: dict[str, dict] = {}

    def accept(item, gold, private, tag):
        issues = [i for i in (*validate_item(item), *validate_gold_pair(item, gold)) if i.severity == "error"]
        if issues:
            rejected.update(f"{tag}:{i.code}:{'.'.join(map(str, i.loc))}" for i in issues)
            return False
        items.append(item); golds.append(gold); privates.append(private)
        return True

    for row in selected.itertuples():
        item, gold, private = prognosis_item(row, keyer, organ_rng)
        if accept(item, gold, private, row.task):
            base = {k: v for k, v in item.state.items() if k not in ("ed_disposition", "hospital_course")}
            case_state.setdefault(row.case_id, {
                "case_id": row.case_id, "state": base, "track": "ed" if row.task.startswith("ed_") else "inpatient",
                "study_id": int(row.study_id), "subject_id": int(row.subject_id), "encounter": row.encounter,
                "view": row.ViewPosition, "cluster_id": item.metadata.cluster_id})

    # Perception: per finding, balanced positives/negatives over cases, at most 3 questions per case.
    chex = pd.read_csv(META / "mimic-cxr-2.0.0-chexpert.csv.gz").set_index("study_id")
    case_list = list(case_state.values())
    labels = perception_labels(chex, [c["study_id"] for c in case_list])
    labels.index = [c["case_id"] for c in case_list]
    cohort_studies = pd.concat([edl.study_id, inl.study_id]).drop_duplicates()
    cohort_labels = perception_labels(chex, cohort_studies)
    rng = np.random.default_rng(SEED + 2)
    uses: Counter = Counter()
    perception_counts = {}
    by_id = {c["case_id"]: c for c in case_list}
    by_enc_study = {(str(c["encounter"]), int(c["study_id"])): c["case_id"] for c in case_list}
    by_study = {int(c["study_id"]): c["case_id"] for c in case_list}
    cxr_index_keys: dict[str, list[tuple[str, int]]] = {}
    if args.index_csv and args.index_csv.is_file():
        idx_df = pd.read_csv(args.index_csv)
        cxr_df = idx_df[idx_df["task"].astype(str).str.startswith("cxr_")]
        for task_name, grp in cxr_df.groupby("task"):
            keys_list: list[tuple[str, int]] = []
            for row in grp.itertuples(index=False):
                if pd.isna(row.study_id):
                    continue
                hadm_val = getattr(row, "hadm_id", None)
                stay_val = getattr(row, "stay_id", None)
                if pd.notna(hadm_val) and str(hadm_val).strip():
                    enc = f"hadm_id:{int(hadm_val)}"
                elif pd.notna(stay_val) and str(stay_val).strip():
                    enc = f"stay_id:{int(stay_val)}"
                else:
                    enc = ""
                keys_list.append((enc, int(row.study_id)))
            cxr_index_keys[str(task_name)] = keys_list

    for finding in sorted(FINDINGS, key=lambda f: int((labels[f] == True).sum())):  # rarest first  # noqa: E712
        task_key = f"cxr_{finding.lower().replace(' ', '_')}"
        if task_key in cxr_index_keys:
            got = {"True": 0, "False": 0}
            for enc, sid in cxr_index_keys[task_key]:
                cid = by_enc_study.get((enc, sid)) if enc else None
                if cid is None:
                    cid = by_study.get(sid)
                if cid is None:
                    continue
                val = labels.loc[cid, finding]
                if pd.isna(val):
                    continue
                bval = bool(val)
                weight = {"cell": [finding, str(bval)], "pool": int((cohort_labels[finding] == bval).sum()),
                          "selected": len(cxr_index_keys[task_key])}
                weight["weight"] = round(weight["pool"] / max(1, weight["selected"]), 4)
                weight["interpretation"] = "poststratification_only_not_exact_inclusion_probability"
                if accept(*perception_item(by_id[cid], finding, bval, keyer, weight), task_key):
                    uses[cid] += 1
                    got[str(bval)] += 1
            perception_counts[finding] = got
            continue
        got, avail = {}, {}
        for value in (True, False):
            pool = [cid for cid in labels.index[(labels[finding] == value).to_numpy()] if uses[cid] < 3]
            avail[value] = [pool[i] for i in rng.permutation(len(pool))]
        k = min(args.perception_per_label, len(avail[True]), len(avail[False]))  # label-balanced per finding
        for value in (True, False):
            chosen = avail[value][:k]
            weight = {"cell": [finding, str(value)], "pool": int((cohort_labels[finding] == value).sum()), "selected": len(chosen)}
            weight["weight"] = round(weight["pool"] / max(1, len(chosen)), 4)
            weight["interpretation"] = "poststratification_only_not_exact_inclusion_probability"
            n = 0
            for cid in chosen:
                if accept(*perception_item(by_id[cid], finding, value, keyer, weight), f"cxr_{finding}"):
                    uses[cid] += 1
                    n += 1
            got[str(value)] = n
        perception_counts[finding] = got
    stats["perception"] = perception_counts

    # Write.
    hashes = {name: _write_gz(out / f"{name}.jsonl.gz", (r.model_dump_json() for r in recs))
              for name, recs in (("items", items), ("gold", golds), ("private", privates))}
    case_lines = [json.dumps({"case_id": c["case_id"], "track": c["track"], "view": c["view"],
                              "report": reports.get(c["case_id"])}, ensure_ascii=False) for c in case_list]
    hashes["cases"] = _write_gz(out / "cases.jsonl.gz", case_lines)
    hashes["cases_private"] = _write_gz(out / "cases_private.jsonl.gz", (json.dumps({
        "case_id": c["case_id"], "image": image_of[c["study_id"]], "image_size": list(size_of[c["study_id"]]),
        "study_id": c["study_id"], "subject_id": c["subject_id"], "encounter": c["encounter"],
        "report_match": report_matches.get(c["case_id"])}) for c in case_list))
    for name in ("gold", "private", "cases", "cases_private"):
        os.chmod(out / f"{name}.jsonl.gz", 0o600)
    tasks = Counter(g.rule_output["task"] for g in golds)
    sel_used = args.index_csv or SELECTION
    input_files = [p for p in (sel_used, META / "mimic-cxr-2.0.0-metadata.csv.gz", META / "mimic-cxr-2.0.0-chexpert.csv.gz")
                   if p is not None and p.is_file()]
    manifest = {"version": "v3-mm", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED,
                "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "dependency_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (Path(v3.__file__), ROOT / "src/jev2llm_benchmark/validation.py")},
                "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files},
                "files_sha256": hashes, "total_items": len(items), "cases": len(case_list),
                "cases_with_report": sum(c["case_id"] in reports for c in case_list),
                "by_task": dict(sorted(tasks.items())), "rejected_by_validation": dict(rejected), "stats": stats,
                "conditions": ["text", "text_report", "text_image", "reading"],
                "release_policy": "restricted (PhysioNet credentialed); not for public redistribution"}
    (out / "assembly_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n")
    _log(json.dumps({k: manifest[k] for k in ("total_items", "cases", "cases_with_report", "by_task", "rejected_by_validation")}, default=str))


if __name__ == "__main__":
    main()
