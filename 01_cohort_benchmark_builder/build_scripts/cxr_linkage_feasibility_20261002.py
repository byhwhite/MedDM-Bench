import os
"""Feasibility of a CXR-augmented v3: link MIMIC-CXR studies to MIMIC-IV-ED stays and admissions.

Read-only; aggregates only. Reuses the v3 ED/inpatient pools (same eligibility and outcome rules).
A stay is image-linked when a CXR study (frontal view) was acquired between ED arrival and ED departure.
An admission is image-linked when a frontal CXR was acquired within [-12 h, +24 h] of admission.
Writes reports/CXR_LINKAGE_FEASIBILITY_20261002.json.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from jev2llm_benchmark.mimic import v3

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "public_benchmarks/MIMIC-metadata"
LOCAL_TEST = Path(os.environ.get("MEDDM_CXR_ROOT", "./data/mimic-cxr-jpg"))
NOTE = Path(os.environ.get("MEDDM_NOTE_ROOT", "./data/mimic/mimic-iv-note/2.2/note"))
MB_PER_IMAGE = 570e3 / 377110  # MIMIC-CXR-JPG v2.0.0: ~570 GB for 377,110 JPGs


def studies() -> pd.DataFrame:
    m = pd.read_csv(META / "mimic-cxr-2.0.0-metadata.csv.gz",
                    usecols=["dicom_id", "subject_id", "study_id", "ViewPosition", "StudyDate", "StudyTime"])
    hhmmss = m.StudyTime.astype(float).astype(int).astype(str).str.zfill(6)
    m["study_time"] = pd.to_datetime(m.StudyDate.astype(str) + hhmmss, format="%Y%m%d%H%M%S", errors="coerce")
    frontal = m[m.ViewPosition.isin(["PA", "AP"])]
    # one frontal image per study (prefer PA)
    frontal = frontal.sort_values(["study_id", "ViewPosition"], ascending=[True, False]).drop_duplicates("study_id")
    s = m.groupby("study_id").agg(subject_id=("subject_id", "first"), study_time=("study_time", "first"),
                                  n_images=("dicom_id", "size"))
    s = s.join(frontal.set_index("study_id")[["dicom_id", "ViewPosition"]], how="inner")
    return s.reset_index()


def main() -> None:
    patients = v3.load_patients()
    adm = pd.read_csv(v3.HOSP / "admissions.csv.gz", usecols=[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "admission_location",
        "discharge_location", "hospital_expire_flag"])
    for c in ("admittime", "dischtime", "deathtime"):
        adm[c] = v3._dt(adm[c])
    adm["gender"] = adm.subject_id.map(patients.gender)
    icu = pd.read_csv(v3.ICU / "icustays.csv.gz", usecols=["hadm_id", "intime"])
    icu["intime"] = v3._dt(icu.intime)
    ed = v3.build_ed_pool(patients, adm, icu)
    inp = v3.build_inpatient_pool(patients, adm, icu)
    st = studies()
    chex = pd.read_csv(META / "mimic-cxr-2.0.0-chexpert.csv.gz").set_index("study_id")
    local = {int(p.name[1:]) for p in LOCAL_TEST.glob("p1*/p*/s*")}
    out = {"cxr_studies_with_frontal": int(len(st)), "cxr_subjects": int(st.subject_id.nunique())}

    # ED linkage: first frontal study inside [intime, outtime]
    j = ed[["stay_id", "subject_id", "intime", "outtime"]].merge(st, on="subject_id")
    j = j[(j.study_time >= j.intime) & (j.study_time <= j.outtime)].sort_values("study_time").drop_duplicates("stay_id")
    linked = ed.merge(j[["stay_id", "study_id", "study_time", "ViewPosition"]], on="stay_id")
    linked["minutes_after_arrival"] = (linked.study_time - linked.intime).dt.total_seconds() / 60
    out["ed"] = {
        "eligible_stays": int(len(ed)), "stays_with_in_visit_frontal_cxr": int(len(linked)),
        "share": round(len(linked) / len(ed), 4), "subjects": int(linked.subject_id.nunique()),
        "view": dict(Counter(linked.ViewPosition)),
        "minutes_arrival_to_cxr_median_iqr": [round(float(x), 1) for x in linked.minutes_after_arrival.quantile([.25, .5, .75])],
        "label_counts_among_linked": {
            "acuity": {str(k): int(v) for k, v in linked.acuity.value_counts().sort_index().items()},
            "disposition": {str(k): int(v) for k, v in linked.disposition_cat.value_counts().items()},
            "critical": {str(k): int(v) for k, v in linked.critical.value_counts().items()},
            "return_72h": {str(k): int(v) for k, v in linked.return_72h.value_counts().items()},
            "dx_organ_top": {str(k): int(v) for k, v in linked.dx_organ.replace("", "none").value_counts().head(16).items()},
        },
        "in_local_224px_test_images": int(linked.study_id.isin(local).sum()),
    }
    # CheXpert positives among ED-linked studies (1.0 = positive, -1 = uncertain)
    c = chex.reindex(linked.study_id)
    out["ed"]["chexpert_positive_rate"] = {k: round(float((c[k] == 1).mean()), 4) for k in chex.columns if k != "subject_id"}
    out["ed"]["linked_studies_without_chexpert_row"] = int(c.drop(columns="subject_id").isna().all(axis=1).sum())

    # Inpatient linkage: frontal CXR within [-12 h, +24 h] of admission
    k = inp[["hadm_id", "subject_id", "admittime"]].merge(st, on="subject_id")
    k = k[(k.study_time >= k.admittime - pd.Timedelta(hours=12)) & (k.study_time <= k.admittime + pd.Timedelta(hours=v3.WINDOW_H))]
    k = k.sort_values("study_time").drop_duplicates("hadm_id")
    il = inp.merge(k[["hadm_id", "study_id"]], on="hadm_id")
    out["inpatient"] = {
        "eligible_admissions": int(len(inp)), "admissions_with_early_frontal_cxr": int(len(il)),
        "label_counts_among_linked": {t: {str(a): int(b) for a, b in il[t].value_counts().items()}
                                      for t in ("inp_death", "inp_icu_after_24h", "inp_non_home_discharge", "inp_readmit_30d")},
    }

    # Radiology report availability for linked ED studies: MIMIC-IV-Note chest report within +-2 h of study time
    det = pd.read_csv(NOTE / "radiology_detail.csv.gz", usecols=["note_id", "field_name", "field_value"])
    chest = set(det[(det.field_name == "exam_name") & det.field_value.str.contains("CHEST", na=False)
                    & ~det.field_value.str.contains("CT|MR|US", na=False)].note_id)
    rad = pd.read_csv(NOTE / "radiology.csv.gz", usecols=["note_id", "subject_id", "charttime"])
    rad = rad[rad.note_id.isin(chest)]
    rad["charttime"] = v3._dt(rad.charttime)
    sample = linked.sample(min(5000, len(linked)), random_state=0)[["stay_id", "subject_id", "study_time"]]
    r = sample.merge(rad, on="subject_id")
    r = r[(r.charttime - r.study_time).abs() <= pd.Timedelta(hours=2)]
    out["ed"]["report_match_rate_pm2h_sample5000"] = round(r.stay_id.nunique() / len(sample), 4)

    out["download_estimate"] = {
        "one_frontal_image_per_study": {"n_5000": round(5000 * MB_PER_IMAGE / 1e3, 1),
                                        "all_ed_linked": round(len(linked) * MB_PER_IMAGE / 1e3, 1)},
        "unit": "GB (full-resolution MIMIC-CXR-JPG average)",
    }
    path = ROOT / "reports/CXR_LINKAGE_FEASIBILITY_20261002.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
