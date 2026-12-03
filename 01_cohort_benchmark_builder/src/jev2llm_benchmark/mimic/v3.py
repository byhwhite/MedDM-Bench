"""MIMIC v3 benchmark: ED triage/disposition track and inpatient early-prognosis track.

Gold comes only from structured MIMIC-IV / MIMIC-IV-ED fields by fixed rules (no LLM).
Every task is sampled label-balanced, with organ systems water-filled inside each label.
Each private record carries the pool/selected counts of its (task, label, organ) cell so
natural-prevalence metrics can be recovered by inverse-probability weighting.

Usage: python -m jev2llm_benchmark.mimic.v3 --out staging/v3-mimic-20261002
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import os
import secrets
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from ..schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord
from ..validation import validate_gold_pair, validate_item
from .icd import infer_scenarios, infer_secondary_categories

def _resolve_subdir(base: Path, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        cand = base / rel
        if cand.exists():
            return cand
    return base / candidates[0]


MIMIC = Path(os.environ.get("MEDDM_MIMIC_ROOT", "./data/mimic"))
ED = _resolve_subdir(MIMIC, ("mimic-iv-ed/2.2/ed", "mimic-iv-2.2-ed/ed", "ed"))
HOSP = _resolve_subdir(MIMIC, ("mimic-iv/3.1/hosp", "hosp"))
ICU = _resolve_subdir(MIMIC, ("mimic-iv/3.1/icu", "icu"))
ROOT = Path(__file__).resolve().parents[3]
SEED = 20261002
GENERATION_METHOD = "mimic_v3_rules"
RULE_VERSION = "mimic-gold-policy-5.0.0"
WINDOW_H = 24

ORGAN_LABELS = {
    "cardiovascular": "Cardiovascular", "respiratory": "Respiratory", "gastrointestinal": "Gastrointestinal",
    "hepatobiliary": "Hepatobiliary", "pancreatic": "Pancreatic", "renal": "Renal", "urinary": "Urinary",
    "reproductive_obstetric": "Reproductive and obstetric", "neurologic": "Neurologic",
    "endocrine_metabolic": "Endocrine and metabolic", "hematologic": "Hematologic",
    "immune_rheumatologic": "Immune and rheumatologic", "musculoskeletal": "Musculoskeletal",
    "dermatologic": "Dermatologic", "ophthalmic": "Ophthalmic", "otolaryngologic_oral": "Otolaryngologic and oral",
}

# Task targets: {label: count}. Inpatient 1,600 (16%), ED 8,400; total 10,000.
TARGETS = {
    "inp_death": {True: 200, False: 200},
    "inp_icu_after_24h": {True: 200, False: 200},
    "inp_non_home_discharge": {True: 200, False: 200},
    "inp_readmit_30d": {True: 200, False: 200},
    "ed_acuity": {1: 400, 2: 400, 3: 400, 4: 400, 5: 400},
    "ed_disposition": {"home": 500, "admitted": 500, "transferred": 500, "left": 500},
    "ed_critical": {True: 800, False: 800},
    "ed_return_72h": {True: 700, False: 700},
    "ed_dx_organ": {"all": 1400},
}

LAB_PANEL = [
    "Sodium", "Potassium", "Chloride", "Bicarbonate", "Anion Gap", "Urea Nitrogen", "Creatinine", "Glucose",
    "Calcium, Total", "Magnesium", "Albumin", "Bilirubin, Total", "Alanine Aminotransferase (ALT)",
    "Asparate Aminotransferase (AST)", "Lipase", "Lactate", "Troponin T", "NTproBNP", "pH", "pCO2",
    "Hemoglobin", "White Blood Cells", "Platelet Count", "INR(PT)",
]

ADMISSION_TYPES = {
    "EW EMER.": "emergency (via emergency department)", "DIRECT EMER.": "emergency (direct admission)",
    "URGENT": "urgent", "ELECTIVE": "elective", "SURGICAL SAME DAY ADMISSION": "elective surgical same-day admission",
    "EU OBSERVATION": "observation (emergency unit)", "OBSERVATION ADMIT": "observation",
    "DIRECT OBSERVATION": "observation (direct)", "AMBULATORY OBSERVATION": "observation (ambulatory)",
}
HOME = {"HOME", "HOME HEALTH CARE"}


# --------------------------------------------------------------------------- ICD -> organ
def _icd10_organ(code: str, loose: bool) -> str:
    c = code.upper().replace(".", "")
    if len(c) < 3 or not c[1:3].isdigit():
        return ""
    letter, n = c[0], int(c[1:3])
    if letter == "I":
        return "neurologic" if 60 <= n <= 69 else "cardiovascular"
    if letter == "J":
        return "otolaryngologic_oral" if n <= 6 or 30 <= n <= 39 else "respiratory"
    if letter == "K":
        if n <= 14:
            return "otolaryngologic_oral"
        if 70 <= n <= 77 or 80 <= n <= 83:
            return "hepatobiliary"
        if 85 <= n <= 86:
            return "pancreatic"
        return "gastrointestinal" if n <= 95 else ""
    if letter == "N":
        if n <= 19 or 25 <= n <= 29:
            return "renal"
        if 20 <= n <= 23 or 30 <= n <= 39:
            return "urinary"
        return "reproductive_obstetric" if 40 <= n <= 98 else ""
    if letter == "O":
        return "reproductive_obstetric"
    if letter == "E":
        return "endocrine_metabolic" if n <= 89 else ""
    if letter == "D":
        return "hematologic" if 50 <= n <= 77 else "immune_rheumatologic" if 80 <= n <= 89 else ""
    if letter == "G":
        return "neurologic"
    if letter == "H":
        return "ophthalmic" if n <= 59 else "otolaryngologic_oral"
    if letter == "L":
        return "dermatologic"
    if letter == "M":
        return "immune_rheumatologic" if 5 <= n <= 14 or 30 <= n <= 36 else "musculoskeletal"
    if letter == "S":
        if n == 6:
            return "neurologic"
        return "musculoskeletal" if c[2] in "23" else ""
    if not loose:
        return ""
    if letter == "F":
        return "neurologic"
    if letter == "R":
        if n <= 3 or n in (7, 55):
            return "cardiovascular"
        if 4 <= n <= 6 or n == 9:
            return "respiratory"
        if 10 <= n <= 19:
            return "gastrointestinal"
        if 20 <= n <= 23:
            return "dermatologic"
        if 25 <= n <= 29 or 40 <= n <= 49 or n in (51, 56):
            return "neurologic"
        if 30 <= n <= 39:
            return "urinary"
    return ""


def _icd9_organ(code: str, loose: bool) -> str:
    c = code.upper().replace(".", "")
    if len(c) < 3 or not c[:3].isdigit():
        return ""
    n = int(c[:3])
    if 390 <= n <= 459:
        return "neurologic" if 430 <= n <= 438 else "cardiovascular"
    if 460 <= n <= 519:
        return "otolaryngologic_oral" if n <= 465 or 470 <= n <= 478 else "respiratory"
    if 520 <= n <= 529:
        return "otolaryngologic_oral"
    if 530 <= n <= 579:
        return "hepatobiliary" if 570 <= n <= 576 else "pancreatic" if n == 577 else "gastrointestinal"
    if 580 <= n <= 590:
        return "renal"
    if 591 <= n <= 599:
        return "urinary"
    if 600 <= n <= 679:
        return "reproductive_obstetric"
    if 240 <= n <= 279:
        return "immune_rheumatologic" if n == 279 else "endocrine_metabolic"
    if 280 <= n <= 289:
        return "hematologic"
    if 320 <= n <= 359:
        return "neurologic"
    if 360 <= n <= 379:
        return "ophthalmic"
    if 380 <= n <= 389:
        return "otolaryngologic_oral"
    if 680 <= n <= 709:
        return "dermatologic"
    if 710 <= n <= 739:
        return "immune_rheumatologic" if n in (710, 714) else "musculoskeletal"
    if 800 <= n <= 848:
        return "musculoskeletal"
    if 850 <= n <= 854:
        return "neurologic"
    if not loose:
        return ""
    if 290 <= n <= 319 or n in (780, 781, 784):
        if c.startswith("7802"):
            return "cardiovascular"
        return "neurologic"
    if n == 785 or c.startswith("7865"):
        return "cardiovascular"
    if n == 786:
        return "respiratory"
    if n in (787, 789):
        return "gastrointestinal"
    if n == 788:
        return "urinary"
    if n == 782:
        return "dermatologic"
    return ""


def icd_organ(code: str, version, *, loose: bool = False) -> str:
    code = str(code or "")
    return _icd10_organ(code, loose) if str(version) == "10" else _icd9_organ(code, loose)


def is_psychiatric(code: str, version) -> bool:
    code = str(code or "").upper()
    if str(version) == "10":
        return code.startswith("F")
    return code[:3].isdigit() and 290 <= int(code[:3]) <= 319


# --------------------------------------------------------------------------- loading helpers
def _dt(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", errors="coerce")


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_patients() -> pd.DataFrame:
    p = pd.read_csv(HOSP / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age", "anchor_year", "dod"])
    p["dod"] = pd.to_datetime(p["dod"], errors="coerce")
    return p.set_index("subject_id")


def _age(frame: pd.DataFrame, when: str, patients: pd.DataFrame) -> pd.Series:
    anchor = patients.reindex(frame["subject_id"])
    return pd.Series(anchor["anchor_age"].to_numpy() + (frame[when].dt.year.to_numpy() - anchor["anchor_year"].to_numpy()),
                     index=frame.index)


def _organ_by_group(dx: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per encounter: strict organ of primary dx, presentation organ, organs of all dx, psych flag."""
    dx = dx.sort_values([key, "seq_num"])
    dx["strict"] = [icd_organ(c, v) for c, v in zip(dx.icd_code, dx.icd_version)]
    dx["loose"] = [icd_organ(c, v, loose=True) for c, v in zip(dx.icd_code, dx.icd_version)]
    dx["psych"] = [is_psychiatric(c, v) for c, v in zip(dx.icd_code, dx.icd_version)]
    first = dx.groupby(key).head(1).set_index(key)
    strict_any = dx[dx.strict != ""].groupby(key).strict.first()
    out = pd.DataFrame(index=first.index)
    out["primary_strict"] = first["strict"]
    out["primary_code"] = first["icd_code"]
    out["primary_version"] = first["icd_version"].astype(str)
    out["primary_psych"] = first["psych"]
    out["organ"] = strict_any.reindex(out.index).fillna("")
    fallback = out.organ == ""
    out.loc[fallback, "organ"] = first.loc[fallback[fallback].index, "loose"]
    out["all_organs"] = dx[dx.loose != ""].groupby(key).loose.apply(lambda s: sorted(set(s))).reindex(out.index)
    out["all_organs"] = out["all_organs"].apply(lambda v: v if isinstance(v, list) else [])
    if "icd_title" in dx:
        out["primary_title"] = first["icd_title"]
        out["titles"] = dx.groupby(key).icd_title.apply(list).reindex(out.index)
    return out


# --------------------------------------------------------------------------- ED pool
def _clean_vitals(t: pd.DataFrame) -> pd.DataFrame:
    temp = pd.to_numeric(t.temperature, errors="coerce")
    temp = temp.where(~temp.between(30, 45), temp * 9 / 5 + 32)  # Celsius entries
    out = pd.DataFrame(index=t.index)
    out["temperature_f"] = temp.where(temp.between(85, 110)).round(1)
    for col, name, lo, hi in (("heartrate", "heart_rate_bpm", 20, 250), ("resprate", "breathing_rate_per_min", 4, 60),
                              ("o2sat", "oxygen_saturation_pct", 50, 100), ("sbp", "systolic_bp_mmhg", 40, 300),
                              ("dbp", "diastolic_bp_mmhg", 20, 200)):
        v = pd.to_numeric(t[col], errors="coerce")
        out[name] = v.where(v.between(lo, hi))
    pain = pd.to_numeric(t.pain, errors="coerce")
    out["pain_score_0_10"] = pain.where(pain.between(0, 10) & (pain == pain.round()))
    return out


def build_ed_pool(patients: pd.DataFrame, admissions: pd.DataFrame, icu: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_csv(ED / "edstays.csv.gz")
    e["intime"], e["outtime"] = _dt(e.intime), _dt(e.outtime)
    t = pd.read_csv(ED / "triage.csv.gz").drop(columns=["subject_id"])
    e = e.merge(t, on="stay_id", how="inner")
    e["age"] = _age(e, "intime", patients)
    vit = _clean_vitals(e)
    e = pd.concat([e, vit], axis=1)
    cc = e.chiefcomplaint.fillna("").astype(str).str.strip()
    e["chief_complaint"] = cc
    ok = ((e.age >= 18) & cc.str.len().between(2, 200) & ~cc.str.contains("___", regex=False)
          & (vit.drop(columns=["pain_score_0_10"]).notna().sum(axis=1) >= 5)
          & e.intime.notna() & e.outtime.notna() & (e.outtime > e.intime))
    _log(f"ED stays {len(e)}; eligible triage {int(ok.sum())}")
    e = e[ok].copy()

    dx = pd.read_csv(ED / "diagnosis.csv.gz")
    organs = _organ_by_group(dx, "stay_id")
    e = e.join(organs, on="stay_id", how="inner")
    e = e[e.organ != ""].copy()
    e["acuity"] = pd.to_numeric(e.acuity, errors="coerce")

    # Disposition (4 balanced categories)
    disp = {"HOME": "home", "ADMITTED": "admitted", "TRANSFER": "transferred", "LEFT WITHOUT BEING SEEN": "left",
            "ELOPED": "left", "LEFT AGAINST MEDICAL ADVICE": "left"}
    e["disposition_cat"] = e.disposition.map(disp)

    # Critical outcome (Xie et al. 2022): inpatient mortality or ICU within 12 h of ED departure.
    first_icu = icu.groupby("hadm_id").intime.min()
    adm = admissions.set_index("hadm_id")
    linked = e.hadm_id.notna() & e.hadm_id.isin(adm.index)
    hadm = e.hadm_id.where(linked)
    expire = hadm.map(adm.hospital_expire_flag)
    icu_in = hadm.map(first_icu)
    icu12 = icu_in.notna() & (icu_in <= e.outtime + pd.Timedelta(hours=12))
    crit = pd.Series(pd.NA, index=e.index, dtype="object")
    crit[e.disposition == "HOME"] = False
    adm_mask = (e.disposition == "ADMITTED") & linked
    crit[adm_mask] = (expire[adm_mask] == 1) | icu12[adm_mask]
    crit[e.disposition == "EXPIRED"] = True
    e["critical"] = crit

    # 72 h return among home discharges (all ED stays define the next visit).
    allstays = pd.read_csv(ED / "edstays.csv.gz", usecols=["subject_id", "stay_id", "intime"])
    allstays["intime"] = _dt(allstays.intime)
    allstays = allstays.sort_values(["subject_id", "intime"])
    allstays["next_intime"] = allstays.groupby("subject_id").intime.shift(-1)
    e["next_intime"] = e.stay_id.map(allstays.set_index("stay_id").next_intime)
    gap = e.next_intime - e.outtime
    returned = gap.notna() & (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(hours=72))
    dod = e.subject_id.map(patients.dod)
    died_early = dod.notna() & (dod <= (e.outtime + pd.Timedelta(hours=72)).dt.normalize())
    ret = pd.Series(pd.NA, index=e.index, dtype="object")
    home = e.disposition == "HOME"
    ret[home & returned] = True
    ret[home & ~returned & ~died_early] = False
    e["return_72h"] = ret
    e["dx_organ"] = e.primary_strict.where(~e.primary_psych, "")
    return e


# --------------------------------------------------------------------------- inpatient pool
def build_inpatient_pool(patients: pd.DataFrame, admissions: pd.DataFrame, icu: pd.DataFrame) -> pd.DataFrame:
    a = admissions.copy()
    a["age"] = _age(a, "admittime", patients)
    anchor = a.admittime + pd.Timedelta(hours=WINDOW_H)
    flag = a.hospital_expire_flag
    died_disp = a.discharge_location == "DIED"
    consistent = ((flag == 1) & a.deathtime.notna() & died_disp.fillna(False)) | ((flag == 0) & a.deathtime.isna() & ~died_disp.fillna(False))
    ok = ((a.age >= 18) & a.dischtime.notna() & (a.dischtime > anchor) & consistent
          & (a.deathtime.isna() | (a.deathtime > anchor)))
    _log(f"admissions {len(a)}; eligible >24h consistent {int(ok.sum())}")
    a = a[ok].copy()
    anchor = a.admittime + pd.Timedelta(hours=WINDOW_H)

    a["inp_death"] = flag[ok] == 1

    icu_rows = icu[icu.hadm_id.isin(a.hadm_id)]
    joined = icu_rows.merge(a[["hadm_id", "admittime"]], on="hadm_id")
    early_icu = set(joined[joined.intime <= joined.admittime + pd.Timedelta(hours=WINDOW_H)].hadm_id)
    later = icu_rows.merge(a[["hadm_id", "admittime", "dischtime"]], on="hadm_id")
    later = set(later[(later.intime > later.admittime + pd.Timedelta(hours=WINDOW_H)) & (later.intime <= later.dischtime)].hadm_id)
    icu_label = pd.Series(pd.NA, index=a.index, dtype="object")
    no_early = ~a.hadm_id.isin(early_icu)
    icu_label[no_early] = a.hadm_id[no_early].isin(later)
    a["inp_icu_after_24h"] = icu_label

    alive = a.hospital_expire_flag == 0
    dl = a.discharge_location
    nh = pd.Series(pd.NA, index=a.index, dtype="object")
    m = alive & dl.notna() & ~dl.isin(["AGAINST ADVICE", "DIED"])
    nh[m] = ~dl[m].isin(sorted(HOME))
    a["inp_non_home_discharge"] = nh

    # 30-day unplanned readmission; all admissions define the next visit.
    allad = admissions[["subject_id", "hadm_id", "admittime", "admission_type"]].sort_values(["subject_id", "admittime"])
    allad["next_admit"] = allad.groupby("subject_id").admittime.shift(-1)
    allad["next_type"] = allad.groupby("subject_id").admission_type.shift(-1)
    nxt = allad.set_index("hadm_id").reindex(a.hadm_id)
    gap = pd.Series(nxt.next_admit.to_numpy(), index=a.index) - a.dischtime
    next_type = pd.Series(nxt.next_type.to_numpy(), index=a.index)
    within = gap.notna() & (gap <= pd.Timedelta(days=30))
    overlap = gap.notna() & (gap <= pd.Timedelta(0))
    planned = next_type.isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])
    dod = a.subject_id.map(patients.dod)
    died30 = dod.notna() & (dod <= (a.dischtime + pd.Timedelta(days=30)).dt.normalize())
    rd = pd.Series(pd.NA, index=a.index, dtype="object")
    base = alive & dl.notna() & ~dl.isin(["HOSPICE", "AGAINST ADVICE", "ACUTE HOSPITAL", "DIED"]) & ~overlap
    rd[base & within & ~planned] = True
    rd[base & ~within & ~died30] = False
    a["inp_readmit_30d"] = rd

    dx = pd.read_csv(HOSP / "diagnoses_icd.csv.gz", usecols=["hadm_id", "seq_num", "icd_code", "icd_version"])
    dx = dx[dx.hadm_id.isin(a.hadm_id)]
    titles = pd.read_csv(HOSP / "d_icd_diagnoses.csv.gz")
    dx = dx.merge(titles.rename(columns={"long_title": "icd_title"}), on=["icd_code", "icd_version"], how="left")
    dx["icd_title"] = dx.icd_title.fillna("")
    a = a.join(_organ_by_group(dx, "hadm_id"), on="hadm_id", how="inner")
    a = a[a.organ != ""].copy()
    return a


# --------------------------------------------------------------------------- sampling
def waterfill(avail: dict, total: int) -> dict:
    alloc = {k: 0 for k in avail}
    keys = sorted(k for k in avail if avail[k] > 0)
    remaining = total
    while remaining > 0 and keys:
        share = max(1, remaining // len(keys))
        for k in list(keys):
            take = min(share, avail[k] - alloc[k], remaining)
            alloc[k] += take
            remaining -= take
            if alloc[k] >= avail[k]:
                keys.remove(k)
            if remaining == 0:
                break
    return alloc


class Picker:
    """Deterministic stratified sampling with global subject/encounter caps."""

    def __init__(self, max_per_subject: int = 2):
        self.subject_uses: Counter = Counter()
        self.encounters: set = set()
        self.max_per_subject = max_per_subject

    def free(self, row) -> bool:
        return self.subject_uses[row.subject_id] < self.max_per_subject and not (set(row.encounter_keys) & self.encounters)

    def take(self, row) -> None:
        self.subject_uses[row.subject_id] += 1
        self.encounters.update(row.encounter_keys)

    def sample(self, pool: pd.DataFrame, task: str, label_col: str, targets: dict, rng: np.random.Generator,
               commit: bool = True) -> tuple[pd.DataFrame, dict]:
        chosen, cells = [], {}
        for label, target in targets.items():
            sub = pool if label == "all" else pool[pool[label_col].map(lambda v, x=label: v is not pd.NA and v == x).astype(bool)]
            by_organ = {o: g.iloc[rng.permutation(len(g))] for o, g in sub.groupby("organ")}
            alloc = waterfill({o: len(g) for o, g in by_organ.items()}, target)
            got = {o: [] for o in by_organ}
            cursor = {o: 0 for o in by_organ}

            def draw(o, need):
                g = by_organ[o]
                while need > 0 and cursor[o] < len(g):
                    row = g.iloc[cursor[o]]
                    cursor[o] += 1
                    if self.free(row):
                        got[o].append(row)
                        if commit:
                            self.take(row)
                        need -= 1
                return need

            deficit = sum(draw(o, n) for o, n in alloc.items())
            while deficit > 0:  # redistribute shortfall to organs that still have supply
                open_organs = sorted((o for o in by_organ if cursor[o] < len(by_organ[o])), key=lambda o: len(got[o]))
                if not open_organs:
                    break
                before = deficit
                for o in open_organs:
                    if deficit == 0:
                        break
                    deficit -= 1 - draw(o, 1)
                if deficit == before:
                    break
            for o, rows in got.items():
                cells[(task, str(label), o)] = {"pool": int(len(by_organ[o])), "selected": len(rows)}
                for row in rows:
                    record = row.copy()
                    record["task"], record["label"] = task, label
                    chosen.append(record)
            if deficit:
                _log(f"WARNING {task}/{label}: short by {deficit}")
        return pd.DataFrame(chosen), cells


# --------------------------------------------------------------------------- inpatient features
def _stream_filter(path: Path, columns: dict, key: str, values: set, extra=None) -> pd.DataFrame:
    convert = pacsv.ConvertOptions(include_columns=list(columns), column_types=columns,
                                   timestamp_parsers=["%Y-%m-%d %H:%M:%S"])
    reader = pacsv.open_csv(path, convert_options=convert, read_options=pacsv.ReadOptions(block_size=1 << 26))
    keyset = pa.array(sorted(values), type=columns[key])
    parts = []
    for batch in reader:
        mask = pc.is_in(batch[key], value_set=keyset)
        if extra is not None:
            mask = pc.and_(mask, extra(batch))
        parts.append(batch.filter(mask))
    return pa.Table.from_batches(parts).to_pandas() if parts else pd.DataFrame(columns=list(columns))


def inpatient_features(cand: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Labs/meds/care unit in the first 24 h for candidate admissions (cached)."""
    hadms = set(cand.hadm_id.astype("int64"))
    tag = hashlib.sha256(",".join(map(str, sorted(hadms))).encode()).hexdigest()[:12]
    labs_path, meds_path = cache / f"labs_{tag}.parquet", cache / f"meds_{tag}.parquet"
    subjects = set(cand.subject_id.astype("int64"))
    d = pd.read_csv(HOSP / "d_labitems.csv.gz")
    panel = d[d.label.isin(LAB_PANEL) & (d.fluid == "Blood")]
    item_label = dict(zip(panel.itemid, panel.label))
    if not labs_path.exists():
        _log("streaming labevents ...")
        itemset = pa.array(sorted(item_label), type=pa.int64())
        labs = _stream_filter(HOSP / "labevents.csv.gz",
                              {"subject_id": pa.int64(), "itemid": pa.int64(), "charttime": pa.timestamp("s"),
                               "valuenum": pa.float64(), "valueuom": pa.string(), "flag": pa.string()},
                              "subject_id", subjects, extra=lambda b: pc.is_in(b["itemid"], value_set=itemset))
        labs.to_parquet(labs_path)
        _log(f"labs rows {len(labs)}")
    if not meds_path.exists():
        _log("streaming prescriptions ...")
        meds = _stream_filter(HOSP / "prescriptions.csv.gz",
                              {"hadm_id": pa.int64(), "starttime": pa.timestamp("s"), "drug": pa.string()}, "hadm_id", hadms)
        meds.to_parquet(meds_path)
        _log(f"med rows {len(meds)}")
    labs, meds = pd.read_parquet(labs_path), pd.read_parquet(meds_path)
    window = cand[["hadm_id", "subject_id", "admittime"]].drop_duplicates("hadm_id")

    # Labs: subject-matched, from 12 h before admission (ED draws) to 24 h after.
    lj = labs.merge(window, on="subject_id")
    lj = lj[(lj.charttime >= lj.admittime - pd.Timedelta(hours=12)) & (lj.charttime <= lj.admittime + pd.Timedelta(hours=WINDOW_H))
            & lj.valuenum.notna()]
    lj["test"] = lj.itemid.map(item_label)
    lj = lj.sort_values(["hadm_id", "test", "charttime"])
    lab_state = {}
    for (hadm, test), g in lj.groupby(["hadm_id", "test"], sort=False):
        entry = {"test": test, "unit": (g.valueuom.dropna().iloc[0] if g.valueuom.notna().any() else None),
                 "first": float(g.valuenum.iloc[0]), "last": float(g.valuenum.iloc[-1]),
                 "n_measurements": int(len(g)), "any_abnormal_flag": bool((g.flag == "abnormal").any())}
        lab_state.setdefault(hadm, []).append({k: v for k, v in entry.items() if v is not None})
    order = {name: i for i, name in enumerate(LAB_PANEL)}
    for v in lab_state.values():
        v.sort(key=lambda e: order[e["test"]])

    mj = meds.merge(window, on="hadm_id")
    mj = mj[(mj.starttime >= mj.admittime) & (mj.starttime <= mj.admittime + pd.Timedelta(hours=WINDOW_H)) & mj.drug.notna()]
    mj = mj.sort_values(["hadm_id", "starttime"])
    med_state = mj.groupby("hadm_id").drug.apply(lambda s: list(dict.fromkeys(x.strip() for x in s if x.strip()))[:30]).to_dict()

    tr = pd.read_csv(HOSP / "transfers.csv.gz", usecols=["hadm_id", "careunit", "intime", "outtime"])
    tr = tr[tr.hadm_id.isin(hadms)]
    tr["intime"], tr["outtime"] = _dt(tr.intime), _dt(tr.outtime)
    tr = tr.merge(window[["hadm_id", "admittime"]], on="hadm_id")
    at24 = tr.admittime + pd.Timedelta(hours=WINDOW_H)
    tr = tr[(tr.intime <= at24) & tr.careunit.notna() & (tr.careunit != "UNKNOWN")].sort_values(["hadm_id", "intime"])
    unit = tr.groupby("hadm_id").careunit.last().to_dict()

    out = cand.copy()
    out["labs"] = out.hadm_id.map(lab_state)
    out["meds"] = out.hadm_id.map(med_state)
    out["care_unit_24h"] = out.hadm_id.map(unit)
    return out


def ed_presentation(admissions_cand: pd.DataFrame, ed_all: pd.DataFrame) -> dict:
    """ED triage + ED diagnoses for admissions that came through the ED (known before admission)."""
    linked = ed_all[ed_all.hadm_id.isin(admissions_cand.hadm_id)].sort_values("intime").groupby("hadm_id").tail(1)
    result = {}
    for row in linked.itertuples():
        result[int(row.hadm_id)] = {"chief_complaint": row.chief_complaint, "triage_vital_signs": _vitals_dict(row),
                                    "esi_acuity": (int(row.acuity) if row.acuity == row.acuity else None),
                                    "ed_diagnoses": [str(t).strip().capitalize() for t in (row.titles if isinstance(row.titles, list) else [])][:6]}
        result[int(row.hadm_id)] = {k: v for k, v in result[int(row.hadm_id)].items() if v not in (None, [])}
    return result


# --------------------------------------------------------------------------- rendering
VITAL_COLS = ["temperature_f", "heart_rate_bpm", "breathing_rate_per_min", "oxygen_saturation_pct",
              "systolic_bp_mmhg", "diastolic_bp_mmhg", "pain_score_0_10"]


def _num(v):
    return int(v) if float(v).is_integer() else round(float(v), 1)


def _vitals_dict(row) -> dict:
    return {c: _num(getattr(row, c)) for c in VITAL_COLS if getattr(row, c) == getattr(row, c) and getattr(row, c) is not None}


def _patient(row) -> dict:
    age = int(row.age)
    return {"age_years": age if age < 89 else "89 or older", "sex": {"F": "female", "M": "male"}.get(row.gender, "unknown")}


def ed_state(row) -> dict:
    transport = str(row.arrival_transport or "unknown").lower()
    return {"setting": "Emergency department triage, before physician evaluation",
            "demographics": _patient(row), "arrival_transport": transport,
            "chief_complaint": row.chief_complaint, "triage_vital_signs": _vitals_dict(row)}


ESI_LEVELS = [
    (1, "ESI 1 - Resuscitation", "Requires an immediate life-saving intervention."),
    (2, "ESI 2 - Emergent", "High-risk situation, new confusion/lethargy, severe pain or distress, or danger-zone vital signs; should not wait."),
    (3, "ESI 3 - Urgent", "Stable, but expected to need two or more ED resources (e.g., labs plus imaging)."),
    (4, "ESI 4 - Less urgent", "Stable, expected to need one ED resource."),
    (5, "ESI 5 - Non-urgent", "Stable, expected to need no ED resources beyond examination."),
]
DISPOSITION_OPTIONS = [("A", "home", "Discharged home"), ("B", "admitted", "Admitted to this hospital"),
                       ("C", "transferred", "Transferred to another facility"),
                       ("D", "left", "Left before ED care was completed (left without being seen, eloped, or left against medical advice)")]


def render(row, keyer, organ_rng: np.random.Generator, dx_position: int):
    task, label = row.task, row.label
    if task.startswith("ed_"):
        state = ed_state(row)
        encounter = f"ed:{int(row.stay_id)}"
    else:
        state = row.inp_state
        encounter = f"hadm:{int(row.hadm_id)}"
    rule_output: dict = {}
    if task == "ed_acuity":
        primitive, task_type = "score", "screening_risk"
        question = "Which Emergency Severity Index (ESI) level was assigned to this patient at triage?"
        criteria = {"kind": "score", "instructions": "Choose the ESI triage level recorded by the triage nurse. ESI 1 is the most urgent and ESI 5 the least urgent.",
                    "levels": [{"value": v, "label": l, "description": d} for v, l, d in ESI_LEVELS]}
        answer = {"kind": "score", "value": float(label), "tolerance": 0.0}
        policy, rule = "v3.ed.triage_acuity", "mimic.ed.triage.acuity"
    elif task == "ed_disposition":
        primitive, task_type = "choice", "treatment_procedure"
        question = "What was the final disposition of this emergency department visit?"
        criteria = {"kind": "choice", "instructions": "Select the single disposition recorded at the end of this ED visit.",
                    "options": [{"id": i, "label": l} for i, _, l in DISPOSITION_OPTIONS]}
        answer = {"kind": "choice", "option_id": next(i for i, k, _ in DISPOSITION_OPTIONS if k == label), "acceptable_option_ids": []}
        policy, rule = "v3.ed.disposition", "mimic.ed.edstays.disposition"
        rule_output["raw_disposition"] = row.disposition
    elif task == "ed_critical":
        primitive, task_type = "noul", "prognosis_outcome"
        question = "Will this emergency department visit lead to a critical outcome?"
        criteria = {"kind": "noul", "instructions": "Judge one explicitly defined outcome using only the triage information.",
                    "condition": "Critical outcome: the patient dies in the ED or during the subsequent hospital admission, or is admitted to an intensive care unit within 12 hours after leaving the ED.",
                    "yes_means": "A critical outcome occurred.", "no_means": "No critical outcome occurred (death in the ED or hospital, or ICU admission within 12 hours, did not happen)."}
        answer = {"kind": "noul", "probability": 1.0 if label else 0.0, "label": bool(label)}
        policy, rule = "v3.ed.critical_outcome", "mimic.ed.critical_outcome.xie2022"
        rule_output["raw_disposition"] = row.disposition
    elif task == "ed_return_72h":
        primitive, task_type = "noul", "follow_up_recurrence"
        state["ed_disposition"] = "discharged home"
        question = "Will this patient return to the emergency department within 72 hours after being discharged home?"
        criteria = {"kind": "noul", "instructions": "Judge one explicitly defined outcome using only the information available at triage and the fact that the patient was discharged home.",
                    "condition": "The patient has another visit to this hospital's emergency department within 72 hours after leaving the ED.",
                    "yes_means": "A return ED visit within 72 hours occurred.", "no_means": "No return visit to this ED within 72 hours."}
        answer = {"kind": "noul", "probability": 1.0 if label else 0.0, "label": bool(label)}
        policy, rule = "v3.ed.return_72h", "mimic.ed.return_72h"
    elif task == "ed_dx_organ":
        primitive, task_type = "choice", "diagnosis"
        gold = row.dx_organ
        excluded = set(row.all_organs) | {gold, row.organ}
        distractors = list(organ_rng.choice(sorted(o for o in ORGAN_LABELS if o not in excluded), size=4, replace=False))
        ordered = distractors[:dx_position] + [gold] + distractors[dx_position:]
        ids = "ABCDE"
        question = "Which organ system does the principal diagnosis recorded at the end of this ED visit belong to?"
        criteria = {"kind": "choice", "instructions": "Select the organ system of the principal (first-listed) ED discharge diagnosis.",
                    "options": [{"id": ids[i], "label": ORGAN_LABELS[o]} for i, o in enumerate(ordered)]}
        answer = {"kind": "choice", "option_id": ids[dx_position], "acceptable_option_ids": []}
        policy, rule = "v3.ed.primary_dx_organ", "mimic.ed.diagnosis.seq1_icd_organ"
        rule_output.update(primary_icd=f"{row.primary_version}:{row.primary_code}", option_organs=ordered)
    else:
        task_type = "follow_up_recurrence" if task == "inp_readmit_30d" else "prognosis_outcome"
        primitive = "noul"
        spec = {
            "inp_death": ("Will this hospitalization end in in-hospital death?",
                          "The patient dies before hospital discharge (the patient is alive at the end of the first 24 hours).",
                          "In-hospital death occurred.", "The patient was discharged alive."),
            "inp_icu_after_24h": ("Will this patient be admitted to an intensive care unit later during this hospitalization?",
                                  "The patient, who was not in an ICU during the first 24 hours, is admitted to an ICU after hour 24 and before discharge.",
                                  "ICU admission after hour 24 occurred.", "No ICU admission during the rest of the hospitalization."),
            "inp_non_home_discharge": ("Assuming the patient survives to discharge, will they be discharged to somewhere other than home?",
                                       "The patient is discharged alive to a non-home destination (skilled nursing, rehabilitation, long-term acute care, hospice, psychiatric or other facility). Home with home health services counts as home.",
                                       "Discharged to a non-home destination.", "Discharged home (with or without home health services)."),
            "inp_readmit_30d": ("Will this patient have an unplanned readmission to this hospital within 30 days after discharge?",
                                "A non-elective admission to this hospital begins within 30 days after the discharge of this hospitalization.",
                                "Unplanned readmission within 30 days occurred.", "No admission to this hospital within 30 days."),
        }[task]
        question = spec[0]
        criteria = {"kind": "noul", "instructions": "Judge one explicitly defined outcome using only the information in the state.",
                    "condition": spec[1], "yes_means": spec[2], "no_means": spec[3]}
        answer = {"kind": "noul", "probability": 1.0 if label else 0.0, "label": bool(label)}
        policy, rule = f"v3.inpatient.{task[4:]}", f"mimic.inpatient.{task[4:]}"
        rule_output["discharge_location"] = None if row.discharge_location != row.discharge_location else row.discharge_location

    item_id = "v3-" + keyer(f"item|{task}|{encounter}")[:28]
    provenance = "v3prov-" + keyer(f"prov|{task}|{encounter}")[:40]
    secondary = []
    titles = row.titles if isinstance(row.titles, list) else []
    if row.primary_psych:
        secondary.append("psychiatric")
    for title in titles[:3]:
        secondary.extend(infer_secondary_categories(str(title)))
    scenarios = sorted({s for title in titles[:1] for s in infer_scenarios(str(title))})
    item = {"item_id": item_id, "primitive": primitive, "organ": row.organ, "task_type": task_type,
            "question": question, "state": state, "criteria": criteria,
            "metadata": {"source_family": "mimic", "difficulty": "medium", "gold_grade": "G2",
                         "provenance_ref": provenance, "cluster_id": "v3-subj-" + keyer(f"subject|{int(row.subject_id)}")[:32],
                         "tags": ["v3", "track:" + ("ed_triage" if task.startswith("ed_") else "inpatient_early_prognosis"), "task:" + task],
                         "secondary_categories": sorted(set(secondary)), "scenarios": scenarios,
                         "generation_method": GENERATION_METHOD, "reviewed": False, "quality_score": 0.8}}
    rule_output.update(task=task, label=label if not isinstance(label, (np.integer, np.bool_)) else label.item(),
                       sampling=row.sampling)
    gold = {"item_id": item_id, "answer": answer, "grade": "G2", "policy_id": policy, "rule_id": rule,
            "rule_version": RULE_VERSION, "rule_output": json.loads(json.dumps(rule_output, default=str))}
    private = {"provenance_ref": provenance, "item_id": item_id, "source_family": "mimic",
               "source_record_id": encounter, "source_cluster_id": f"subject:{int(row.subject_id)}",
               "locator": {"subject_id": int(row.subject_id), "stay_id": (int(row.stay_id) if task.startswith("ed_") else None),
                           "hadm_id": (None if row.hadm_id != row.hadm_id else int(row.hadm_id))},
               "content_sha256": hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest(),
               "policy_id": policy, "rule_id": rule, "rule_version": RULE_VERSION,
               "observation_window": ({"anchor": "ed_triage"} if task.startswith("ed_") else
                                      {"anchor": "hospital_admission", "end_hours": WINDOW_H, "labs_from_hours": -12}),
               "rule_output": gold["rule_output"]}
    return (BenchmarkItem.model_validate(item), GoldRecord.model_validate(gold),
            PrivateProvenanceRecord.model_validate(private))


def inpatient_state(row, ed_pres: dict) -> dict:
    state = {"observation_window_hours": WINDOW_H,
             "time_anchor": "Information available up to 24 hours after hospital admission",
             "demographics": _patient(row),
             "admission_context": {"type": ADMISSION_TYPES.get(row.admission_type, str(row.admission_type).lower()),
                                   "source": str(row.admission_location or "unknown").lower()}}
    pres = ed_pres.get(int(row.hadm_id))
    if pres:
        state["ed_presentation"] = pres
    state["laboratory_results_first_24h"] = row.labs if isinstance(row.labs, list) else []
    state["medications_started_first_24h"] = row.meds if isinstance(row.meds, list) else []
    if isinstance(row.care_unit_24h, str):
        state["care_unit_at_hour_24"] = row.care_unit_24h
    if row.task == "inp_readmit_30d":
        state["hospital_course"] = {"length_of_stay_days": round((row.dischtime - row.admittime).total_seconds() / 86400, 1),
                                    "discharge_destination": str(row.discharge_location).lower()}
        state["time_anchor"] = "Information from the first 24 hours of admission plus the length of stay and discharge destination"
    return state


# --------------------------------------------------------------------------- main
def _write_gz(path: Path, records) -> str:
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(record.model_dump_json() + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="staging/v3-mimic-20261002")
    parser.add_argument("--cache", default="private/v3-mimic-cache-20261002")
    args = parser.parse_args(argv)
    out, cache = ROOT / args.out, ROOT / args.cache
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    key_path = cache / "hmac_key"
    if not key_path.exists():
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_hex(32).encode())
        os.close(fd)
    key = key_path.read_bytes()

    def keyer(text: str) -> str:
        # Letters only (hex -> a..p): digit runs in IDs trip the phone/date privacy scanners.
        digest = hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
        return digest.translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))

    rng = np.random.default_rng(SEED)
    patients = load_patients()
    admissions = pd.read_csv(HOSP / "admissions.csv.gz", usecols=[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type", "admission_location",
        "discharge_location", "hospital_expire_flag"])
    for col in ("admittime", "dischtime", "deathtime"):
        admissions[col] = _dt(admissions[col])
    admissions["gender"] = admissions.subject_id.map(patients.gender)
    icu = pd.read_csv(ICU / "icustays.csv.gz", usecols=["hadm_id", "intime"])
    icu["intime"] = _dt(icu.intime)

    ed = build_ed_pool(patients, admissions, icu)
    inp = build_inpatient_pool(patients, admissions, icu)
    ed["encounter_keys"] = [[f"ed:{s}"] + ([f"hadm:{int(h)}"] if h == h else []) for s, h in zip(ed.stay_id, ed.hadm_id)]
    inp["encounter_keys"] = [[f"hadm:{int(h)}"] for h in inp.hadm_id]
    _log(f"ED pool {len(ed)}; inpatient pool {len(inp)}")

    pool_stats = {
        "ed_pool_stays": int(len(ed)), "inpatient_pool_admissions": int(len(inp)),
        "natural_prevalence": {
            "ed_acuity": {str(k): int(v) for k, v in ed.acuity.value_counts().sort_index().items()},
            "ed_disposition": {str(k): int(v) for k, v in ed.disposition_cat.value_counts().items()},
            "ed_critical": {str(k): int(v) for k, v in ed.critical.value_counts().items()},
            "ed_return_72h": {str(k): int(v) for k, v in ed.return_72h.value_counts().items()},
            **{t: {str(k): int(v) for k, v in inp[t].value_counts().items()}
               for t in ("inp_death", "inp_icu_after_24h", "inp_non_home_discharge", "inp_readmit_30d")},
        },
    }

    # Inpatient: oversample 2x without committing caps, extract features, then select.
    probe = Picker()
    oversample = []
    for task in ("inp_death", "inp_icu_after_24h", "inp_non_home_discharge", "inp_readmit_30d"):
        frame, _ = probe.sample(inp, task, task, {k: 2 * v for k, v in TARGETS[task].items()}, rng, commit=False)
        oversample.append(frame)
    cand = pd.concat(oversample).drop_duplicates("hadm_id")[inp.columns]
    feats = inpatient_features(cand, cache).set_index("hadm_id")
    n_labs = feats.labs.apply(lambda v: len(v) if isinstance(v, list) else 0)
    passing = set(n_labs[n_labs >= 5].index)
    pass_rate = {}
    for task in TARGETS:
        if task.startswith("inp_"):
            sub = cand[cand[task].notna()]
            pass_rate[task] = {str(lbl): round(float(g.hadm_id.isin(passing).mean()), 4) for lbl, g in sub.groupby(task)}
    pool_stats["inpatient_lab_requirement_pass_rate"] = pass_rate
    inp_ok = inp[inp.hadm_id.isin(passing)].join(feats[["labs", "meds", "care_unit_24h"]], on="hadm_id")
    # icustays can miss short ICU episodes that transfers records; the ICU task premise
    # ("not in an ICU during the first 24 h") must also hold for the visible care unit.
    in_icu_24 = inp_ok.care_unit_24h.fillna("").str.contains(r"Intensive Care|\bICU\b", regex=True)
    inp_ok.loc[in_icu_24, "inp_icu_after_24h"] = pd.NA
    pool_stats["icu_task_excluded_icu_at_24h_by_transfers"] = int(in_icu_24.sum())

    picker = Picker()
    selections, cells = [], {}
    for task in ("inp_death", "inp_icu_after_24h", "inp_non_home_discharge", "inp_readmit_30d"):
        frame, c = picker.sample(inp_ok, task, task, TARGETS[task], rng)
        # Pool for weights = full eligible pool of the cell (lab requirement pass rate recorded separately).
        for (t, lbl, organ), v in c.items():
            v["pool"] = int(((inp[task].astype(str) == lbl) & (inp.organ == organ)).sum())
        selections.append(frame)
        cells.update(c)
    ed_pres = ed_presentation(pd.concat(selections), ed)
    for frame in selections:
        frame["inp_state"] = [inpatient_state(r, ed_pres) for r in frame.itertuples()]

    for task, col in (("ed_acuity", "acuity"), ("ed_disposition", "disposition_cat"), ("ed_critical", "critical"),
                      ("ed_return_72h", "return_72h"), ("ed_dx_organ", "dx_organ")):
        pool = ed[ed[col].notna() & (ed[col] != "")] if col == "dx_organ" else ed[ed[col].notna()]
        if task == "ed_dx_organ":
            # Drop stays whose chief complaint already names the gold organ label (validator: leakage.exact).
            names = pool.dx_organ.map(lambda o: ORGAN_LABELS[o].casefold())
            named = [n in str(cc).casefold() for n, cc in zip(names, pool.chief_complaint)]
            pool_stats["ed_dx_organ_excluded_cc_names_organ"] = int(sum(named))
            pool = pool[[not x for x in named]].assign(organ=pool.dx_organ)
        frame, c = picker.sample(pool, task, col, TARGETS[task], rng)
        if task == "ed_dx_organ":
            frame["label"] = frame["dx_organ"]
        selections.append(frame)
        cells.update(c)

    selected = pd.concat(selections, ignore_index=True)
    selected["sampling"] = [
        {"cell": [t, str(l if t != "ed_dx_organ" else "all"), o], **cells[(t, str(l if t != "ed_dx_organ" else "all"), o)],
         "weight": round(cells[(t, str(l if t != "ed_dx_organ" else "all"), o)]["pool"] / cells[(t, str(l if t != "ed_dx_organ" else "all"), o)]["selected"], 4)}
        for t, l, o in zip(selected.task, selected.label, selected.organ)]
    selected = selected.iloc[rng.permutation(len(selected))].reset_index(drop=True)

    organ_rng = np.random.default_rng(SEED + 1)
    items, golds, privates, rejected = [], [], [], Counter()
    dx_counter = 0
    for row in selected.itertuples():
        position = 0
        if row.task == "ed_dx_organ":
            position, dx_counter = dx_counter % 5, dx_counter + 1
        item, gold, private = render(row, keyer, organ_rng, position)
        issues = [i for i in (*validate_item(item), *validate_gold_pair(item, gold)) if i.severity == "error"]
        if issues:
            rejected.update(f"{row.task}:{i.code}:{'.'.join(map(str, i.loc))}" for i in issues)
            continue
        items.append(item); golds.append(gold); privates.append(private)
    _log(f"rendered {len(items)}; rejected {sum(rejected.values())} {dict(rejected)}")

    hashes = {name: _write_gz(out / f"{name}.jsonl.gz", recs)
              for name, recs in (("items", items), ("gold", golds), ("private", privates))}
    os.chmod(out / "gold.jsonl.gz", 0o600)
    os.chmod(out / "private.jsonl.gz", 0o600)
    tasks = Counter(json.loads(g.model_dump_json())["rule_output"]["task"] for g in golds)
    manifest = {
        "version": "v3", "name": "jev2llm-mimic-v3-ed-triage-and-inpatient-prognosis", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": SEED, "generation_method": GENERATION_METHOD, "rule_version": RULE_VERSION,
        "sources": {"mimic_iv_hosp_icu": str(HOSP.parent), "mimic_iv_ed": "mimic-iv-2.2-ed"},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files_sha256": hashes, "total": len(items), "by_task": dict(sorted(tasks.items())),
        "targets": {t: {str(k): v for k, v in d.items()} for t, d in TARGETS.items()},
        "rejected_by_validation": dict(rejected), "pool": pool_stats,
        "release_policy": "restricted (PhysioNet credentialed); not for public redistribution",
    }
    (out / "assembly_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    _log(json.dumps({"total": len(items), "by_task": manifest["by_task"]}))


if __name__ == "__main__":
    main()
