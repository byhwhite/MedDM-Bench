"""Count source and evaluation label distributions for the 14 MedDM-Bench tasks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from jev2llm_benchmark.mimic import v3, v3_mm


ROOT = v3.ROOT
ASSEMBLY = ROOT / "staging/v3-mm-20261003"
FREEZE = ROOT / "runs/mm-v3-formal-resume-20261007"
SENSITIVITY = ROOT / "runs/error-calibration-analysis-20261017-v1/prevalence_sensitivity.csv"
PANEL = ROOT / "reports/temporal_cutoff_audit_20261101/extraction_manifest.json"
SOURCE_AUDIT = ROOT / "reports/CXR_LINKAGE_FEASIBILITY_20261002.json"
OLD_ASSEMBLY = ROOT / "staging/v3-mimic-20261002/assembly_manifest.json"
QC = ROOT / "runs/curate_v3_mm_20261003.py"
LINKAGE = ROOT / "runs/cxr_linkage_feasibility_20261002.py"
RISK = ("ed_critical", "ed_return_72h", "inp_death", "inp_icu_after_24h")
FIGURE_TASKS = {finding: "cxr_" + finding.lower().replace(" ", "_") for finding in v3_mm.FINDINGS}
TASK_LABELS = {
    **{task: ("negative", "positive") for task in (*RISK, *FIGURE_TASKS.values())},
    "ed_disposition": ("home", "admitted", "transferred", "left"),
    "ed_acuity": tuple(str(i) for i in range(1, 6)),
}
CLINICAL = tuple(v3_mm.PROGNOSIS)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_records(path, key):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    result = {row[key]: row for row in rows}
    assert len(result) == len(rows), path
    return result


def get_source():
    patients = v3.load_patients()
    admissions = pd.read_csv(v3.HOSP / "admissions.csv.gz", usecols=[
        "subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
        "admission_type", "admission_location", "discharge_location", "hospital_expire_flag",
    ])
    for field in ("admittime", "dischtime", "deathtime"):
        admissions[field] = v3._dt(admissions[field])
    admissions["gender"] = admissions.subject_id.map(patients.gender)
    icu = pd.read_csv(v3.ICU / "icustays.csv.gz", usecols=["hadm_id", "intime"])
    icu["intime"] = v3._dt(icu.intime)
    ed = v3.build_ed_pool(patients, admissions, icu)
    inpatient = v3.build_inpatient_pool(patients, admissions, icu)
    assert len(admissions) == 546028 and "MIMIC-IV v3.1" in (v3.MIMIC / "CHANGELOG.txt").read_text()
    return ed, inpatient, admissions, icu


def count_clinical(ed, inpatient):
    counts = {}
    for task, (column, _) in v3_mm.PROGNOSIS.items():
        frame = ed if task.startswith("ed_") else inpatient
        counts[task] = {str(label): int(n) for label, n in frame[column].value_counts().items()}
    return counts


def verify_historical_input(ed, inpatient, ed_linked, inpatient_linked):
    pools = read_json(OLD_ASSEMBLY)["pool"]
    assert (len(ed), len(inpatient)) == (pools["ed_pool_stays"], pools["inpatient_pool_admissions"])
    for task, counts in count_clinical(ed, inpatient).items():
        assert counts == pools["natural_prevalence"][task], task
    historical = read_json(SOURCE_AUDIT)
    expected = historical["ed"]["label_counts_among_linked"]
    assert len(ed_linked) == historical["ed"]["stays_with_in_visit_frontal_cxr"]
    assert len(inpatient_linked) == historical["inpatient"]["admissions_with_early_frontal_cxr"]
    for task, counts in count_clinical(ed_linked, inpatient_linked).items():
        if task.startswith("ed_"):
            prior = expected[v3_mm.PROGNOSIS[task][0].removesuffix("_cat")]
        else:
            prior = historical["inpatient"]["label_counts_among_linked"][task]
        assert counts == prior, task


def verified_formal_population():
    registry = read_json(FREEZE / "selection_registry.json")
    frozen = {row["item_id"]: row for row in registry}
    assert len(registry) == len(frozen) == 10021
    excluded = set(read_json(FREEZE / "excluded_pilot_clusters.json")["cluster_ids"])
    items = read_records(ASSEMBLY / "items.jsonl.gz", "item_id")
    cases = read_records(ASSEMBLY / "cases.jsonl.gz", "case_id")
    private_cases = read_records(ASSEMBLY / "cases_private.jsonl.gz", "case_id")
    excluded_cases = {
        next(tag[5:] for tag in row["metadata"]["tags"] if tag.startswith("case:"))
        for row in items.values() if row["metadata"]["cluster_id"] in excluded
    }
    excluded_subjects = {private_cases[case]["subject_id"] for case in excluded_cases}
    assert len(excluded_subjects) == len(excluded) == 212
    case_ids = {row["case_id"] for row in registry}
    clinical_ids = {row["case_id"] for row in registry if row["task"] in CLINICAL}
    assert len(case_ids) == 7515 and case_ids == clinical_ids
    assert all(cases[case]["report"] for case in case_ids)
    return registry, cases, private_cases, excluded_subjects


def eligible_inpatient(inpatient):
    """Only the lab count and transfer flags are needed from the inpatient state."""
    print("Scanning MIMIC-IV labevents for the full linked inpatient pool", flush=True)
    dictionary = pd.read_csv(v3.HOSP / "d_labitems.csv.gz")
    panel = dictionary[dictionary.label.isin(v3.LAB_PANEL) & dictionary.fluid.eq("Blood")]
    labels = dict(zip(panel.itemid, panel.label))
    itemset = pa.array(sorted(labels), type=pa.int64())
    window = inpatient[["hadm_id", "subject_id", "admittime"]]
    labs = v3._stream_filter(
        v3.HOSP / "labevents.csv.gz",
        {"subject_id": pa.int64(), "itemid": pa.int64(), "charttime": pa.timestamp("s"), "valuenum": pa.float64()},
        "subject_id", set(window.subject_id),
        extra=lambda batch: pc.and_(pc.is_in(batch["itemid"], value_set=itemset), pc.is_valid(batch["valuenum"])),
    )
    joined = labs.merge(window, on="subject_id")
    labs = joined[joined.valuenum.notna() & joined.charttime.between(joined.admittime - pd.Timedelta(hours=12),
                                                                  joined.admittime + pd.Timedelta(hours=v3.WINDOW_H))].copy()
    labs["panel_label"] = labs.itemid.map(labels)
    eligible_counts = labs.groupby("hadm_id").panel_label.nunique()
    eligible = inpatient[inpatient.hadm_id.map(eligible_counts).ge(5)].copy()
    transfers = pd.read_csv(v3.HOSP / "transfers.csv.gz", usecols=["hadm_id", "careunit", "intime"])
    transfers = transfers[transfers.hadm_id.isin(eligible.hadm_id)].copy()
    transfers["intime"] = v3._dt(transfers.intime)
    transfers = transfers.merge(eligible[["hadm_id", "admittime"]], on="hadm_id")
    known = transfers[transfers.intime.le(transfers.admittime + pd.Timedelta(hours=v3.WINDOW_H))
                      & transfers.careunit.notna() & transfers.careunit.ne("UNKNOWN")]
    unit = known.sort_values(["hadm_id", "intime"]).groupby("hadm_id").careunit.last()
    in_icu = eligible.hadm_id.map(unit).fillna("").str.contains(r"Intensive Care|\bICU\b", regex=True)
    excluded_icu = int((in_icu & eligible.inp_icu_after_24h.notna()).sum())
    eligible.loc[in_icu, "inp_icu_after_24h"] = pd.NA
    return eligible, {"dropped_inpatient_fewer_than_five_lab_labels": len(inpatient) - len(eligible),
                      "dropped_icu_task_transfer_premise": excluded_icu}


def source_reports(studies):
    print("Scanning MIMIC-IV-Note for linked CXR reports", flush=True)
    keys = studies.rename(columns={"study_id": "case_id"})
    reports, matches = v3_mm.match_reports(keys)
    return {study: v3_mm.redact(body)[0] for study, body in reports.items()}, matches


def count_findings(study_ids, labels, second=None, reports=None, conflicts=None):
    study_ids = pd.Series(study_ids).reset_index(drop=True)
    first = v3_mm.perception_labels(labels, study_ids).reset_index(drop=True)
    second = v3_mm.perception_labels(second, study_ids).reset_index(drop=True) if second is not None else first
    counts, excluded = {}, {}
    for finding, task in FIGURE_TASKS.items():
        positive = first[finding].eq(True) & second[finding].eq(True)
        negative = first[finding].eq(False) & second[finding].eq(False)
        dropped = sum(conflicts(reports[study], finding) for study in study_ids[positive]) if reports is not None else 0
        counts[task] = {"True": int(positive.sum()) - dropped, "False": int(negative.sum())}
        excluded[task] = dropped
    return counts, excluded


def count_sample(registry):
    gold = read_records(ASSEMBLY / "gold.jsonl.gz", "item_id")
    counts = {task: Counter() for task in TASK_LABELS}
    for row in registry:
        record = gold[row["item_id"]]
        assert record["rule_output"]["task"] == row["task"]
        counts[row["task"]][str(record["rule_output"]["label"])] += 1
    return counts


def label_name(label):
    if label == "True":
        return "positive"
    if label == "False":
        return "negative"
    return label.removesuffix(".0")


def rows_for(cohort, unit, counts):
    rows = []
    for task in sorted(counts):
        mapped = {label_name(label): n for label, n in counts[task].items()}
        labels = TASK_LABELS[task]
        assert set(mapped) <= set(labels), (task, set(mapped) - set(labels))
        total = sum(mapped.values())
        assert total > 0
        for label in labels:
            n = mapped.get(label, 0)
            rows.append(dict(cohort=cohort, task=task, label=label, observation_unit=unit,
                             label_count=n, eligible_count=total, fraction=f"{n / total:.12f}"))
    return rows


def pin_sources():
    assembly = read_json(ASSEMBLY / "assembly_manifest.json")
    audit = read_json(PANEL)
    used_archive_files = ("hosp/admissions.csv.gz", "hosp/patients.csv.gz", "hosp/diagnoses_icd.csv.gz",
                          "hosp/d_icd_diagnoses.csv.gz", "hosp/labevents.csv.gz", "hosp/d_labitems.csv.gz",
                          "hosp/transfers.csv.gz", "icu/icustays.csv.gz")
    sumfile = v3.MIMIC / "SHA256SUMS.txt"
    release = {path.removeprefix("./"): digest for digest, path in (
        line.split(maxsplit=1) for line in sumfile.read_text().splitlines() if line.strip()
    )}
    expected = {v3.MIMIC / path: release[path] for path in used_archive_files}
    for entry in audit.values():
        if isinstance(entry, dict) and "source_sha256" in entry:
            path = Path(entry["source"])
            if path in expected:
                assert expected[path] == entry["source_sha256"], path
            elif path.name in {"radiology.csv.gz", "edstays.csv.gz", "diagnosis.csv.gz"}:
                expected[path] = entry["source_sha256"]
    expected.update({ROOT / path: digest for path, digest in assembly["input_sha256"].items()})
    expected.update({ASSEMBLY / f"{name}.jsonl.gz": assembly["files_sha256"][name]
                     for name in ("items", "gold", "cases", "cases_private")})
    expected[Path(v3.__file__)] = assembly["dependency_sha256"][str(Path(v3.__file__).relative_to(ROOT))]
    expected[Path(v3_mm.__file__)] = assembly["code_sha256"]
    expected[QC] = assembly["curation"]["code_sha256"]
    expected[v3_mm.META / "mimic-cxr-2.0.0-negbio.csv.gz"] = assembly["curation"]["negbio_sha256"]
    extra = [v3.ED / "triage.csv.gz", v3_mm.NOTE / "radiology_detail.csv.gz", v3_mm.META / "IMAGE_FILENAMES",
             FREEZE / "selection_registry.json", FREEZE / "excluded_pilot_clusters.json", ASSEMBLY / "assembly_manifest.json",
             OLD_ASSEMBLY, SOURCE_AUDIT, LINKAGE, PANEL, SENSITIVITY, sumfile, Path(__file__).resolve()]
    print("Verifying data hashes and original build bindings", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = dict(zip([*expected, *extra], pool.map(sha, [*expected, *extra])))
    assert all(actual[path] == digest for path, digest in expected.items()), [
        path for path, digest in expected.items() if actual[path] != digest
    ]
    return {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest
            for path, digest in actual.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.out / name for name in ("a4_source_prevalence.csv", "a4_prevalence_grid.csv", "a4_source_manifest.json")]
    assert not any(path.exists() for path in paths), "Use a new output directory or preserve the prior result."

    hashes = pin_sources()
    registry, frozen_cases, private_cases, excluded = verified_formal_population()
    ed, inpatient, admissions, icu = get_source()
    original_studies = runpy.run_path(str(LINKAGE))["studies"]()
    original_ed = v3_mm.link_ed(ed, original_studies)
    original_inpatient = v3_mm.link_inpatient(inpatient, original_studies)
    verify_historical_input(ed, inpatient, original_ed, original_inpatient)
    rows = rows_for("mimic_iv_clinical_source", "encounter", count_clinical(ed, inpatient))
    rows += rows_for("historical_clinical_sampling_pool", "encounter", count_clinical(original_ed, original_inpatient))
    print("Reproduced historical pre-sampling clinical counts", flush=True)

    studies = v3_mm.studies()
    listed = set((v3_mm.META / "IMAGE_FILENAMES").read_text().splitlines())
    assert all(v3_mm.image_relpath(r.subject_id, r.study_id, r.dicom_id) in listed for r in studies.itertuples())
    ed_linked, inpatient_linked = v3_mm.link_ed(ed, studies), v3_mm.link_inpatient(inpatient, studies)
    early = ed_linked.hadm_id.map(admissions.set_index("hadm_id").deathtime).le(ed_linked.study_time)
    early |= ed_linked.hadm_id.map(icu.groupby("hadm_id").intime.min()).le(ed_linked.study_time)
    early_labeled = early & ed_linked.critical.notna() & ~ed_linked.subject_id.isin(excluded)
    ed_linked.loc[early, "critical"] = pd.NA
    ed_linked = ed_linked[~ed_linked.subject_id.isin(excluded)].copy()
    inpatient_linked = inpatient_linked[~inpatient_linked.subject_id.isin(excluded)].copy()
    linked_ids = pd.concat([ed_linked.study_id, inpatient_linked.study_id]).drop_duplicates()
    report_studies = studies.loc[studies.study_id.isin(linked_ids), ["study_id", "subject_id", "study_time"]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        inpatient_future = pool.submit(eligible_inpatient, inpatient_linked)
        reports_future = pool.submit(source_reports, report_studies)
        inpatient_eligible, drops = inpatient_future.result()
        reports, matches = reports_future.result()
    for row in private_cases.values():
        if row["subject_id"] in excluded:
            continue
        study = row["study_id"]
        assert reports.get(study) == frozen_cases[row["case_id"]]["report"], row["case_id"]
        assert matches.get(study) == row["report_match"], row["case_id"]
    ed_eligible = ed_linked[ed_linked.study_id.isin(reports)]
    inpatient_eligible = inpatient_eligible[inpatient_eligible.study_id.isin(reports)]
    clinical_eligible = count_clinical(ed_eligible, inpatient_eligible)
    rows += rows_for("benchmark_eligible_source", "encounter", clinical_eligible)
    print("Reproduced frozen report matches and counted the benchmark-eligible clinical pool", flush=True)

    columns = ["study_id", "No Finding", *v3_mm.FINDINGS]
    chex, negbio = [pd.read_csv(v3_mm.META / f"mimic-cxr-2.0.0-{name}.csv.gz", usecols=columns).set_index("study_id")
                    for name in ("chexpert", "negbio")]
    conflicts = runpy.run_path(str(QC))["explicitly_conflicts"]
    # The sampled clinical cases all enter the historical imaging pool before the 3-task case limit.
    historical_case_studies = [row["study_id"] for row in private_cases.values()]
    original_findings, _ = count_findings(historical_case_studies, chex)
    rows += rows_for("historical_cxr_sampling_pool", "case", original_findings)
    frontal_findings, _ = count_findings(studies.study_id, chex, negbio)
    rows += rows_for("mimic_cxr_frontal_source", "study", frontal_findings)
    ed_columns = [column for task, (column, _) in v3_mm.PROGNOSIS.items() if task.startswith("ed_")]
    ed_studies = ed_eligible.loc[ed_eligible[ed_columns].notna().any(axis=1), "study_id"]
    study_ids = pd.concat([ed_studies, inpatient_eligible.study_id]).drop_duplicates()
    source_findings, qc_drops = count_findings(study_ids, chex, negbio, reports, conflicts)
    rows += rows_for("benchmark_eligible_source", "study", source_findings)
    frozen_case_ids = sorted({row["case_id"] for row in registry})
    paired_studies = [private_cases[case]["study_id"] for case in frozen_case_ids]
    before_balance_findings, _ = count_findings(paired_studies, chex, negbio, reports, conflicts)
    rows += rows_for("frozen_clinical_case_pool_before_cxr_balance", "case", before_balance_findings)
    sample = count_sample(registry)
    rows += rows_for("frozen_evaluation", "task_record", sample)
    assert len({r["task"] for r in rows if r["cohort"] == "benchmark_eligible_source"}) == len(TASK_LABELS) == 14
    assert sum(sum(counts.values()) for counts in sample.values()) == 10021

    with SENSITIVITY.open() as stream:
        scenario_rows = list(csv.DictReader(stream))
    assert len(scenario_rows) == 840 and {r["task"] for r in scenario_rows} == set(RISK)
    grid = sorted({float(row["target_prevalence"]) for row in scenario_rows})
    assert grid == [.01, .05, .10, .20, .50]
    grid_rows = []
    for cohort in ("mimic_iv_clinical_source", "historical_clinical_sampling_pool", "benchmark_eligible_source"):
        for row in rows:
            if row["cohort"] == cohort and row["task"] in RISK and row["label"] == "positive":
                rate = row["label_count"] / row["eligible_count"]
                grid_rows.append({**row, "lower_grid_prevalence": max(value for value in grid if value <= rate),
                                  "upper_grid_prevalence": min(value for value in grid if value >= rate)})

    args.out.mkdir(parents=True, exist_ok=True)
    for path, records in zip(paths, (rows, grid_rows)):
        with path.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    with paths[2].open("x") as output:
        json.dump({"sources_sha256": hashes, "historical_ed_stays": len(original_ed),
                   "historical_inpatient_admissions": len(original_inpatient), "excluded_pilot_patients": len(excluded),
                   "ed_critical_labels_censored_for_known_early_event": int(early_labeled.sum()), **drops,
                   "mapped_source_frontal_studies": len(studies), "source_linked_studies_after_pilot_exclusion": len(linked_ids),
                   "source_linked_studies_with_report": len(reports), "benchmark_eligible_source_cxr_studies": len(study_ids),
                   "matched_frozen_reports_checked_after_pilot_exclusion": sum(
                       row["subject_id"] not in excluded for row in private_cases.values()),
                   "source_cxr_report_conflicts_excluded_by_task": qc_drops,
                   "frozen_evaluation_task_records": len(registry), "prevalence_sensitivity_grid": grid,
                   "source_versions": {"MIMIC-IV": "3.1", "MIMIC-IV-ED": "2.2", "MIMIC-IV-Note": "2.2",
                                       "MIMIC-CXR-JPG": "2.0.0"}}, output, indent=2)
        output.write("\n")
    print(f"Wrote {len(rows)} prevalence rows and {len(grid_rows)} grid comparison rows", flush=True)


if __name__ == "__main__":
    main()
