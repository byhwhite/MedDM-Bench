"""Low-cost QC for report-derived CXR perception gold, preserving clinical tasks.

1. Require CheXpert and NegBio to agree (both explicit, or blank with each
   labeler's No Finding=1). Uncertainty/disagreement is held, never relabeled.
2. Hold positive claims whose matched report contains explicit absence or
   cannot-exclude language for that finding. Sentence-level, conservative;
   this is an exclusion heuristic, not a clinical truth oracle.
3. Keep exactly equal positives/negatives within each finding by deterministic
   SHA-256 item ordering. No model predictions are consulted.

Consumes a preserved base build, writes to a new directory; no overwrite.
"""
import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "public_benchmarks/MIMIC-metadata"
FINDING_TERMS = {
    "Atelectasis": r"atelecta\w*",
    "Cardiomegaly": r"cardiomegaly|cardiac enlargement|enlarged heart",
    "Consolidation": r"consolidat\w*",
    "Edema": r"(?:pulmonary\s+)?edema",
    "Lung Opacity": r"(?:lung\s+)?opacit(?:y|ies)",
    "Pleural Effusion": r"(?:pleural\s+)?effusions?",
    "Pneumothorax": r"pneumothora(?:x|ces)",
    "Support Devices": r"support devices?|tubes?|catheters?",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle]


def known(value, no_finding):
    if value == 1:
        return True
    if value == 0 or (pd.isna(value) and no_finding == 1):
        return False
    return None


def explicitly_conflicts(report, finding):
    if not report:
        return False
    term = FINDING_TERMS[finding]
    sentences = re.split(r"(?<=[.!?])\s+|\n", report.lower())
    for sentence in sentences:
        for match in re.finditer(term, sentence):
            prefix, suffix = sentence[:match.start()], sentence[match.end():]
            # Do not treat 'no change in the ...' as absence of a finding.
            absence = re.search(r"\b(?:no|without)\b[^.!?]{0,100}$", prefix)
            if absence and not re.search(r"\b(?:change|interval change)\b", absence.group()):
                return True
            if re.search(r"\b(?:no\s+)?(?:evidence|sign)\s+of\s*$", suffix):
                continue
            if re.match(r"\s+(?:cannot|can not|could not|can't)\s+be\s+(?:excluded|ruled out)", suffix):
                return True
            if re.search(r"(?:cannot|can not|could not)\s+exclude\s*(?:an?\s+)?$", prefix):
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, dest = ROOT / args.source, ROOT / args.out
    assert not dest.exists(), "Refusing to overwrite a dataset"
    items, gold, private = [load(source / f"{name}.jsonl.gz") for name in ("items", "gold", "private")]
    assert [r["item_id"] for r in items] == [r["item_id"] for r in gold] == [r["item_id"] for r in private]
    cases = {r["case_id"]: r for r in load(source / "cases.jsonl.gz")}
    cp = {r["case_id"]: r for r in load(source / "cases_private.jsonl.gz")}
    chex_path, neg_path = META / "mimic-cxr-2.0.0-chexpert.csv.gz", META / "mimic-cxr-2.0.0-negbio.csv.gz"
    chex, neg = [pd.read_csv(p).set_index("study_id") for p in (chex_path, neg_path)]
    held, reasons, eligible = [], Counter(), defaultdict(lambda: {True: [], False: []})
    for i, truth in enumerate(gold):
        out = truth["rule_output"]
        if out["family"] != "perception":
            continue
        finding, label, cid = out["chexpert_column"], truth["answer"]["label"], out["case_id"]
        study = cp[cid]["study_id"]
        left, right = chex.loc[study], neg.loc[study]
        reason = None
        if known(left[finding], left["No Finding"]) != label or known(right[finding], right["No Finding"]) != label:
            reason = "labeler_disagreement_or_uncertainty"
        elif label and explicitly_conflicts(cases[cid]["report"], finding):
            reason = "positive_conflicts_with_explicit_report_language"
        if reason:
            reasons[reason] += 1
            held.append({"item_id": truth["item_id"], "task": out["task"], "reason": reason})
        else:
            eligible[finding][label].append(i)
    retain = {i for i, truth in enumerate(gold) if truth["rule_output"]["family"] != "perception"}
    counts = {}
    for finding, sides in eligible.items():
        n = min(len(sides[True]), len(sides[False]))
        counts[finding] = {"True": n, "False": n}
        for label in (True, False):
            ranked = sorted(sides[label], key=lambda i: hashlib.sha256(("v3mm-qc-20261003" + gold[i]["item_id"]).encode()).hexdigest())
            retain.update(ranked[:n])
            for i in ranked[n:]:
                reasons["rebalance_after_quality_holds"] += 1
                held.append({"item_id": gold[i]["item_id"], "task": gold[i]["rule_output"]["task"],
                             "reason": "rebalance_after_quality_holds"})
            for i in ranked[:n]:
                items[i]["metadata"]["tags"].append("qc:dual_labeler_consensus")
                for record in (gold[i], private[i]):
                    record["rule_output"]["sampling"]["selected"] = n
                    record["rule_output"]["sampling"]["weight"] = round(record["rule_output"]["sampling"]["pool"] / n, 4)
                    record["rule_output"]["perception_quality_gate"] = "dual_labeler_consensus_and_no_explicit_report_conflict"
    dest.mkdir(mode=0o700)
    for name, records in (("items", items), ("gold", gold), ("private", private)):
        with gzip.open(dest / f"{name}.jsonl.gz", "wt") as handle:
            for i, record in enumerate(records):
                if i in retain:
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        if name != "items":
            (dest / f"{name}.jsonl.gz").chmod(0o600)
    for name in ("cases", "cases_private"):
        shutil.copyfile(source / f"{name}.jsonl.gz", dest / f"{name}.jsonl.gz")
        (dest / f"{name}.jsonl.gz").chmod(0o600)
    manifest = copy.deepcopy(json.loads((source / "assembly_manifest.json").read_text()))
    manifest["total_items"] = len(retain)
    manifest["by_task"] = dict(sorted(Counter(gold[i]["rule_output"]["task"] for i in retain).items()))
    manifest["files_sha256"] = {name: sha(dest / f"{name}.jsonl.gz") for name in ("items", "gold", "private", "cases", "cases_private")}
    manifest["stats"]["perception"] = counts
    manifest["curation"] = {
        "script": str(Path(__file__).relative_to(ROOT)), "code_sha256": sha(Path(__file__)),
        "base_manifest": str((source / "assembly_manifest.json").relative_to(ROOT)),
        "base_manifest_sha256": sha(source / "assembly_manifest.json"),
        "negbio_sha256": sha(neg_path), "excluded": len(held), "reasons": dict(reasons),
        "policy": "hold_disagreement_and_explicit_report_conflicts_then_rebalance",
        "note": "Conservative automatic exclusions; no gold relabeling and no clinical truth guarantee.",
    }
    (dest / "assembly_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    hold_path = ROOT / "private/cxr-download-20261002/perception_quality_holds_20261003.json"
    hold_path.write_text(json.dumps(held, indent=1) + "\n")
    hold_path.chmod(0o600)
    print(json.dumps({"total_items": len(retain), "perception": counts, "excluded": len(held), "reasons": dict(reasons)}, indent=2))


if __name__ == "__main__":
    main()
