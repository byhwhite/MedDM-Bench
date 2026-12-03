"""Run and score a preselected Qwen B1 subset on a local H20."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
B1 = Path(__file__).resolve().parent
OUTPUT = B1 / "local_subset"
MODEL = "Qwen2.5-VL-7B-Instruct"
ARMS = ("single_forward", "json")
SEED = 20261120
REPLICATES = 2000
sys.path.insert(0, str(B1))

import run
import score


def choose_subset():
    rows, source_hash = run.cohort()
    keys = {row["item_id"] for row in rows}
    registry = ROOT / "runs/mm-v3-formal-resume-20261007/selection_registry.json"
    gold_path = ROOT / "staging/v3-mm-20261003/gold.jsonl.gz"
    source_manifest = json.loads((run.SOURCE / "manifest.json").read_text())
    assert run.existing.sha(registry) == source_manifest["source_pins"][str(registry.relative_to(ROOT))]
    patients = {row["item_id"]: row["cluster_id"] for row in json.loads(registry.read_text())
                if row["item_id"] in keys}
    with gzip.open(gold_path, "rt") as stream:
        gold = {}
        for result in map(json.loads, stream):
            if result["item_id"] in keys:
                assert isinstance(result["answer"]["label"], bool)
                gold[result["item_id"]] = int(result["answer"]["label"])
    assert patients.keys() == gold.keys() == keys

    bins = defaultdict(list)
    for row in rows:
        bins[row["task"], gold[row["item_id"]]].append(row)
    selected = []
    for task in sorted({row["task"] for row in rows}):
        seen = set()
        for label in (0, 1):
            ordered = sorted(
                bins[task, label],
                key=lambda row: hashlib.sha256(f"{SEED}:{task}:{row['item_id']}".encode()).digest(),
            )
            n = 0
            for row in ordered:
                patient = patients[row["item_id"]]
                if patient in seen:
                    continue
                selected.append(row)
                seen.add(patient)
                n += 1
                if n == 16:
                    break
            assert n == 16, (task, label, n)
        assert len(seen) == 32
    assert len(selected) == 384
    return selected, source_hash, gold, patients


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    rows, source_hash, gold, patients = choose_subset()
    OUTPUT.mkdir(exist_ok=True)
    manifest = {
        "model": MODEL,
        "frozen_input_sha256": source_hash,
        "selection_seed": SEED,
        "per_binary_class_per_task": 16,
        "selection_order": "item-ID hash, label 0 then 1, unique patient per task",
        "item_ids": [row["item_id"] for row in rows],
        "code_sha256": {path.name: run.existing.sha(path) for path in
                        [B1 / "run.py", B1 / "score.py", Path(__file__).resolve()]},
        "bootstrap_replicates": REPLICATES,
    }
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        run.existing.save(manifest_path, manifest)

    run.WORK = OUTPUT
    run.cohort = lambda: (rows, source_hash)
    run.worker(SimpleNamespace(smoke=False, model=MODEL, checkpoint=args.checkpoint, shard=0, shards=1))

    score.WORK = OUTPUT
    records = score.read_replies(MODEL, rows, 1, False)
    observed = list(records.values())
    by_task = defaultdict(list)
    for row in observed:
        by_task[row["task"]].append(row)
    timings = [{"model": MODEL, "task": "all", "arm": arm, "attempted": len(observed),
                **score.summarize(observed, arm)} for arm in ARMS]
    metrics = []
    coverage = []
    rng = np.random.default_rng(SEED)
    for task, replies in sorted(by_task.items()):
        paired = [row for row in replies if all(row[arm]["status"] == "valid" for arm in ARMS)]
        y = np.array([gold[row["item_id"]] for row in paired])
        patient_ids = [patients[row["item_id"]] for row in paired]
        assert len(y) == len(set(patient_ids)) and np.unique(y).size == 2, task
        probabilities = np.array([[row[arm]["probability"] for arm in ARMS] for row in paired])
        auc = [roc_auc_score(y, column) for column in probabilities.T]
        brier = ((probabilities - y[:, None]) ** 2).mean(axis=0)
        metrics.append({
            "model": MODEL, "task": task, "paired": len(paired), "positives": y.sum(),
            "patients": len(set(patient_ids)),
            "single_forward_auroc": auc[0], "json_auroc": auc[1], "delta_auroc": auc[0] - auc[1],
            "single_forward_brier": brier[0], "json_brier": brier[1], "delta_brier": brier[0] - brier[1],
            **score.interval(y, probabilities, patient_ids, REPLICATES, rng),
        })
        for arm in ARMS:
            valid = sum(row[arm]["status"] == "valid" for row in replies)
            coverage.append({"model": MODEL, "task": task, "arm": arm, "attempted": len(replies),
                             "valid": valid, "invalid": len(replies) - valid, "paired": len(paired)})
            timings.append({"model": MODEL, "task": task, "arm": arm, "attempted": len(replies),
                            **score.summarize(replies, arm)})
    write_csv(OUTPUT / "paired_metrics.csv", metrics)
    write_csv(OUTPUT / "timing_tokens.csv", timings)
    write_csv(OUTPUT / "coverage.csv", coverage)
    print(f"Completed {len(records)} local pairs and {len(metrics)} task summaries in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
