"""Score paired outcomes and timing on the 12 frozen binary tasks."""
import argparse
from collections import Counter, defaultdict
import gzip
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from run import MODELS, ROOT, SOURCE, WORK, cohort, existing, select


ARMS = ("single_forward", "json")


def read_replies(model, rows, shards, smoke):
    records = {}
    root = WORK / ("smoke" if smoke else "results") / model
    for shard in range(shards):
        stem = root / f"shard-{shard:02d}"
        state = json.loads(stem.with_suffix(".status.json").read_text())
        expected = {
            row["item_id"]: (row["task"], row["input_sha256"])
            for row in select(rows, smoke, shard, shards)
        }
        assert state["state"] == "complete" and state["selected"] == state["completed"] == len(expected), state
        with stem.with_suffix(".jsonl").open() as replies:
            lines = [json.loads(line) for line in replies]
        assert len(lines) == len(expected)
        for row in lines:
            assert row["item_id"] not in records
            assert (row["task"], row["input_sha256"]) == expected.pop(row["item_id"])
            assert row["image_sha256"] and row["single_forward"]["status"] == "valid"
            assert row["single_forward"]["generated_tokens"] == 1
            assert row["single_forward"]["image_tokens"] == row["json"]["image_tokens"]
            records[row["item_id"]] = row
        assert not expected
    return records


def summarize(rows, arm):
    result = {}
    for key in ("seconds", "model_seconds", "input_tokens", "image_tokens", "generated_tokens", "returned_text_tokens"):
        values = [row[arm][key] for row in rows]
        q25, median, q75, p95 = np.percentile(values, [25, 50, 75, 95])
        result.update({key + "_mean": np.mean(values), key + "_median": median, key + "_iqr": q75 - q25,
                       key + "_q25": q25, key + "_q75": q75, key + "_p95": p95})
    return result


def interval(y, probabilities, patients, replicates, rng):
    _, index = np.unique(patients, return_inverse=True)
    group_count = index.max() + 1
    binary, structured = probabilities.T
    errors = (binary - y) ** 2 - (structured - y) ** 2
    aucs, briers = [], []
    for _ in range(replicates):
        sample = rng.integers(group_count, size=group_count)
        weights = np.bincount(sample, minlength=group_count)[index]
        if weights[y == 0].sum() == 0 or weights[y == 1].sum() == 0:
            continue
        aucs.append(roc_auc_score(y, binary, sample_weight=weights) -
                    roc_auc_score(y, structured, sample_weight=weights))
        briers.append(np.average(errors, weights=weights))
    assert aucs
    return {
        **dict(zip(("delta_auroc_lo", "delta_auroc_hi"), np.quantile(aucs, [0.025, 0.975]))),
        **dict(zip(("delta_brier_lo", "delta_brier_hi"), np.quantile(briers, [0.025, 0.975]))),
        "bootstrap_valid_replicates": len(aucs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--check-smoke", action="store_true")
    args = parser.parse_args()

    rows, source_hash = cohort()
    replies = {model: read_replies(model, rows, args.shards, args.check_smoke) for model in MODELS}
    first, second = replies.values()
    assert first.keys() == second.keys()
    assert all(first[key]["image_sha256"] == second[key]["image_sha256"] for key in first)
    if args.check_smoke:
        assert len(first) == 12
        print({"smoke_pairs_per_model": len(first), "statuses": {
            model: {arm: dict(Counter(row[arm]["status"] for row in records.values())) for arm in ARMS}
            for model, records in replies.items()
        }})
        return

    keys = set(first)
    source_manifest = json.loads((SOURCE / "manifest.json").read_text())
    registry = ROOT / "runs/mm-v3-formal-resume-20261007/selection_registry.json"
    gold_path = ROOT / "staging/v3-mm-20261003/gold.jsonl.gz"
    assert existing.sha(registry) == source_manifest["source_pins"][str(registry.relative_to(ROOT))]
    patients = {row["item_id"]: row["cluster_id"] for row in json.loads(registry.read_text()) if row["item_id"] in keys}
    gold = {}
    with gzip.open(gold_path, "rt") as source:
        for line in source:
            row = json.loads(line)
            if row["item_id"] in keys:
                assert isinstance(row["answer"]["label"], bool)
                gold[row["item_id"]] = int(row["answer"]["label"])
    assert gold.keys() == patients.keys() == keys

    perf_rows, timings, coverage = [], [], []
    rng = np.random.default_rng(20261120)
    for model, records in replies.items():
        by_task = defaultdict(list)
        for row in records.values():
            by_task[row["task"]].append(row)
        timings.extend({"model": model, "task": "all", "arm": arm, "attempted": len(records),
                        **summarize(list(records.values()), arm)} for arm in ARMS)
        for task, task_rows in sorted(by_task.items()):
            task_rows.sort(key=lambda row: row["item_id"])
            paired = [row for row in task_rows if all(row[arm]["status"] == "valid" for arm in ARMS)]
            if paired:
                y = np.array([gold[row["item_id"]] for row in paired])
                patient_ids = [patients[row["item_id"]] for row in paired]
                probabilities = np.array([[row[arm]["probability"] for arm in ARMS] for row in paired])
                assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
                if np.unique(y).size == 2:
                    auc = [roc_auc_score(y, column) for column in probabilities.T]
                    brier = ((probabilities - y[:, None]) ** 2).mean(axis=0)
                    perf_rows.append({
                        "model": model, "task": task, "paired": len(paired), "positives": y.sum(),
                        "patients": len(set(patient_ids)),
                        "single_forward_auroc": auc[0], "json_auroc": auc[1], "delta_auroc": auc[0] - auc[1],
                        "single_forward_brier": brier[0], "json_brier": brier[1], "delta_brier": brier[0] - brier[1],
                        **interval(y, probabilities, patient_ids, args.replicates, rng),
                    })
            for arm in ARMS:
                status = Counter(row[arm]["status"] for row in task_rows)
                coverage.append({"model": model, "task": task, "arm": arm, "attempted": len(task_rows),
                                 "valid": status["valid"], "invalid": status["invalid_output"], "paired": len(paired)})
                timings.append({"model": model, "task": task, "arm": arm, "attempted": len(task_rows),
                                **summarize(task_rows, arm)})

    out = WORK / "summary"
    out.mkdir(exist_ok=True)
    import csv
    for name, results in (("paired_metrics.csv", perf_rows), ("timing_tokens.csv", timings), ("coverage.csv", coverage)):
        with (out / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    existing.save(out / "scoring_manifest.json", {
        "input_sha256": source_hash, "selection_registry_sha256": existing.sha(registry),
        "gold_sha256": existing.sha(gold_path), "models": list(MODELS), "requests_per_model": len(keys),
        "bootstrap_seed": 20261120, "bootstrap_replicates": args.replicates, "bootstrap_cluster": "patient",
        "delta": "single_forward minus json", "results": len(perf_rows),
    })
    print({"models": list(MODELS), "paired_metrics": len(perf_rows), "results": str(out)})


if __name__ == "__main__":
    main()
