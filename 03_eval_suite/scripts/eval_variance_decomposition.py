"""Recompute the frozen reader/downstream decomposition on calibrated scales."""

import csv
import gzip
import json
import warnings

import numpy as np
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

import analyze_additional_docx_20261105 as prior
import matplotlib.pyplot as plt


TASKS = prior.CXR + prior.RISK
OUTPUT = prior.ROOT / "reports/eval_followup"
BASELINE = prior.OUT / "A2_variance_decomposition.csv"
SPACES = {
    "raw": "Raw probability",
    "logit": "Raw logit",
    "platt": "OOF Platt",
    "platt_ms": "OOF Platt (MS only)",
    "platt_cell": "OOF Platt (each cell)",
    "platt_logit": "OOF Platt logit",
}


def load_grid():
    reference = prior.read("runs/medical-specialist-eval-20261102-v1/reference/manifest.json")
    pins = reference["sources"]
    registry_path = "runs/mm-v3-formal-resume-20261007/selection_registry.json"
    registry = {
        row["item_id"]: row for row in prior.read(registry_path, pins[registry_path]["sha256"])
        if row["task"] in TASKS
    }
    gold_path = "staging/v3-mm-20261003/gold.jsonl.gz"
    with gzip.open(prior.source(gold_path, pins[gold_path]["sha256"]), "rt") as file:
        gold = {
            row["item_id"]: row["answer"]["label"]
            for row in map(json.loads, file) if row["item_id"] in registry
        }
    inventory = "runs/paper-scoring-sources-v1/source_inventory.csv"
    with prior.source(inventory, pins[inventory]["sha256"]).open() as file:
        predictions = {
            (row["reader"], row["model"]): prior.read(row["source_predictions"], row["sha256"])
            for row in csv.DictReader(file)
            if row["main_candidate"] == "True" and row["condition"] == "reading"
            and row["model"] in prior.DOWNSTREAM
        }
    assert set(predictions) == {(r, d) for r in prior.READERS for d in prior.DOWNSTREAM}
    return registry, gold, predictions


def patient_folds(registry):
    old = prior.read("runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json")
    known = {}
    for block in old:
        for cluster, fold in zip(block["cluster_sha256"], block["folds"]):
            assert known.setdefault(cluster, fold) == fold
    clusters = {row["cluster_id"] for row in registry.values()}
    existing = {cluster: known[prior.anonymous(cluster)] for cluster in clusters if prior.anonymous(cluster) in known}
    new = sorted(
        clusters - existing.keys(),
        key=lambda cluster: (prior.anonymous(["patient-fold", 20261012, cluster]), cluster),
    )
    return existing | {cluster: j % 5 for j, cluster in enumerate(new)}


def valid(prediction):
    if prediction is None or prediction.get("kind") != "noul":
        return False
    probability = prediction.get("probability")
    return type(probability) in (int, float) and 0 <= probability <= 1


def platt(logits, labels, folds):
    n, readers, downstream = logits.shape
    shared = np.full_like(logits, np.nan)
    per_cell = np.full_like(logits, np.nan)
    audit = []
    for fold in range(5):
        test = folds == fold
        train = ~test
        assert test.any() and np.unique(labels[train]).size == 2
        for j, model in enumerate(prior.DOWNSTREAM):
            train_scores = logits[train, :, j].reshape(-1, 1)
            train_labels = np.repeat(labels[train], readers)
            regression = LogisticRegression(C=1.0, max_iter=2000, tol=1e-10).fit(train_scores, train_labels)
            shared[test, :, j] = regression.decision_function(logits[test, :, j].reshape(-1, 1)).reshape(-1, readers)
            audit.append(dict(fold=fold, model=model, n_train=int(train.sum()), n_test=int(test.sum()),
                              intercept=float(regression.intercept_[0]), slope=float(regression.coef_[0, 0])))
            for i in range(readers):
                regression = LogisticRegression(C=1.0, max_iter=2000, tol=1e-10).fit(
                    logits[train, i, j, None], labels[train],
                )
                per_cell[test, i, j] = regression.decision_function(logits[test, i, j, None])
    assert shared.shape == (n, readers, downstream) and np.isfinite(shared).all() and np.isfinite(per_cell).all()
    return shared, per_cell, audit


def plot(rows):
    primary = ("raw", "logit", "platt")
    markers = ("o", "^", "s")
    colors = ("#808792", "#335b93", "#a34323")
    index = {(row["task"], row["space"]): row for row in rows if row["grid"] == "4x3"}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), sharey=True, layout="constrained")
    for ax, name, quantity in zip(
        axes, ("Reader share", "Downstream share"),
        ("recordwise_reader_share", "recordwise_downstream_share"),
    ):
        for j, space in enumerate(primary):
            subset = [index[task, space] for task in TASKS]
            point = np.array([row[quantity] for row in subset]) * 100
            lower = np.array([row[quantity + "_lo"] for row in subset]) * 100
            upper = np.array([row[quantity + "_hi"] for row in subset]) * 100
            position = np.arange(len(TASKS)) + (j - 1) * 0.22
            ax.hlines(position, lower, upper, color=colors[j], linewidth=1.25)
            ax.scatter(point, position, marker=markers[j], color=colors[j], s=24, label=SPACES[space])
        ax.set(xlim=(-2, 102), xlabel="Share of within-record variation (%)", title=name)
        ax.axhline(7.5, color="#aeb5bd", linewidth=0.8)
        ax.grid(axis="x", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.arange(len(TASKS)), prior.LABELS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(OUTPUT / "A2_module_scales.pdf")
    fig.savefig(OUTPUT / "A2_module_scales.png", dpi=180)
    plt.close(fig)


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    registry, gold, predictions = load_grid()
    folds = patient_folds(registry)
    with BASELINE.open() as file:
        baseline = {(row["task"], row["grid"]): row for row in csv.DictReader(file)}
    rows, fit_audit = [], []
    for task in TASKS:
        ids = sorted(item for item, row in registry.items() if row["task"] == task
                     and all(valid(result.get(item)) for result in predictions.values()))
        clusters = [registry[item]["cluster_id"] for item in ids]
        labels = np.array([gold[item] for item in ids])
        p = np.array([[[predictions[r, d][item]["probability"] for d in prior.DOWNSTREAM]
                       for r in prior.READERS] for item in ids])
        assert ((0 < p) & (p < 1)).all(), f"{task}: logit requires open-interval probabilities"
        z = logit(p)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            shared, cell, audit = platt(z, labels, np.array([folds[cluster] for cluster in clusters]))
        fit_audit.extend(dict(task=task, **row) for row in audit)
        ms_only = p.copy()
        ms_index = prior.DOWNSTREAM.index("Microsoft decision-1")
        ms_only[:, :, ms_index] = expit(shared[:, :, ms_index])
        spaces = dict(raw=p, logit=z, platt=expit(shared), platt_ms=ms_only,
                      platt_cell=expit(cell), platt_logit=shared)
        weights = prior.weights(clusters, "a2:" + task)
        for grid, indices in (("4x3", slice(None)), ("4x2_audited", slice(1, None))):
            raw = prior.decompose(p[:, :, indices], weights)
            source = baseline[task, grid]
            assert len(ids) == int(source["n"])
            for key, estimates in raw.items():
                assert np.isclose(estimates[0], float(source[key]), atol=1e-12, rtol=1e-9), (task, grid, key)
            if grid == "4x2_audited":
                # Refit each downstream map only depends on that downstream's four readers.
                space_items = ((space, spaces[space]) for space in ("raw", "logit", "platt"))
            else:
                space_items = spaces.items()
            for space, values in space_items:
                decomposition = raw if space == "raw" else prior.decompose(values[:, :, indices], weights)
                row = dict(task=task, grid=grid, space=space, n=len(ids), patients=len(set(clusters)),
                           positives=int(labels.sum()))
                for key, estimates in decomposition.items():
                    prior.metric(row, key, estimates)
                for module in ("reader", "downstream", "interaction"):
                    key = f"recordwise_{module}_share"
                    prior.metric(row, key + "_delta_vs_raw", decomposition[key] - raw[key])
                rows.append(row)
        print(task, len(ids), flush=True)
    assert len(rows) == 108 and sum(row["n"] for row in rows if row["grid"] == "4x3" and row["space"] == "raw") == 6663
    save_csv(OUTPUT / "A2_module_decomposition.csv", rows)
    save_csv(OUTPUT / "A2_platt_fits.csv", fit_audit)
    plot(rows)
    prior.PINS[str(BASELINE.relative_to(prior.ROOT))] = {"sha256": prior.digest(BASELINE), "bytes": BASELINE.stat().st_size}
    (OUTPUT / "A2_verification.json").write_text(json.dumps({
        "sources": prior.PINS,
        "historical_raw_rows_reproduced": 24,
        "grid_records": 6663,
        "outputs_per_grid_record": 12,
        "bootstrap_replicates": prior.B,
        "bootstrap_conditions_on_fitted_oof_maps": True,
        "exact_logit_without_clipping": True,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
