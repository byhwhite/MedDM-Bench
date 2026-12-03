"""Evaluate reliability and calibration coefficients on frozen OOF supports."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit, logit


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/eval_followup"
RISK_OOF = ROOT / "runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json"
CXR_OOF = ROOT / "reports/additional_analysis_20261105/A1_oof_predictions.hashed.jsonl.gz"
TASK_NAMES = {
    "ed_critical": "ED criticality",
    "ed_return_72h": "72-hour ED return",
    "inp_death": "In-hospital death",
    "inp_icu_after_24h": "ICU admission after 24 hours",
    "cxr_atelectasis": "Atelectasis",
    "cxr_cardiomegaly": "Cardiomegaly",
    "cxr_consolidation": "Consolidation",
    "cxr_edema": "Edema",
    "cxr_lung_opacity": "Lung opacity",
    "cxr_pleural_effusion": "Pleural effusion",
    "cxr_pneumothorax": "Pneumothorax",
    "cxr_support_devices": "Support devices",
}
MODELS = ("JEV-1.14", "JEV", "Microsoft decision-1", "GPT", "Gemini", "GLM", "DeepSeek")
METHOD_COLORS = {"raw": "#306392", "oof_platt": "#a94b31"}
EPSILON = 1e-6
BIN_EDGES = np.arange(11) / 10


def load_predictions():
    groups = {}
    identities = {}
    for task_data in json.loads(RISK_OOF.read_text()):
        task = task_data["task"]
        for model, predictions in task_data["models"].items():
            key = ("text", task, model)
            y = task_data["y"]
            groups[key] = [
                (item, cluster, fold, label, raw, platt)
                for item, cluster, fold, label, raw, platt in zip(
                    task_data["item_sha256"], task_data["cluster_sha256"],
                    task_data["folds"], y, predictions["raw"], predictions["platt"],
                    strict=True,
                )
            ]
    cxr = defaultdict(list)
    with gzip.open(CXR_OOF, "rt") as source:
        for line in source:
            row = json.loads(line)
            cxr["text_image", row["task"], row["model"]].append(
                (row["item_sha256"], row["cluster_sha256"], row["fold"],
                 row["y"], row["raw"], row["platt"])
            )
    groups.update(cxr)
    supports = {}
    for (condition, task, model), rows in groups.items():
        support = [row[:4] for row in rows]
        assert len(support) == len({row[0] for row in support})
        assert supports.setdefault((condition, task), support) == support
        for _, cluster, fold, _ in support:
            assert identities.setdefault(cluster, fold) == fold
    assert len(groups) == 68
    assert sum(len(rows) for (condition, _), rows in supports.items() if condition == "text") == 4733
    assert sum(len(rows) for (condition, _), rows in supports.items() if condition == "text_image") == 1868
    return groups


def calibration_coefficients(y, scores, clusters):
    offset = brentq(lambda alpha: (expit(alpha + scores) - y).sum(), -100, 100)
    if np.ptp(scores) == 0:
        return {"calibration_in_the_large": offset, "coefficient_status": "constant_score"}
    positive, negative = scores[y == 1], scores[y == 0]
    if positive.min() >= negative.max() or negative.min() >= positive.max():
        return {"calibration_in_the_large": offset, "coefficient_status": "separated"}

    design = np.column_stack((np.ones(len(scores)), scores))

    def hessian(params):
        probability = expit(design @ params)
        return design.T @ ((probability * (1 - probability))[:, None] * design)

    def score(params):
        return design.T @ (expit(design @ params) - y)

    prevalence = y.mean()
    solution = root(score, [logit(prevalence), 0.0], jac=hessian, options={"xtol": 1e-11})
    assert np.linalg.norm(score(solution.x), np.inf) < 1e-7, solution.message
    fitted = expit(design @ solution.x)
    patient_scores = np.zeros((clusters.max() + 1, 2))
    np.add.at(patient_scores, clusters, (y - fitted)[:, None] * design)
    bread = np.linalg.inv(hessian(solution.x))
    correction = len(patient_scores) / (len(patient_scores) - 1) * (len(y) - 1) / (len(y) - 2)
    covariance = correction * bread @ (patient_scores.T @ patient_scores) @ bread
    interval = 1.959963984540054 * np.sqrt(np.diag(covariance))
    intercept, slope = solution.x
    return {
        "calibration_in_the_large": offset, "coefficient_status": "defined",
        "intercept": intercept, "intercept_lower": intercept - interval[0], "intercept_upper": intercept + interval[0],
        "slope": slope, "slope_lower": slope - interval[1], "slope_upper": slope + interval[1],
    }


def evaluate(groups):
    metrics, bins = [], []
    for (condition, task, model), rows in groups.items():
        _, cluster, _, labels, raw, platt = zip(*rows, strict=True)
        y = np.asarray(labels)
        cluster_n = np.unique(cluster, return_inverse=True)[1]
        assert set(y) == {0, 1}
        for method, values in (("raw", raw), ("oof_platt", platt)):
            p = np.asarray(values)
            assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
            logit_p = logit(np.clip(p, EPSILON, 1 - EPSILON))
            index = np.minimum(np.searchsorted(BIN_EDGES, p, side="right") - 1, 9)
            key = dict(condition=condition, task=task, model=model, method=method)
            ece = 0
            for i, (left, right) in enumerate(zip(BIN_EDGES[:-1], BIN_EDGES[1:], strict=True)):
                member = index == i
                n = int(member.sum())
                row = dict(**key, bin_lower=left, bin_upper=right, n=n)
                if n:
                    observed, predicted = y[member].mean(), p[member].mean()
                    row.update(positive=int(y[member].sum()), observed_rate=observed, mean_probability=predicted)
                    ece += n * abs(observed - predicted) / len(y)
                bins.append(row)
            metrics.append(dict(
                **key, n=len(y), patients=int(cluster_n.max() + 1), positives=int(y.sum()),
                prevalence=y.mean(), unique_probabilities=len(np.unique(p)),
                logit_clipped_low=int((p < EPSILON).sum()), logit_clipped_high=int((p > 1 - EPSILON).sum()),
                brier=float(np.mean((y - p) ** 2)), ece10=ece,
                **calibration_coefficients(y, logit_p, cluster_n),
            ))
    assert len(metrics) == 136 and len(bins) == 1360
    return metrics, bins


def save_csv(path, rows):
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot_reliability(metrics, bins, condition, path):
    with PdfPages(path) as pdf:
        for task, title in TASK_NAMES.items():
            panel = [row for row in metrics if row["task"] == task and row["condition"] == condition]
            if not panel:
                continue
            plot_models = [model for model in MODELS if any(row["model"] == model for row in panel)]
            fig, axes = plt.subplots(2, 4, figsize=(11.0, 6.6), sharex=True, sharey=True)
            for ax, model in zip(axes.flat, plot_models):
                ax.plot((0, 1), (0, 1), "--", color="#a4a4a4", linewidth=0.9)
                for method, color in METHOD_COLORS.items():
                    nonempty = [
                        row for row in bins if row["condition"] == condition and row["task"] == task
                        and row["model"] == model and row["method"] == method and row["n"]
                    ]
                    x = [row["mean_probability"] for row in nonempty]
                    y = [row["observed_rate"] for row in nonempty]
                    ax.plot(x, y, color=color, linewidth=1.2, label={"raw": "Raw", "oof_platt": "OOF Platt"}[method])
                    ax.scatter(x, y, s=[16 + 95 * row["n"] / panel[0]["n"] for row in nonempty],
                               color=color, alpha=0.84, edgecolor="white", linewidth=0.4, zorder=3)
                ax.set_title({"GPT": "GPT-6.1-sol", "JEV": "JEV-1.13"}.get(model, model), fontsize=10)
                ax.set_aspect("equal")
                ax.set(xlim=(-0.04, 1.04), ylim=(-0.04, 1.04),
                       xticks=(0, 0.5, 1), yticks=(0, 0.5, 1))
                ax.grid(alpha=0.17)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelbottom=True)
            for ax in list(axes.flat)[len(plot_models):]:
                ax.set_visible(False)
            fig.suptitle(f'{title}  |  {panel[0]["n"]:,} records, {panel[0]["positives"]:,} positives', fontsize=15)
            fig.supxlabel("Mean predicted probability", y=0.045)
            fig.supylabel("Observed positive fraction", x=0.025)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.94, 0.036), frameon=False, ncol=2)
            fig.subplots_adjust(left=0.08, right=0.96, bottom=0.11, top=0.89, wspace=0.3, hspace=0.29)
            pdf.savefig(fig)
            plt.close(fig)


def main():
    metrics, bins = evaluate(load_predictions())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUTPUT / "A1_calibration_coefficients.csv", metrics)
    save_csv(OUTPUT / "A1_reliability_bins.csv", bins)
    plot_reliability(metrics, bins, "text", OUTPUT / "A1_reliability_risk.pdf")
    plot_reliability(metrics, bins, "text_image", OUTPUT / "A1_reliability_cxr.pdf")


if __name__ == "__main__":
    main()
