"""Pure-array, fixed-protocol binary risk calibration and sensitivity analysis.

No loader, command-line runner, filesystem writes, or data discovery lives here.
``crossfit`` returns numpy arrays plus aggregate fold audit; ``analyze_task``
returns JSON-ready rows and model -> {raw, platt, isotonic, prior_train} lists.
Every prediction uses the caller's common support, order, and five-fold cluster
assignment. No method selection or cross-task model averaging is performed.

Bootstrap intervals condition on the already fitted out-of-fold probabilities:
only cluster-evaluation uncertainty is estimated, NOT full-pipeline/training
uncertainty. Sensitivity rows assume label shift (stable P(x | y)); their target
prevalences are scenarios, not estimates of deployment prevalence.
"""
from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping

# Explicit trusted dependency directory; -I -S avoids CWD/PYTHONPATH and .pth.
TRUSTED_SITE = "/usr/local/conda/lib/python3.10/site-packages"
if TRUSTED_SITE not in sys.path:
    sys.path.insert(0, TRUSTED_SITE)

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

METHODS = ("raw", "platt", "isotonic")
METRICS = (
    "binary_brier", "event_ece_10bins", "logloss", "accuracy",
    "sensitivity", "specificity", "ppv", "npv", "predicted_positive_rate",
)
PREVALENCE_GRID = (0.01, 0.05, 0.10, 0.20, 0.50)
PLATT_LOGIT_CLIP = 1e-6
LOGLOSS_CLIP = 1e-15
BOOTSTRAP_BATCH = 25
# Per-class sufficient statistics: count, Brier sum, logloss sum,
# predicted-positive count, and ten bin sums of (p - y).
_CLASS_FEATURES = 14
_FEATURES = 2 * _CLASS_FEATURES


def _vector(values, name, *, numeric=False):
    array = np.asarray(values, dtype=float if numeric else None)
    if array.ndim != 1 or not array.size:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    if numeric and not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _identifiers(values, name):
    array = _vector(values, name)
    # Normalize before np.unique: cluster sampling order is lexicographic over
    # string identifiers, including when the caller supplies numeric IDs.
    if any(value is None or (isinstance(value, (float, np.floating))
                             and not np.isfinite(value)) for value in array):
        raise ValueError(f"{name} contains a missing or nonfinite identifier")
    strings = array.astype(str)
    if np.any(strings == ""):
        raise ValueError(f"{name} contains an empty identifier")
    return strings


def _support(y, clusters, folds):
    labels = _vector(y, "y", numeric=True)
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y must contain only binary labels 0 and 1")
    cluster_ids = _identifiers(clusters, "clusters")
    fold_ids = _identifiers(folds, "folds")
    if not (len(labels) == len(cluster_ids) == len(fold_ids)):
        raise ValueError("y, clusters, and folds must have equal lengths")
    unique_clusters, first, inverse = np.unique(
        cluster_ids, return_index=True, return_inverse=True,
    )
    if not np.all(fold_ids == fold_ids[first][inverse]):
        raise ValueError("cluster leakage: a cluster spans multiple folds")
    if len(np.unique(fold_ids)) != 5:
        raise ValueError("exactly five nonempty folds are required")
    return labels.astype(np.int8), cluster_ids, fold_ids, inverse, len(unique_clusters)


def _probabilities(p, n):
    probabilities = _vector(p, "p", numeric=True)
    if len(probabilities) != n:
        raise ValueError("p must have the same length as y")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    return probabilities


def crossfit(y, p, clusters, folds):
    """Return ({raw, platt, isotonic: ndarray}, aggregate_audit).

    The supplied five-fold assignment is used unchanged. A cluster cannot cross
    folds; every training split must have both classes; each item receives
    exactly one out-of-fold prediction from each calibrator. Fit errors and
    convergence warnings propagate as errors, with no fallback predictions.
    Audit contains only fold-level counts/priors, never cluster IDs or item data.
    """
    labels, cluster_ids, fold_ids, _, cluster_count = _support(y, clusters, folds)
    probabilities = _probabilities(p, len(labels))
    clipped = np.clip(probabilities, PLATT_LOGIT_CLIP, 1 - PLATT_LOGIT_CLIP)
    logits = (np.log(clipped) - np.log1p(-clipped)).reshape(-1, 1)
    predictions = {
        "raw": probabilities.copy(),
        "platt": np.full(len(labels), np.nan),
        "isotonic": np.full(len(labels), np.nan),
    }
    oof_count = np.zeros(len(labels), dtype=np.int8)
    fold_audit = []
    for fold in np.unique(fold_ids):
        test = fold_ids == fold
        train = ~test
        train_positive = int(labels[train].sum())
        train_n = int(train.sum())
        if train_positive == 0 or train_positive == train_n:
            raise ValueError(f"fold {fold}: training split must contain both classes")
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            platt = LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=2000, tol=1e-10,
            ).fit(logits[train], labels[train])
        isotonic = IsotonicRegression(
            increasing=True, out_of_bounds="clip",
        ).fit(probabilities[train], labels[train])
        predictions["platt"][test] = platt.predict_proba(logits[test])[:, 1]
        predictions["isotonic"][test] = isotonic.predict(probabilities[test])
        oof_count[test] += 1
        test_n = int(test.sum())
        test_positive = int(labels[test].sum())
        fold_audit.append({
            "fold": str(fold),
            "train_n": train_n,
            "train_clusters": int(len(np.unique(cluster_ids[train]))),
            "train_positive": train_positive,
            "train_negative": train_n - train_positive,
            "train_prior": train_positive / train_n,
            "test_n": test_n,
            "test_clusters": int(len(np.unique(cluster_ids[test]))),
            "test_positive": test_positive,
            "test_negative": test_n - test_positive,
        })
    if not np.all(oof_count == 1):
        raise RuntimeError("each item must receive exactly one OOF prediction")
    for method in METHODS:
        if not np.isfinite(predictions[method]).all():
            raise RuntimeError(f"nonfinite {method} OOF probabilities")
        if np.any((predictions[method] < 0) | (predictions[method] > 1)):
            raise RuntimeError(f"out-of-range {method} OOF probabilities")
    return predictions, {
        "n": len(labels), "cluster_count": cluster_count, "fold_count": 5,
        "oof_n": int((oof_count == 1).sum()), "all_items_once": True,
        "folds": fold_audit,
        "calibrators": {
            "platt": {"input": "logit(p)", "logit_clip": PLATT_LOGIT_CLIP,
                      "C": 1.0, "solver": "lbfgs", "max_iter": 2000,
                      "tol": 1e-10, "tuned": False},
            "isotonic": {"increasing": True, "out_of_bounds": "clip",
                         "tuned": False},
        },
    }


def prior_adjust(q, train_prior, target_prevalence):
    """Label-shift odds correction using fold TRAINING priors only.

    Exact endpoints q=0/1 remain 0/1. No evaluation labels are accepted here.
    Both the target prevalence and every supplied training prior must be in
    (0, 1); no calibration or label-based fallback is performed.
    """
    probabilities = _vector(q, "q", numeric=True)
    _probabilities(probabilities, len(probabilities))
    priors = np.asarray(train_prior, dtype=float)
    if priors.ndim == 0:
        priors = np.full(len(probabilities), float(priors))
    if priors.shape != probabilities.shape or not np.isfinite(priors).all():
        raise ValueError("train_prior must be finite and scalar or aligned with q")
    if np.any((priors <= 0) | (priors >= 1)):
        raise ValueError("train_prior must be strictly between 0 and 1")
    pi = float(target_prevalence)
    if not np.isfinite(pi) or not 0 < pi < 1:
        raise ValueError("target_prevalence must be strictly between 0 and 1")
    adjusted = probabilities.copy()
    # Preserve an exactly neutral correction, including probabilities on ECE
    # bin boundaries: logit/expit roundoff must not move them to another bin.
    inside = (probabilities > 0) & (probabilities < 1) & (priors != pi)
    q_inside = probabilities[inside]
    prior_inside = priors[inside]
    adjusted[inside] = expit(
        np.log(q_inside) - np.log1p(-q_inside)
        + np.log(pi) - np.log1p(-pi)
        - np.log(prior_inside) + np.log1p(-prior_inside)
    )
    return adjusted


def _cluster_statistics(y, p, inverse, cluster_count):
    statistics = np.zeros((cluster_count, 2, _CLASS_FEATURES), dtype=float)
    clipped = np.clip(p, LOGLOSS_CLIP, 1 - LOGLOSS_CLIP)
    loss = np.where(y == 1, -np.log(clipped), -np.log1p(-clipped))
    # j/10 edges exactly implement [j/10, (j+1)/10), with 1 in bin 9.
    bins = np.minimum(np.searchsorted(np.arange(11) / 10, p, side="right") - 1, 9)
    for label in (0, 1):
        mask = y == label
        groups = inverse[mask]
        for feature, weights in enumerate((
            np.ones(mask.sum()), (p[mask] - label) ** 2,
            loss[mask], (p[mask] >= 0.5).astype(float),
        )):
            statistics[:, label, feature] = np.bincount(
                groups, weights=weights, minlength=cluster_count,
            )
        statistics[:, label, 4:] = np.bincount(
            groups * 10 + bins[mask], weights=p[mask] - label,
            minlength=cluster_count * 10,
        ).reshape(cluster_count, 10)
    return statistics.reshape(cluster_count, _FEATURES)


def _ratio(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan),
                     where=denominator > 0)


def _metrics_from_statistics(statistics, target_prevalence=None):
    """Vectorized metric evaluation from class-specific cluster sums."""
    stats = np.asarray(statistics, dtype=float).reshape(-1, 2, _CLASS_FEATURES)
    valid_target_mix = np.all(stats[:, :, 0] > 0, axis=1)
    if target_prevalence is not None:
        # Recompute class weights for EACH resample, not once on the original
        # sample. Missing either class makes the entire target-mix row undefined.
        counts = stats[:, :, 0]
        weights = _ratio(np.array([1 - target_prevalence, target_prevalence]), counts)
        stats = stats * weights[:, :, None]
    negative, positive = stats[:, 0], stats[:, 1]
    n0, n1 = negative[:, 0], positive[:, 0]
    total = n0 + n1
    fp, tp = negative[:, 3], positive[:, 3]
    tn, fn = n0 - fp, n1 - tp
    result = np.column_stack((
        _ratio(negative[:, 1] + positive[:, 1], total),
        _ratio(np.abs(negative[:, 4:] + positive[:, 4:]).sum(axis=1), total),
        _ratio(negative[:, 2] + positive[:, 2], total),
        _ratio(tp + tn, total),
        _ratio(tp, tp + fn),
        _ratio(tn, tn + fp),
        _ratio(tp, tp + fp),
        _ratio(tn, tn + fn),
        _ratio(tp + fp, total),
    ))
    if target_prevalence is not None:
        result[~valid_target_mix] = np.nan
    return result


def _scenario_metrics(aggregates):
    # Variant 0 is unadjusted; variants 1..5 are prior-corrected for the grid.
    variants = aggregates.reshape(-1, 1 + len(PREVALENCE_GRID), _FEATURES)
    out = np.empty((1 + 2 * len(PREVALENCE_GRID), len(variants), len(METRICS)))
    out[0] = _metrics_from_statistics(variants[:, 0])
    for index, pi in enumerate(PREVALENCE_GRID):
        out[1 + 2 * index] = _metrics_from_statistics(variants[:, 0], pi)
        out[2 + 2 * index] = _metrics_from_statistics(variants[:, index + 1], pi)
    return out


def _cluster_draw_batches(cluster_count, seed, replicates):
    # Replay this identical draw stream for every model/method/scenario. This
    # bounds draw memory at 25 x C while retaining exact paired comparisons.
    rng = np.random.default_rng(seed)
    probabilities = np.full(cluster_count, 1 / cluster_count)
    for start in range(0, replicates, BOOTSTRAP_BATCH):
        size = min(BOOTSTRAP_BATCH, replicates - start)
        yield start, rng.multinomial(cluster_count, probabilities, size=size)


def _evaluate(y, p, prior_train, inverse, cluster_count, seed, replicates):
    variants = [p] + [prior_adjust(p, prior_train, pi) for pi in PREVALENCE_GRID]
    feature_matrix = np.concatenate([
        _cluster_statistics(y, variant, inverse, cluster_count)
        for variant in variants
    ], axis=1)
    results = np.empty((1 + 2 * len(PREVALENCE_GRID), replicates + 1, len(METRICS)))
    results[:, :1] = _scenario_metrics(feature_matrix.sum(axis=0, keepdims=True))
    for start, draws in _cluster_draw_batches(cluster_count, seed, replicates):
        results[:, start + 1:start + 1 + len(draws)] = _scenario_metrics(draws @ feature_matrix)
    return results


def _finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def _row_estimates(values, cluster_count, *, paired=False):
    point = {}
    intervals = {}
    replicates = len(values) - 1
    for index, metric in enumerate(METRICS):
        estimate = _finite_or_none(values[0, index])
        samples = values[1:, index]
        valid = samples[np.isfinite(samples)]
        bounds = (np.quantile(valid, [0.025, 0.975], method="linear")
                  if len(valid) else (np.nan, np.nan))
        point[metric] = estimate
        intervals[metric] = {
            "estimate": estimate,
            "lower": _finite_or_none(bounds[0]),
            "upper": _finite_or_none(bounds[1]),
            "replicates": replicates,
            "valid_replicates": int(len(valid)),
            "cluster_count": cluster_count,
            "method": "paired_cluster_percentile" if paired else "cluster_percentile",
            "quantile_method": "linear",
        }
    return {"point": point, "ci": intervals}


def analyze_task(task, models_predictions, y, clusters, folds, seed, replicates=2000):
    """Analyze one task on a caller-validated, common ordered support.

    Output keys: base_rows, delta_rows, sensitivity_rows, predictions,
    fit_audit, metadata. Rows contain task/model/method/n/clusters/prevalence,
    nine-metric ``point`` and ``ci`` dictionaries. Delta rows are calibration
    minus raw using shared cluster draws, not differences of marginal bounds.
    Sensitivity rows additionally identify regime and target_prevalence;
    their prevalence is the target mix and observed_prevalence is empirical.
    All returned data are JSON-ready; no files are read or written.
    """
    if not isinstance(task, str) or not task:
        raise ValueError("task must be a nonempty string")
    if not isinstance(models_predictions, Mapping) or not models_predictions:
        raise ValueError("models_predictions must be a nonempty model -> p mapping")
    if any(not isinstance(model, str) or not model for model in models_predictions):
        raise ValueError("model identifiers must be nonempty strings")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (isinstance(replicates, (bool, np.bool_))
            or not isinstance(replicates, (int, np.integer)) or replicates < 1):
        raise ValueError("replicates must be a positive integer")
    seed, replicates = int(seed), int(replicates)
    labels, cluster_ids, fold_ids, inverse, cluster_count = _support(y, clusters, folds)
    # Validate all models before any fitting. No invalid item is silently dropped.
    inputs = {model: _probabilities(p, len(labels))
              for model, p in models_predictions.items()}
    output = {"base_rows": [], "delta_rows": [], "sensitivity_rows": [],
              "predictions": {}, "fit_audit": {}}
    observed_prevalence = float(labels.mean())
    for model in sorted(inputs):
        calibrated, audit = crossfit(labels, inputs[model], cluster_ids, fold_ids)
        train_priors = {entry["fold"]: entry["train_prior"] for entry in audit["folds"]}
        prior_train = np.array([train_priors[fold] for fold in fold_ids])
        output["fit_audit"][model] = audit
        output["predictions"][model] = {
            **{method: calibrated[method].tolist() for method in METHODS},
            "prior_train": prior_train.tolist(),
        }
        raw_values = None
        for method in METHODS:
            values = _evaluate(labels, calibrated[method], prior_train, inverse,
                               cluster_count, seed, replicates)
            common = {"task": task, "model": model, "method": method,
                      "n": len(labels), "clusters": cluster_count,
                      "prevalence": observed_prevalence}
            output["base_rows"].append({
                **common, **_row_estimates(values[0], cluster_count),
            })
            if method == "raw":
                raw_values = values[0].copy()
            else:
                output["delta_rows"].append({
                    **common, "reference_method": "raw",
                    "contrast": "calibrated_minus_raw",
                    **_row_estimates(values[0] - raw_values, cluster_count, paired=True),
                })
            for index, pi in enumerate(PREVALENCE_GRID):
                for offset, regime in enumerate(("unadjusted", "prior_adjusted")):
                    output["sensitivity_rows"].append({
                        **common, "prevalence": pi,
                        "observed_prevalence": observed_prevalence,
                        "target_prevalence": pi, "regime": regime,
                        "weighting": "label_stratified_target_mix_per_resample",
                        **_row_estimates(values[1 + 2 * index + offset], cluster_count),
                    })
    output["metadata"] = {
        "schema": "risk_crossfit_calibration_20261017.v1",
        "methods": list(METHODS), "metrics": list(METRICS),
        "threshold": 0.5, "threshold_comparison": ">=",
        "platt_logit_clip": PLATT_LOGIT_CLIP, "logloss_clip": LOGLOSS_CLIP,
        "ece_bins": {"edges": (np.arange(11) / 10).tolist(),
                     "closure": "[left,right), with 1 included in final bin"},
        "confidence_level": 0.95, "seed": seed, "replicates": replicates,
        "bootstrap": {"unit": "cluster", "generator": "numpy.random.default_rng",
                      "draw": "multinomial(C, 1/C)",
                      "cluster_order": "numpy.unique(string_clusters), lexicographic",
                      "batch_size": BOOTSTRAP_BATCH,
                      "shared_draws_across_models_methods_scenarios": True,
                      "quantile_method": "linear",
                      "undefined_replicates": "excluded per metric; counts reported"},
        "uncertainty": {
            "scope": "cluster-evaluation only, conditional on fixed OOF probabilities",
            "refit_per_replicate": False,
            "training_uncertainty_included": False,
            "full_pipeline_uncertainty_included": False,
        },
        "sensitivity": {
            "prevalence_grid": list(PREVALENCE_GRID),
            "assumption": "label shift: P(x | y) stable",
            "interpretation": "specified-prevalence sensitivity, not prevalence estimation",
            "prior_source": "item's held-out fold TRAINING sample prevalence only",
            "evaluation_weights": "recompute both class weights within each bootstrap sample",
            "one_class_resample": "all target-mix metrics undefined",
        },
        "method_selection": False, "cross_task_model_averaging_or_ranking": False,
    }
    return output
