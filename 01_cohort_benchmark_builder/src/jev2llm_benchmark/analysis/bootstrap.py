"""验证后数组的加权指标与患者/source cluster bootstrap；不读写实验数据。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

_EPS = 1e-15
_BINS = 10
_BATCH = 25


def _array(value: Any, *, ndim: int = 1) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in "biuf":
        raise ValueError("metric_array_requires_finite_numeric_values")
    array = array.astype(float, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError("metric_array_requires_finite_numeric_values")
    return array


def _weights(value: Any, n: int) -> np.ndarray:
    weights = np.ones(n, dtype=float) if value is None else _array(value)
    if len(weights) != n or np.any(weights < 0):
        raise ValueError("metric_weights_require_equal_length_and_nonnegative_values")
    return weights


def _bins(values: np.ndarray) -> np.ndarray:
    # 与现有等宽分箱相同：左闭右开，最后一箱含1。
    return np.searchsorted(np.arange(1, _BINS) / _BINS, values, side="right")


class PreparedMetrics:
    """缓存loss、校准分箱及概率ties；每次重采样只改变非负权重。"""

    def __init__(self, kind: str, truth: Any, prediction: Any,
                 probabilities: Any = None, weights: Any = None, scalar: Any = None):
        if kind not in ("binary", "choice", "score"):
            raise ValueError("unsupported_metric_kind")
        self.kind = kind
        self.truth, self.prediction = _array(truth), _array(prediction)
        self.n = len(self.truth)
        if len(self.prediction) != self.n:
            raise ValueError("metric_arrays_require_equal_lengths")
        self.base_weights = _weights(weights, self.n)
        self.losses: dict[str, np.ndarray] = {}
        self.calibration: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.probabilities = None
        if kind == "binary":
            if np.any((self.truth != 0) & (self.truth != 1)):
                raise ValueError("binary_truth_requires_zero_or_one")
            if np.any((self.prediction < 0) | (self.prediction > 1)):
                raise ValueError("binary_prediction_requires_probability")
            if probabilities is not None or scalar is not None:
                raise ValueError("binary_requires_event_probability_prediction_only")
            y, p = self.truth, self.prediction
            chosen = p >= .5
            correct = (chosen == y).astype(float)
            confidence = np.where(chosen, p, 1 - p)
            self.losses = {"accuracy": correct, "binary_brier": (p - y) ** 2,
                           "logloss": -np.log(np.clip(np.where(y == 1, p, 1 - p), _EPS, 1 - _EPS))}
            self.calibration = {"event_ece_10bins": (_bins(p), y - p),
                                "top_label_ece_10bins": (_bins(confidence), correct - confidence)}
            self.order = np.argsort(p, kind="stable")
            ordered = p[self.order]
            self.starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]]) if self.n else np.array([], dtype=int)
            self.positive = y[self.order]
            self.names = tuple(self.losses) + tuple(self.calibration) + ("auroc", "auprc")
        elif kind == "choice":
            if np.any(self.truth < 0) or np.any(self.prediction < 0) or np.any(self.truth != np.floor(self.truth)) or np.any(self.prediction != np.floor(self.prediction)):
                raise ValueError("choice_labels_require_nonnegative_integer_indices")
            if scalar is not None:
                raise ValueError("choice_does_not_accept_scalar")
            correct = (self.truth == self.prediction).astype(float)
            self.losses = {"accuracy": correct}
            if probabilities is not None:
                p = _array(probabilities, ndim=2)
                if p.shape[0] != self.n or p.shape[1] < 1 or np.any((p < 0) | (p > 1)):
                    raise ValueError("choice_probability_matrix_invalid")
                if np.any(np.abs(p.sum(axis=1) - 1) > 1e-5):
                    raise ValueError("choice_probabilities_require_unit_sum")
                if np.any(self.truth >= p.shape[1]) or np.any(self.prediction >= p.shape[1]):
                    raise ValueError("choice_labels_outside_probability_columns")
                self.probabilities = p
                rows = np.arange(self.n)
                true_probability = p[rows, self.truth.astype(int)]
                confidence = p[rows, self.prediction.astype(int)]
                squared_error = p ** 2
                squared_error[rows, self.truth.astype(int)] = (true_probability - 1) ** 2
                self.losses.update({
                    "multiclass_brier": squared_error.sum(axis=1),
                    "logloss": -np.log(np.clip(true_probability, _EPS, 1 - _EPS)),
                    "decision_argmax_consistency": (confidence == p.max(axis=1)).astype(float),
                })
                self.calibration["selected_label_ece_10bins"] = (_bins(confidence), correct - confidence)
            self.names = ("accuracy", "multiclass_brier", "logloss", "selected_label_ece_10bins", "decision_argmax_consistency")
        else:
            if probabilities is not None:
                raise ValueError("score_requires_precomputed_expectation_not_probabilities")
            error = self.prediction - self.truth
            self.losses = {"mae": np.abs(error), "squared_error": error ** 2}
            if scalar is not None:
                raw = _array(scalar)
                if len(raw) != self.n:
                    raise ValueError("score_scalar_requires_equal_length")
                self.losses["raw_scalar_mae"] = np.abs(raw - self.truth)
            self.names = ("mae", "rmse", "raw_scalar_mae")
        if any(not np.all(np.isfinite(values)) for values in self.losses.values()):
            raise ValueError("metric_loss_requires_finite_values")

    def summary(self, weights: Any = None, metrics: Sequence[str] | None = None) -> dict[str, float | None]:
        requested = tuple(self.names if metrics is None else metrics)
        if len(set(requested)) != len(requested) or not set(requested).issubset(self.names):
            raise ValueError("unknown_or_duplicate_metric_names")
        with np.errstate(over="ignore", invalid="ignore"):
            w = self.base_weights if weights is None else self.base_weights * _weights(weights, self.n)
        if not np.all(np.isfinite(w)):
            raise ValueError("effective_metric_weights_require_finite_values")
        result: dict[str, float | None] = dict.fromkeys(requested)
        largest = float(w.max()) if self.n else 0.
        if largest <= 0:
            return result
        # 先缩放再单位化；大但有限的权重不会令AUROC分母乘积溢出。
        w = w / largest
        w = w / w.sum()
        total = 1.
        for name in requested:
            if name in self.losses:
                result[name] = float(np.dot(w, self.losses[name]) / total)
            elif name == "rmse":
                result[name] = float(np.sqrt(np.dot(w, self.losses["squared_error"]) / total))
            elif name in self.calibration:
                bins, residual = self.calibration[name]
                result[name] = float(np.abs(np.bincount(bins, weights=w * residual, minlength=_BINS)).sum() / total)
        if self.kind == "binary" and {"auroc", "auprc"}.intersection(requested):
            ordered_w = w[self.order]
            positive = np.add.reduceat(ordered_w * self.positive, self.starts)
            negative = np.add.reduceat(ordered_w * (1 - self.positive), self.starts)
            positives, negatives = float(positive.sum()), float(negative.sum())
            if "auroc" in requested and positives > 0 and negatives > 0:
                before = np.cumsum(negative) - negative
                result["auroc"] = float(np.dot(positive, before + .5 * negative) / (positives * negatives))
            if "auprc" in requested and positives > 0:
                reverse_p, reverse_n = positive[::-1], negative[::-1]
                tp, fp = np.cumsum(reverse_p), np.cumsum(reverse_n)
                precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
                result["auprc"] = float(np.dot(reverse_p / positives, precision))
        return result


def metric_summary(kind: str, truth: Any, prediction: Any, probabilities: Any = None,
                   weights: Any = None, scalar: Any = None) -> dict[str, float | None]:
    """点估计；所有未定义指标为None，不为缺失概率伪造one-hot。"""
    return PreparedMetrics(kind, truth, prediction, probabilities, weights, scalar).summary()


def resample_intervals(metric_inputs: Mapping[str, Any], clusters: Sequence[str],
                       metrics: Sequence[str], seed: int, replicates: int = 2000,
                       paired_inputs: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """固定seed的95% pointwise percentile区间；paired估计为left减right。

    抽样单位为cluster，保留其全部题。调用者须提前选定共同有效/概率可用集合。
    输出仅聚合结果，不包含cluster或题号；单类replicate不重新抽样。
    """
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates_requires_positive_integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed_requires_nonnegative_integer")
    left = PreparedMetrics(**metric_inputs)
    right = PreparedMetrics(**paired_inputs) if paired_inputs is not None else None
    names = tuple(metrics)
    estimate = left.summary(metrics=names)
    if len(clusters) != left.n or any(not isinstance(c, str) or not c for c in clusters):
        raise ValueError("cluster_mapping_requires_complete_nonempty_strings")
    if right is not None:
        if right.kind != left.kind or right.n != left.n or not np.array_equal(right.truth, left.truth):
            raise ValueError("paired_inputs_require_equal_kind_truth_and_length")
        second = right.summary(metrics=names)
        estimate = {name: None if estimate[name] is None or second[name] is None else estimate[name] - second[name] for name in names}
    _, cluster_codes = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    cluster_count = int(cluster_codes.max()) + 1 if left.n else 0
    sampled: dict[str, list[float]] = {name: [] for name in names}
    if cluster_count:
        rng = np.random.default_rng(seed)
        probabilities = np.full(cluster_count, 1 / cluster_count)
        # 一批只保存25×cluster数的计数，不保留replicate×题数×臂数矩阵。
        for offset in range(0, replicates, _BATCH):
            counts = rng.multinomial(cluster_count, probabilities, size=min(_BATCH, replicates - offset))
            for draw in counts:
                w = draw[cluster_codes]
                a = left.summary(w, names)
                b = right.summary(w, names) if right is not None else None
                for name in names:
                    value = a[name]
                    if b is not None:
                        value = None if value is None or b[name] is None else value - b[name]
                    if value is not None:
                        sampled[name].append(value)
    output = {}
    for name in names:
        values = sampled[name]
        if estimate[name] is None:
            reason = "empty_population" if not left.n else "undefined_point_estimate"
        elif not values:
            reason = "no_defined_replicates"
        else:
            reason = None
        limits = np.quantile(values, [.025, .975], method="linear") if values and estimate[name] is not None else (None, None)
        output[name] = {"estimate": estimate[name], "lower": None if limits[0] is None else float(limits[0]),
                        "upper": None if limits[1] is None else float(limits[1]),
                        "valid_replicates": len(values), "undefined_replicates": replicates - len(values),
                        "replicates": replicates, "cluster_count": cluster_count,
                        "method": "cluster_percentile", "quantile_method": "linear", "confidence": .95,
                        "pointwise_descriptive": True, "paired": right is not None, "undefined_reason": reason}
    return output
