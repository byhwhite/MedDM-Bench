"""Dependency-free classification, calibration, ranking, and regression metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

_EPS = 1e-15


def _check_lengths(*values: Sequence[Any]) -> None:
    lengths = {len(value) for value in values}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("metric inputs must be non-empty and have equal lengths")


def accuracy(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    _check_lengths(y_true, y_pred)
    return sum(left == right for left, right in zip(y_true, y_pred)) / len(y_true)


def f1_score(y_true: Sequence[Any], y_pred: Sequence[Any], *, average: str = "macro") -> float:
    _check_lengths(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred), key=str)
    scores: list[float] = []
    supports: list[int] = []
    for label in labels:
        tp = sum(a == label and b == label for a, b in zip(y_true, y_pred))
        fp = sum(a != label and b == label for a, b in zip(y_true, y_pred))
        fn = sum(a == label and b != label for a, b in zip(y_true, y_pred))
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
        supports.append(sum(value == label for value in y_true))
    if average == "macro":
        return mean(scores)
    if average == "weighted":
        return sum(score * support for score, support in zip(scores, supports)) / sum(supports)
    raise ValueError("average must be 'macro' or 'weighted'")


def brier_score(y_true: Sequence[Any], probabilities: Sequence[Mapping[Any, float]], labels: Sequence[Any] | None = None) -> float:
    _check_lengths(y_true, probabilities)
    class_labels = list(labels) if labels is not None else sorted({*y_true, *(key for row in probabilities for key in row)}, key=str)
    return mean(
        sum((float(row.get(label, 0.0)) - float(truth == label)) ** 2 for label in class_labels)
        for truth, row in zip(y_true, probabilities)
    )


def log_loss(y_true: Sequence[Any], probabilities: Sequence[Mapping[Any, float]]) -> float:
    _check_lengths(y_true, probabilities)
    return -mean(math.log(min(1.0 - _EPS, max(_EPS, float(row.get(truth, 0.0))))) for truth, row in zip(y_true, probabilities))


def expected_calibration_error(
    y_true: Sequence[Any], y_pred: Sequence[Any], confidences: Sequence[float], *, bins: int = 10
) -> float:
    _check_lengths(y_true, y_pred, confidences)
    if bins < 1:
        raise ValueError("bins must be positive")
    total = len(y_true)
    error = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        members = [i for i, value in enumerate(confidences) if lower <= value < upper or (index == bins - 1 and value == 1.0)]
        if not members:
            continue
        bin_accuracy = mean(float(y_true[i] == y_pred[i]) for i in members)
        bin_confidence = mean(float(confidences[i]) for i in members)
        error += len(members) / total * abs(bin_accuracy - bin_confidence)
    return error


def auroc(y_true: Sequence[int | bool], scores: Sequence[float]) -> float:
    _check_lengths(y_true, scores)
    positives = [score for truth, score in zip(y_true, scores) if bool(truth)]
    negatives = [score for truth, score in zip(y_true, scores) if not bool(truth)]
    if not positives or not negatives:
        return math.nan
    favorable = 0.0
    for positive in positives:
        for negative in negatives:
            favorable += 1.0 if positive > negative else 0.5 if positive == negative else 0.0
    return favorable / (len(positives) * len(negatives))


def auprc(y_true: Sequence[int | bool], scores: Sequence[float]) -> float:
    _check_lengths(y_true, scores)
    total_positive = sum(bool(value) for value in y_true)
    if total_positive == 0:
        return math.nan
    grouped: dict[float, list[bool]] = {}
    for truth, score in zip(y_true, scores):
        grouped.setdefault(float(score), []).append(bool(truth))
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    for score in sorted(grouped, reverse=True):
        values = grouped[score]
        tp += sum(values)
        fp += len(values) - sum(values)
        recall = tp / total_positive
        precision = tp / (tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check_lengths(y_true, y_pred)
    return mean(abs(float(a) - float(b)) for a, b in zip(y_true, y_pred))


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check_lengths(y_true, y_pred)
    return math.sqrt(mean((float(a) - float(b)) ** 2 for a, b in zip(y_true, y_pred)))


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = (cursor + 1 + end) / 2.0
        for index in order[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    _check_lengths(y_true, y_pred)
    left, right = _ranks(y_true), _ranks(y_pred)
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(sum((a - left_mean) ** 2 for a in left) * sum((b - right_mean) ** 2 for b in right))
    return numerator / denominator if denominator else math.nan
