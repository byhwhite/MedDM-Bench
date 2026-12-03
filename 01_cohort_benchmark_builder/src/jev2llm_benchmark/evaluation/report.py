"""Pure, versioned scoring of a paired benchmark population.

Accuracy accepts any Choice gold alternative. Accepted predictions are mapped to
that row's primary reference for F1; this is an explicitly reference-canonicalized
F1, not multilabel F1. Probability metrics instead target the *primary* reference:
summing acceptable probabilities would not define an ordinary multiclass target.
Choice ECE uses the selected option's probability, never concentration confidence.
Missing distributions are not fabricated from hard predictions.

Labels and ranking metrics are scoped to task/question/criteria contracts, rather
than treating an option ID reused by independent questions as a shared class.
Self-fitted majority diagnostics are dataset shortcuts, not trained-model baselines.
This module performs no I/O; callers own immutable/atomic report publication.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError

from ..schemas import (
    BenchmarkItem,
    ChoiceCriteria,
    ChoiceGold,
    ChoiceResponse,
    GoldRecord,
    ModelResponse,
    NoulCriteria,
    NoulGold,
    NoulResponse,
    ScoreCriteria,
    ScoreGold,
    ScoreResponse,
)
from .metrics import accuracy, auprc, auroc, brier_score, expected_calibration_error, f1_score, log_loss, mae, rmse, spearman

# Bump these when changing the report structure or scoring semantics, respectively.
REPORT_SCHEMA_VERSION = "2.0.0"
SCORING_VERSION = "2.0.0"
PROBABILITY_SUM_TOLERANCE = 1e-5
ECE_SCHEME = "equal_width_primary_reference_selected_option_probability"
F1_SCHEME = "contract_scoped_macro_accepted_predictions_canonicalized_to_primary"
CONTRACT_SCHEME = "sha256_of_canonical_task_primitive_question_criteria"

_RESPONSE_ADAPTER = TypeAdapter(ModelResponse)
_STRATA = ("source_family", "organ", "task_type", "primitive", "difficulty", "gold_grade")
ScoreCorrectness = Literal["argmax", "tolerance"] | None
Row = tuple[BenchmarkItem, GoldRecord, ModelResponse]
Pair = tuple[BenchmarkItem, GoldRecord]


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _number(value: Any, name: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    # Check before Pydantic coercion as well: booleans and numeric strings are not
    # probability/score observations. Error messages deliberately omit raw values.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and number < minimum or maximum is not None and number > maximum:
        raise ValueError(f"{name} is outside the allowed range")
    return number


def _validate_settings(ece_bins: int, score_correctness: ScoreCorrectness, score_tolerance: float | None) -> None:
    if isinstance(ece_bins, bool) or not isinstance(ece_bins, int) or ece_bins < 1:
        raise ValueError("ece_bins must be a positive integer")
    if score_correctness not in (None, "argmax", "tolerance"):
        raise ValueError("score_correctness must be None, 'argmax', or 'tolerance'")
    if score_tolerance is not None:
        if score_correctness != "tolerance":
            raise ValueError("score_tolerance requires score_correctness='tolerance'")
        _number(score_tolerance, "score_tolerance", minimum=0.0)


def _validate_pair(item: BenchmarkItem, gold: GoldRecord, score_correctness: ScoreCorrectness) -> None:
    if item.item_id != gold.item_id:
        raise ValueError("item and gold IDs must match")
    if item.primitive.value != gold.answer.kind or item.primitive.value != item.criteria.kind:
        raise ValueError("item, gold, and criteria primitive must match")
    criteria, answer = item.criteria, gold.answer
    if isinstance(criteria, ChoiceCriteria) and isinstance(answer, ChoiceGold):
        option_ids = [option.id for option in criteria.options]
        if len(option_ids) != len(set(option_ids)):
            raise ValueError("choice criteria contain duplicate option IDs")
        if len(answer.acceptable_option_ids) != len(set(answer.acceptable_option_ids)):
            raise ValueError("gold contains duplicate acceptable option IDs")
        if not {answer.option_id, *answer.acceptable_option_ids} <= set(option_ids):
            raise ValueError("gold choice option IDs must belong to criteria")
    elif isinstance(criteria, NoulCriteria) and isinstance(answer, NoulGold):
        _number(answer.probability, "gold probability", minimum=0.0, maximum=1.0)
    elif isinstance(criteria, ScoreCriteria) and isinstance(answer, ScoreGold):
        values = [level.value for level in criteria.levels]
        if len(values) < 2 or values != sorted(set(values)):
            raise ValueError("score criteria must contain ordered unique levels")
        _number(answer.value, "gold score", minimum=values[0], maximum=values[-1])
        _number(answer.tolerance, "gold score tolerance", minimum=0.0)
        if score_correctness == "argmax" and answer.value not in values:
            raise ValueError("argmax score correctness requires gold at an exact criteria level")
    else:
        raise ValueError("gold answer and criteria types must match")


def _parse_response(raw: Mapping[str, Any]) -> ModelResponse:
    for field in ("probability", "score", "confidence"):
        if field in raw and not (field == "confidence" and raw[field] is None):
            _number(raw[field], f"prediction {field}")
    if "probabilities" in raw:
        probabilities = raw["probabilities"]
        if not isinstance(probabilities, Mapping) or any(not isinstance(key, str) for key in probabilities):
            raise ValueError("prediction probabilities must be an object with string keys")
        for value in probabilities.values():
            _number(value, "prediction probability", minimum=0.0, maximum=1.0)
    try:
        return _RESPONSE_ADAPTER.validate_python(dict(raw))
    except ValidationError:
        raise ValueError("prediction response failed schema validation") from None


def _validate_response(item: BenchmarkItem, prediction: ModelResponse, score_correctness: ScoreCorrectness) -> None:
    if item.primitive.value != prediction.kind:
        raise ValueError("prediction primitive must match item primitive")
    if isinstance(prediction, NoulResponse):
        _number(prediction.probability, "prediction probability", minimum=0.0, maximum=1.0)
        return
    if prediction.confidence is not None:
        _number(prediction.confidence, "prediction confidence", minimum=0.0, maximum=1.0)
    if isinstance(prediction, ChoiceResponse) and isinstance(item.criteria, ChoiceCriteria):
        keys = {option.id for option in item.criteria.options}
        if prediction.option_id not in keys:
            raise ValueError("predicted choice option ID must belong to criteria")
    elif isinstance(prediction, ScoreResponse) and isinstance(item.criteria, ScoreCriteria):
        values = [level.value for level in item.criteria.levels]
        keys = {str(value) for value in values}
        _number(prediction.score, "predicted score", minimum=values[0], maximum=values[-1])
        if score_correctness == "argmax" and not prediction.probabilities:
            raise ValueError("argmax score correctness requires level probabilities")
    else:
        raise ValueError("prediction and criteria types must match")
    if prediction.probabilities:
        if set(prediction.probabilities) != keys:
            raise ValueError("prediction probability keys must exactly match criteria")
        values = [_number(value, "prediction probability", minimum=0.0, maximum=1.0) for value in prediction.probabilities.values()]
        if abs(math.fsum(values) - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise ValueError("prediction probabilities must sum to one")


def _contract_id(item: BenchmarkItem) -> str:
    # Do not publish question/criteria text or state. State and opaque item IDs do
    # not define the label space; identical contracts can have different evidence.
    value = {
        "task_type": item.task_type.value,
        "primitive": item.primitive.value,
        "question": item.question,
        "criteria": item.criteria.model_dump(mode="json"),
    }
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _noul_truth(answer: NoulGold) -> bool:
    return answer.label if answer.label is not None else answer.probability >= 0.5


def _primary_label(gold: GoldRecord) -> str:
    if isinstance(gold.answer, ChoiceGold):
        return gold.answer.option_id
    if isinstance(gold.answer, NoulGold):
        return "true" if _noul_truth(gold.answer) else "false"
    raise ValueError("classification label requires Choice or Noul gold")


def _accepted_labels(gold: GoldRecord) -> set[str]:
    if isinstance(gold.answer, ChoiceGold):
        return {gold.answer.option_id, *gold.answer.acceptable_option_ids}
    return {_primary_label(gold)}


def _predicted_label(prediction: ModelResponse) -> str:
    if isinstance(prediction, ChoiceResponse):
        return prediction.option_id
    if isinstance(prediction, NoulResponse):
        return "true" if prediction.probability >= 0.5 else "false"
    raise ValueError("classification label requires Choice or Noul prediction")


def _baselines(population: Sequence[Pair], rows: Sequence[Row]) -> dict[str, Any]:
    """Fit only within compatible contracts, with both selected and valid counts."""
    contracts: dict[str, list[Pair]] = defaultdict(list)
    predictions = {item.item_id: prediction for item, _, prediction in rows}
    for item, gold in population:
        if not isinstance(gold.answer, ScoreGold):
            contracts[_contract_id(item)].append((item, gold))
    diagnostics: list[dict[str, Any]] = []
    selected_total = valid_total = selected_correct = valid_correct = 0
    for contract_id, pairs in sorted(contracts.items()):
        item = pairs[0][0]
        labels = [option.id for option in item.criteria.options] if isinstance(item.criteria, ChoiceCriteria) else ["false", "true"]
        selected_counts = dict.fromkeys(labels, 0)
        valid_counts = dict.fromkeys(labels, 0)
        accepted_counts = dict.fromkeys(labels, 0)
        predicted_counts = dict.fromkeys(labels, 0)
        valid_pairs: list[Pair] = []
        for current, gold in pairs:
            selected_counts[_primary_label(gold)] += 1
            for label in _accepted_labels(gold):
                accepted_counts[label] += 1
            if current.item_id in predictions:
                valid_pairs.append((current, gold))
                valid_counts[_primary_label(gold)] += 1
                predicted_counts[_predicted_label(predictions[current.item_id])] += 1
        # max returns the first tied label: criteria order, or false before true.
        majority = max(labels, key=lambda label: selected_counts[label])
        correct_selected = sum(majority in _accepted_labels(gold) for _, gold in pairs)
        correct_valid = sum(majority in _accepted_labels(gold) for _, gold in valid_pairs)
        selected_total += len(pairs)
        valid_total += len(valid_pairs)
        selected_correct += correct_selected
        valid_correct += correct_valid
        diagnostics.append({
            "contract_id": contract_id,
            "primitive": item.primitive.value,
            "task_type": item.task_type.value,
            "selected_count": len(pairs),
            "valid_count": len(valid_pairs),
            "missing_count": len(pairs) - len(valid_pairs),
            "primary_label_counts_selected": selected_counts,
            "primary_label_counts_valid": valid_counts,
            "accepted_label_counts_selected": accepted_counts,
            "prediction_counts_valid": predicted_counts,
            "majority_label": majority,
            "majority_primary_count_selected": selected_counts[majority],
            "majority_accuracy_on_selected": _ratio(correct_selected, len(pairs)),
            "majority_accuracy_on_valid": _ratio(correct_valid, len(valid_pairs)),
            "majority_primary_reference_accuracy_on_selected": _ratio(selected_counts[majority], len(pairs)),
            "majority_primary_reference_accuracy_on_valid": _ratio(valid_counts[majority], len(valid_pairs)),
        })
    return {
        "kind": "self_fitted_dataset_shortcut_majority_not_trained_model",
        "fit_population": "selected_gold_within_each_report_group",
        "contract_scheme": CONTRACT_SCHEME,
        "tie_policy": "criteria_order_or_false_before_true",
        "accuracy_scheme": "accepted_answer",
        "classification_selected_count": selected_total,
        "classification_valid_count": valid_total,
        "excluded_score_count": len(population) - selected_total,
        "contract_count": len(diagnostics),
        "singleton_contract_count": sum(row["selected_count"] == 1 for row in diagnostics),
        "majority_accuracy_on_selected": _ratio(selected_correct, selected_total),
        "majority_accuracy_on_valid": _ratio(valid_correct, valid_total),
        "contracts": diagnostics,
    }


def _group_metrics(
    population: Sequence[Pair],
    rows: Sequence[Row],
    *,
    ece_bins: int,
    score_correctness: ScoreCorrectness,
    score_tolerance: float | None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "count": len(rows),  # Historical count is the valid joined count.
        "selected_count": len(population),
        "valid_count": len(rows),
        "missing_count": len(population) - len(rows),
        "coverage": _ratio(len(rows), len(population)),
        "classification_count": 0,
        "classification_correct_count": 0,
        "binary_count": 0,
        "regression_count": 0,
        "probability_count": 0,
        "probability_missing_count": 0,
        "choice_ambiguous_count": 0,
        "score_correctness_count": 0,
        "score_correct_count": 0,
        "accuracy": None,
        "f1_macro": None,
        "primary_reference_accuracy": None,
        "primary_reference_f1_macro": None,
        "brier": None,
        "logloss": None,
        "ece": None,
        "auroc_macro": None,
        "auprc_macro": None,
        "auroc_macro_defined_label_count": 0,
        "auprc_macro_defined_label_count": 0,
        "auroc": None,
        "auprc": None,
        "mae": None,
        "rmse": None,
        "spearman": None,
        "score_accuracy": None,
        "accuracy_scheme": "accepted_answer_choice_and_noul_only",
        "f1_scheme": F1_SCHEME,
        "probability_metrics_scheme": "primary_reference_complete_distributions_only",
        "ece_scheme": ECE_SCHEME,
        "ranking_macro_scheme": "one_vs_rest_within_contract_macro_over_defined_labels",
        "score_correctness_scheme": score_correctness,
    }
    classification_true: list[tuple[str, str]] = []
    classification_pred: list[tuple[str, str]] = []
    primary_pred: list[tuple[str, str]] = []
    probability_true: list[str] = []
    probability_pred: list[str] = []
    probability_rows: list[Mapping[str, float]] = []
    confidences: list[float] = []
    probability_contracts: dict[str, list[tuple[str, Mapping[str, float]]]] = defaultdict(list)
    binary_true: list[bool] = []
    binary_scores: list[float] = []
    regression_true: list[float] = []
    regression_pred: list[float] = []
    score_correct: list[bool] = []

    for item, gold, prediction in rows:
        if isinstance(gold.answer, ScoreGold) and isinstance(prediction, ScoreResponse):
            regression_true.append(gold.answer.value)
            regression_pred.append(prediction.score)
            if score_correctness == "argmax":
                assert isinstance(item.criteria, ScoreCriteria)
                levels = item.criteria.levels
                index = max(range(len(levels)), key=lambda index: prediction.probabilities[str(levels[index].value)])
                score_correct.append(levels[index].value == gold.answer.value)
            elif score_correctness == "tolerance":
                tolerance = gold.answer.tolerance if score_tolerance is None else score_tolerance
                score_correct.append(abs(prediction.score - gold.answer.value) <= tolerance)
            continue
        contract_id = _contract_id(item)
        truth, predicted = _primary_label(gold), _predicted_label(prediction)
        accepted = predicted in _accepted_labels(gold)
        classification_true.append((contract_id, truth))
        classification_pred.append((contract_id, truth if accepted else predicted))
        primary_pred.append((contract_id, predicted))
        if isinstance(prediction, ChoiceResponse):
            probabilities = prediction.probabilities
            metrics["choice_ambiguous_count"] += len(_accepted_labels(gold)) > 1
        else:
            assert isinstance(prediction, NoulResponse) and isinstance(gold.answer, NoulGold)
            probabilities = {"true": prediction.probability, "false": 1.0 - prediction.probability}
            binary_true.append(_noul_truth(gold.answer))
            binary_scores.append(prediction.probability)
        if probabilities:
            probability_true.append(truth)
            probability_pred.append(predicted)
            probability_rows.append(probabilities)
            confidences.append(probabilities[predicted])
            probability_contracts[contract_id].append((truth, probabilities))

    if classification_true:
        metrics.update(
            accuracy=accuracy(classification_true, classification_pred),
            f1_macro=f1_score(classification_true, classification_pred),
            primary_reference_accuracy=accuracy(classification_true, primary_pred),
            primary_reference_f1_macro=f1_score(classification_true, primary_pred),
            classification_count=len(classification_true),
            classification_correct_count=sum(left == right for left, right in zip(classification_true, classification_pred)),
        )
    if probability_true:
        class_aurocs: list[float] = []
        class_auprcs: list[float] = []
        for contract_rows in probability_contracts.values():
            for label in contract_rows[0][1]:
                truths = [truth == label for truth, _ in contract_rows]
                scores = [probabilities[label] for _, probabilities in contract_rows]
                class_aurocs.append(auroc(truths, scores))
                class_auprcs.append(auprc(truths, scores))
        finite_aurocs = [value for value in class_aurocs if math.isfinite(value)]
        finite_auprcs = [value for value in class_auprcs if math.isfinite(value)]
        # Per-row Brier sums only over that row's real label space. A shared option
        # spelling from a different contract contributes neither a class nor a trial.
        metrics.update(
            brier=math.fsum(brier_score([truth], [probabilities]) for truth, probabilities in zip(probability_true, probability_rows)) / len(probability_true),
            logloss=log_loss(probability_true, probability_rows),
            ece=expected_calibration_error(probability_true, probability_pred, confidences, bins=ece_bins),
            auroc_macro=math.fsum(finite_aurocs) / len(finite_aurocs) if finite_aurocs else None,
            auprc_macro=math.fsum(finite_auprcs) / len(finite_auprcs) if finite_auprcs else None,
            auroc_macro_defined_label_count=len(finite_aurocs),
            auprc_macro_defined_label_count=len(finite_auprcs),
        )
    metrics["probability_count"] = len(probability_true)
    metrics["probability_missing_count"] = len(classification_true) - len(probability_true)
    if binary_true:
        metrics.update(auroc=_finite(auroc(binary_true, binary_scores)), auprc=_finite(auprc(binary_true, binary_scores)), binary_count=len(binary_true))
    if regression_true:
        metrics.update(mae=mae(regression_true, regression_pred), rmse=rmse(regression_true, regression_pred), spearman=_finite(spearman(regression_true, regression_pred)), regression_count=len(regression_true))
    if score_correct:
        metrics.update(score_accuracy=sum(score_correct) / len(score_correct), score_correct_count=sum(score_correct), score_correctness_count=len(score_correct))
    metrics["baselines"] = _baselines(population, rows)
    return metrics


def evaluate_group(
    rows: Sequence[Row], *, ece_bins: int = 10,
    score_correctness: ScoreCorrectness = None, score_tolerance: float | None = None,
) -> dict[str, Any]:
    """Score fully paired rows; use evaluate_records to include missing predictions."""
    return evaluate_records(
        [item for item, _, _ in rows],
        [gold for _, gold, _ in rows],
        [{"item_id": item.item_id, "response": prediction.model_dump(mode="json")} for item, _, prediction in rows],
        strata=(), ece_bins=ece_bins, score_correctness=score_correctness, score_tolerance=score_tolerance,
    )["overall"]


def _stratum_value(item: BenchmarkItem, gold: GoldRecord, field: str) -> str:
    if field == "gold_grade":
        return gold.grade.value
    if field in ("source_family", "difficulty"):
        return getattr(item.metadata, field).value
    return getattr(item, field).value


def evaluate_records(
    items: Iterable[BenchmarkItem],
    gold_records: Iterable[GoldRecord],
    predictions: Iterable[Mapping[str, Any]],
    *,
    strata: Sequence[str] = _STRATA,
    ece_bins: int = 10,
    score_correctness: ScoreCorrectness = None,
    score_tolerance: float | None = None,
) -> dict[str, Any]:
    """Validate first, then score without collapsing or expanding the population.

    Item and gold ID sets must match exactly. A missing prediction is permitted;
    duplicates, unknown predictions, wrong primitives and invalid values raise
    ValueError even if the corresponding stratum would otherwise be empty.

    Score always has regression metrics. Optional ``argmax`` correctness requires
    full level probabilities and an exact-level gold; tied maxima choose the lower
    criteria index, not mapping insertion order or rounded scalar score. Optional
    ``tolerance`` correctness uses inclusive absolute error against gold.tolerance,
    unless score_tolerance explicitly overrides it. Score correctness is reported
    separately and never silently changes the Choice/Noul accuracy denominator.
    """
    _validate_settings(ece_bins, score_correctness, score_tolerance)
    if any(field not in _STRATA for field in strata) or len(set(strata)) != len(strata):
        raise ValueError("strata must be unique supported classification dimensions")
    item_map: dict[str, BenchmarkItem] = {}
    gold_map: dict[str, GoldRecord] = {}
    for item in items:
        if not isinstance(item, BenchmarkItem):
            raise ValueError("items must contain BenchmarkItem records")
        if item.item_id in item_map:
            raise ValueError("duplicate item ID")
        item_map[item.item_id] = item
    for gold in gold_records:
        if not isinstance(gold, GoldRecord):
            raise ValueError("gold_records must contain GoldRecord records")
        if gold.item_id in gold_map:
            raise ValueError("duplicate gold ID")
        gold_map[gold.item_id] = gold
    if item_map.keys() != gold_map.keys():
        raise ValueError("unpaired population: item and gold ID sets must match exactly")
    population = [(item_map[item_id], gold_map[item_id]) for item_id in sorted(item_map)]
    for item, gold in population:
        _validate_pair(item, gold, score_correctness)
    response_map: dict[str, ModelResponse] = {}
    for record in predictions:
        if not isinstance(record, Mapping):
            raise ValueError("prediction records require item_id and response object")
        item_id, response_value = record.get("item_id"), record.get("response")
        if not isinstance(item_id, str) or not isinstance(response_value, Mapping):
            raise ValueError("prediction records require item_id and response object")
        if item_id in response_map:
            raise ValueError("duplicate prediction ID")
        if item_id not in item_map:
            raise ValueError("unknown prediction ID")
        response = _parse_response(response_value)
        _validate_response(item_map[item_id], response, score_correctness)
        response_map[item_id] = response
    joined = [(item, gold, response_map[item.item_id]) for item, gold in population if item.item_id in response_map]
    missing_predictions = sorted(item_map.keys() - response_map.keys())
    settings = {"ece_bins": ece_bins, "score_correctness": score_correctness, "score_tolerance": score_tolerance}
    groups: dict[str, dict[str, Any]] = {}
    for field in strata:
        partition: dict[str, list[Pair]] = defaultdict(list)
        for item, gold in population:
            partition[_stratum_value(item, gold, field)].append((item, gold))
        groups[field] = {}
        for value, pairs in sorted(partition.items()):
            valid_rows = [(item, gold, response_map[item.item_id]) for item, gold in pairs if item.item_id in response_map]
            groups[field][value] = _group_metrics(pairs, valid_rows, **settings)
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "scoring_version": SCORING_VERSION,
        "scoring_policy": {
            **settings,
            "accuracy": "accepted_answer_choice_and_noul_only",
            "choice_accepted_answers": "primary_option_union_acceptable_option_ids",
            "f1_macro": F1_SCHEME,
            "f1_labels": "union_of_observed_primary_and_canonicalized_predictions_per_contract",
            "probability_metrics": "primary_reference_not_accepted_probability_mass",
            "missing_probabilities": "exclude_from_probability_metrics_no_one_hot_fabrication",
            "ece_scheme": ECE_SCHEME,
            "probability_sum_tolerance": PROBABILITY_SUM_TOLERANCE,
            "logloss_epsilon": 1e-15,
            "noul_truth": "explicit_label_else_gold_probability_ge_0.5",
            "noul_prediction": "probability_ge_0.5",
            "binary_ranking": "pooled_noul_rows_within_report_group",
            "macro_ranking": "one_vs_rest_within_contract_macro_over_defined_labels",
            "contract_scheme": CONTRACT_SCHEME,
            "score_argmax_ties": "lower_criteria_index",
            "score_tolerance_rule": "inclusive_absolute_error; per_gold_unless_argument_override",
            "score_accuracy": "separate_from_choice_and_noul_accuracy",
            "missing_predictions": "retained_in_selected_population_excluded_from_metric_denominators",
            "undefined_metrics": "null",
            "stratum_keys": "enum_values",
        },
        "overall": _group_metrics(population, joined, **settings),
        "strata": groups,
        "items": len(item_map),
        "gold": len(gold_map),
        "predictions_joined": len(joined),
        "missing_prediction_count": len(missing_predictions),
        "missing_prediction_ids": missing_predictions,
    }
