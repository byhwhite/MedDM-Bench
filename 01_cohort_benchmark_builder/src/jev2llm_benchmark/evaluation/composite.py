"""Research-only multiselect metrics and corpus contract counts, not quality claims."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from ..composite import (
    COMPOSITE_VERSION, THRESHOLD, CompositeGold, CompositeItem,
    selected_option_ids, validate_composite_bundle,
)
from ..schemas import BenchmarkItem, OrganSystem, TaskType


def _cells() -> dict[str, dict[str, int]]:
    return {f"{organ.value}/{task.value}": {"selected": 0, "valid": 0, "missing": 0, "invalid": 0}
            for organ in OrganSystem for task in TaskType}


def _cell(item: BenchmarkItem | CompositeItem) -> str:
    return f"{item.organ.value}/{item.task_type.value}"


def _unique(items: Sequence[BenchmarkItem | CompositeItem]) -> set[str]:
    ids = {item.item_id for item in items}
    if len(ids) != len(items):
        raise ValueError("duplicate_item_ids")
    return ids


def evaluate_composite(
    items: Sequence[CompositeItem], gold: Mapping[str, CompositeGold],
    predictions: Mapping[str, Mapping[str, float] | None],
) -> dict[str, Any]:
    """Whole-question exact sets; micro/Hamming denominators cover valid responses.

    Missing/invalid are not repaired or silently counted as empty selections.
    exact_set_accuracy_all_selected additionally treats them as question failures.
    Invalid model all/none selections ARE valid predictions, unlike all/none gold.
    """
    ids = _unique(items)
    if any(not isinstance(item, CompositeItem) for item in items):
        raise ValueError("composite_items_required")
    if set(gold) != ids or not set(predictions) <= ids:
        raise ValueError("evaluation_item_keys_mismatch")
    cells = _cells()
    tp = fp = fn = exact = valid = missing = invalid = option_count = 0
    gold_cardinality: Counter[int] = Counter()
    predicted_cardinality: Counter[int] = Counter()
    cardinality_error = 0
    for item in items:
        truth = gold[item.item_id]
        validate_composite_bundle(item, truth)
        gold_cardinality[len(truth.answer.correct_option_ids)] += 1
        cell = cells[_cell(item)]
        cell["selected"] += 1
        raw = predictions.get(item.item_id)
        if raw is None:
            missing += 1
            cell["missing"] += 1
            continue
        try:
            predicted = selected_option_ids(item, raw)
        except ValueError:
            invalid += 1
            cell["invalid"] += 1
            continue
        actual = truth.answer.correct_option_ids
        valid += 1
        cell["valid"] += 1
        option_count += len(item.criteria.options)
        exact += predicted == actual
        tp += len(predicted & actual)
        fp += len(predicted - actual)
        fn += len(actual - predicted)
        predicted_cardinality[len(predicted)] += 1
        cardinality_error += abs(len(predicted) - len(actual))
    return {
        "schema_version": COMPOSITE_VERSION, "threshold": THRESHOLD, "whole_question_weight": 1,
        "selected": len(items), "valid": valid, "missing": missing, "invalid": invalid,
        "metric_scope": "valid_responses_except_exact_set_accuracy_all_selected",
        "exact_set_accuracy": exact / valid if valid else None,
        "exact_set_accuracy_all_selected": exact / len(items) if items else None,
        "micro_precision": tp / (tp + fp) if tp + fp else (0.0 if valid else None),
        "micro_recall": tp / (tp + fn) if tp + fn else (0.0 if valid else None),
        "micro_f1": 2 * tp / (2 * tp + fp + fn) if valid else None,
        "hamming_loss": (fp + fn) / option_count if option_count else None,
        "tp": tp, "fp": fp, "fn": fn, "valid_option_count": option_count,
        "gold_cardinality_all_selected": dict(sorted(gold_cardinality.items())),
        "predicted_cardinality_valid": dict(sorted(predicted_cardinality.items())),
        "cardinality_mae_valid": cardinality_error / valid if valid else None,
        "per_cell": cells,
    }


def audit_research_corpus(items: Sequence[BenchmarkItem | CompositeItem]) -> dict[str, Any]:
    """Approved count contract, with all 144 cells present even for empty input.

    Each cell >=10 multiselect; diagnosis <=300; other cells 50..150 total;
    report-linked diagnostic questions strictly >30% of ALL selected questions.
    Report linkage is a declared category here; verify private bundles separately.
    Counts do not certify source semantics, masking, clinical sufficiency or quality.
    """
    _unique(items)
    cells = {key: {"total": 0, "multiselect": 0, "report_linked_diagnostic": 0}
             for key in _cells()}
    linked = 0
    for item in items:
        counts = cells[_cell(item)]
        counts["total"] += 1
        if isinstance(item, CompositeItem):
            counts["multiselect"] += 1
            if item.research_kind == "report_linked_diagnostic":
                counts["report_linked_diagnostic"] += 1
                linked += 1
    violations = []
    for key, counts in cells.items():
        if counts["multiselect"] < 10:
            violations.append({"cell": key, "code": "multiselect_below_10"})
        diagnosis = key.endswith("/diagnosis")
        if diagnosis and counts["total"] > 300:
            violations.append({"cell": key, "code": "diagnosis_above_300"})
        if not diagnosis and not 50 <= counts["total"] <= 150:
            violations.append({"cell": key, "code": "other_cell_outside_50_150"})
    if linked * 10 <= len(items) * 3:
        violations.append({"code": "report_linked_diagnostic_not_above_30_percent"})
    return {"schema_version": COMPOSITE_VERSION, "count_contract_valid": not violations,
            "total": len(items), "report_linked_diagnostic": linked,
            "report_linked_diagnostic_fraction": linked / len(items) if items else 0.0,
            "per_cell": cells, "violations": violations,
            "quality_assessed": False, "private_evidence_verified": False}


def composite_balance_stats(
    items: Sequence[CompositeItem], gold: Mapping[str, CompositeGold],
) -> dict[str, Any]:
    """Optional corpus diagnostics, not a schema gate or a selection/top-k policy."""
    if set(gold) != _unique(items):
        raise ValueError("balance_item_keys_mismatch")
    cardinality: Counter[int] = Counter()
    positions: dict[int, dict[str, int | float]] = {}
    for item in items:
        truth = gold[item.item_id]
        validate_composite_bundle(item, truth)
        correct = truth.answer.correct_option_ids
        cardinality[len(correct)] += 1
        for index, option in enumerate(item.criteria.options):
            counts = positions.setdefault(index, {"available": 0, "correct": 0})
            counts["available"] += 1
            counts["correct"] += int(option.id in correct)
    for counts in positions.values():
        counts["correct_fraction"] = counts["correct"] / counts["available"]
    return {"correct_cardinality": dict(sorted(cardinality.items())),
            "two_three_balanced": abs(cardinality[2] - cardinality[3]) <= 1,
            "outside_two_three": sum(n for k, n in cardinality.items() if k not in (2, 3)),
            "option_position_marginals_zero_based": positions}
