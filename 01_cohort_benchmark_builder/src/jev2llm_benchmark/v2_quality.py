"""Read-only, aggregate-only audit of automatically generated PMC v2.6/MIMIC v4.3 bundles.

This is an independent quality check, not a release gate or a replacement for
schema/privacy validation. Never return source text, identifiers, or file paths.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from pydantic import ValidationError

from .io import iter_jsonl
from .mimic.candidates import classify_laboratory_family, classify_medication_family
from .mimic.policy import apply_state_policy, state_policy_for
from .schemas import BenchmarkItem, ChoiceGold, GoldRecord, NoulGold, PrivateProvenanceRecord
from .validation import LATEST_V2_CONTRACTS, POLICY_VERSIONS

_PMC, _PMC_VERSION, _PMC_POLICY = LATEST_V2_CONTRACTS["pmc_patients"]
_LEGACY_PMC = frozenset(method for method in POLICY_VERSIONS if method.startswith("pmc_local_fact_rules_") and method != _PMC)
_MIMIC = LATEST_V2_CONTRACTS["mimic"][0]
_METHODS = {_PMC: ("pmc_patients", _PMC_VERSION), _MIMIC: ("mimic", LATEST_V2_CONTRACTS["mimic"][1])}
_MIMIC_RULES = {
    "investigation_interpretation": ("investigation.lab_test_family", "mimic.lab_family.visible_window_strict_count"),
    "medication": ("medication.strict_family", "mimic.medication_family.visible_window_strict_dictionary"),
    "treatment_procedure": ("procedure.presence", "mimic.procedure.date_only_interior_positive"),
    "prognosis_outcome": ("outcome.in_hospital_death", "mimic.outcome.in_hospital_death"),
    "follow_up_recurrence": ("follow_up.complete_readmission", "mimic.readmission.observed_positive_only"),
}


@dataclass(frozen=True)
class V2QualityReport:
    """Only bounded, predefined audit codes and integer aggregate counts."""

    valid: bool
    records_checked: int
    targeted_records: int
    codes: Mapping[str, int]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _load(path: str | Path, model: type, issues: Counter[str], prefix: str) -> dict[str, Any]:
    records: dict[str, Any] = {}
    try:
        for raw in iter_jsonl(path):
            try:
                record = model.model_validate(raw)
            except (ValidationError, TypeError, ValueError):
                issues[f"{prefix}.schema"] += 1
                continue
            key = record.item_id
            if key in records:
                issues[f"{prefix}.duplicate"] += 1
            else:
                records[key] = record
    except (OSError, ValueError, TypeError):
        # Exceptions may contain sensitive paths or fragments of source records.
        issues[f"{prefix}.read_error"] += 1
    return records


def _check_pmc(item: BenchmarkItem, gold: GoldRecord, private: PrivateProvenanceRecord, issues: Counter[str]) -> None:
    if gold.policy_id != _PMC_POLICY or not isinstance(gold.rule_id, str) or not gold.rule_id.startswith("pmc.local.") or not gold.rule_id.endswith("." + item.primitive.value):
        issues["pmc.policy"] += 1
    # v2.6 has exactly one fixed public tag. Extra tags could disclose the answer.
    if item.metadata.tags != ["pmc_local_explicit_fact"]:
        issues["pmc.answer_bearing_tags"] += 1
    passage = item.state.get("passage")
    public_span = item.state.get("evidence_span")
    if not isinstance(passage, str) or not passage or not isinstance(public_span, dict) or len(gold.evidence) != 1:
        issues["pmc.evidence"] += 1
        return
    evidence = gold.evidence[0]
    output = gold.rule_output
    digest = _sha(passage)
    if (evidence.field != "passage" or evidence.start != 0 or evidence.end != len(passage)
            or evidence.quote_sha256 != digest or public_span != {"start": 0, "end": len(passage)}
            or output.get("evidence_start") != 0 or output.get("evidence_end") != len(passage)
            or output.get("evidence_sha256") != digest or private.source_fact_hashes != [digest]):
        issues["pmc.evidence"] += 1
    start, end = output.get("source_start"), output.get("source_end")
    if (type(start) is not int or type(end) is not int or start < 0 or end - start != len(passage)
            or private.locator.get("source_start") != start or private.locator.get("source_end") != end):
        issues["pmc.source_span"] += 1
    if (output.get("local_trigger_rule_version") != _PMC_VERSION
            or output.get("local_extraction_rule_version") != _PMC_VERSION
            or gold.rule_id != f"pmc.local.{output.get('local_trigger_rule_id')}.{item.primitive.value}"):
        issues["pmc.rule"] += 1
    if isinstance(gold.answer, ChoiceGold):
        if gold.answer.option_id != output.get("normalized_label") or gold.answer.acceptable_option_ids:
            issues["pmc.target"] += 1
    elif isinstance(gold.answer, NoulGold):
        positive = output.get("assertion_positive")
        if type(positive) is not bool or gold.answer.label is not positive or gold.answer.probability != float(positive):
            issues["pmc.target"] += 1
    elif item.primitive.value == "score":
        support = output.get("support_strength")
        if not _is_number(support) or gold.answer.value != float(support) or gold.answer.tolerance != 0:
            issues["pmc.target"] += 1


def _check_time_and_state(item: BenchmarkItem, private: PrivateProvenanceRecord, issues: Counter[str]) -> None:
    state = item.state
    task = item.task_type.value
    scenario = private.locator.get("scenario", "")
    policy = state_policy_for(task, scenario if isinstance(scenario, str) else "")
    if apply_state_policy(state, policy) != state:
        issues["mimic.state_policy"] += 1
    window = private.observation_window
    hours = state.get("observation_window_hours")
    if not _is_number(hours) or hours <= 0:
        issues["mimic.window"] += 1
        return
    if task in {"investigation_interpretation", "medication", "treatment_procedure"}:
        if window.get("anchor") != "admission" or window.get("start_hours") != 0 or window.get("end_hours") != hours:
            issues["mimic.window"] += 1
    elif task == "follow_up_recurrence":
        days = state.get("prediction_horizon_days")
        if (not _is_number(days) or days <= 0 or window.get("anchor") != "discharge"
                or window.get("start_days") != 0 or window.get("end_days") != days):
            issues["mimic.window"] += 1
    else:
        if window.get("anchor") != "admission" or window.get("observation_end") != "hospital_discharge":
            issues["mimic.window"] += 1
    timeline = state.get("early_timeline", [])
    if not isinstance(timeline, list) or any(
        not isinstance(event, dict) or not _is_number(event.get("hours_from_admission"))
        or event["hours_from_admission"] < (0 if task in {"investigation_interpretation", "medication", "treatment_procedure"} else -6)
        or event["hours_from_admission"] > hours
        for event in timeline
    ):
        issues["mimic.window"] += 1
    if task == "treatment_procedure" and timeline != []:
        issues["mimic.procedure_window"] += 1


def _check_mimic(item: BenchmarkItem, gold: GoldRecord, private: PrivateProvenanceRecord, issues: Counter[str]) -> None:
    task = item.task_type.value
    expected = _MIMIC_RULES.get(task)
    if expected is None or (gold.policy_id, gold.rule_id) != expected:
        issues["mimic.policy"] += 1
    _check_time_and_state(item, private, issues)
    state = item.state
    output = gold.rule_output
    if task in {"investigation_interpretation", "medication"}:
        if task == "investigation_interpretation":
            entries = state.get("early_laboratory_results")
            if not isinstance(entries, list) or not entries or any(not isinstance(entry, dict) or not isinstance(entry.get("test"), str) for entry in entries):
                issues["mimic.visible_evidence"] += 1
                return
            names = [entry["test"] for entry in entries]
            target, recomputed = classify_laboratory_family(names)
            expected_kind = "laboratory"
        else:
            names = state.get("early_medications")
            if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
                issues["mimic.visible_evidence"] += 1
                return
            target, recomputed = classify_medication_family(names)
            expected_kind = "medication"
        timeline = state.get("early_timeline", [])
        if isinstance(timeline, list) and any(
            not isinstance(event, dict) or event.get("kind") != expected_kind
            or event.get("label") not in names for event in timeline
        ):
            issues["mimic.visible_evidence"] += 1
        if (not isinstance(gold.answer, ChoiceGold) or gold.answer.option_id != target
                or gold.answer.acceptable_option_ids or output != recomputed
                or recomputed["ambiguous"] or recomputed.get("unclassified_test_count", recomputed.get("unclassified_medication_count", 0))):
            issues["mimic.target"] += 1
    elif task in {"treatment_procedure", "follow_up_recurrence"}:
        if (not isinstance(gold.answer, NoulGold) or gold.answer.label is not True
                or gold.answer.probability != 1.0 or output.get("target") is not True
                or output.get("ambiguous") is not False):
            issues["mimic.positive_only"] += 1
        if task == "treatment_procedure":
            procedures = state.get("documented_procedures")
            if (not isinstance(procedures, list) or not procedures or any(not isinstance(p, str) or not p for p in procedures)
                    or procedures != state.get("early_procedures") or output.get("procedure_count") != len(procedures)
                    or private.censoring.get("status") != "positive_date_only_interior"):
                issues["mimic.procedure_window"] += 1
        else:
            days = state.get("prediction_horizon_days")
            follow_up = private.censoring.get("observed_follow_up_days")
            if (not _is_number(days) or output.get("horizon_days") != days
                    or private.censoring.get("status") != "observed_positive"
                    or not _is_number(follow_up) or not 0 < follow_up <= days):
                issues["mimic.readmission_window"] += 1
    elif task == "prognosis_outcome":
        if (not isinstance(gold.answer, NoulGold) or gold.answer.label is None
                or gold.answer.probability != float(gold.answer.label)
                or output.get("target") is not gold.answer.label
                or output.get("ambiguous") is not False
                or private.censoring.get("status") != "complete"):
            issues["mimic.outcome"] += 1


def audit_v2_bundle(
    item_path: str | Path, gold_path: str | Path, private_path: str | Path,
) -> V2QualityReport:
    """Audit PMC v2.6 / MIMIC v4.3 triplets; reject legacy methods.

    All returned codes are fixed constants; malformed input never appears in output.
    Missing independent source data cannot be used to assert clinical correctness.
    """
    issues: Counter[str] = Counter()
    items = _load(item_path, BenchmarkItem, issues, "item")
    golds = _load(gold_path, GoldRecord, issues, "gold")
    privates = _load(private_path, PrivateProvenanceRecord, issues, "private")
    if unpaired_gold := len(golds.keys() - items.keys()):
        issues["bundle.unpaired_gold"] += unpaired_gold
    if unpaired_private := len(privates.keys() - items.keys()):
        issues["bundle.unpaired_private"] += unpaired_private
    checked = 0
    for item in items.values():
        method = item.metadata.generation_method
        if method in _LEGACY_PMC:
            issues["pmc.legacy_method"] += 1
            continue
        if method not in _METHODS:
            issues["bundle.unsupported_method"] += 1
            continue
        checked += 1
        gold = golds.get(item.item_id)
        private = privates.get(item.item_id)
        if gold is None or private is None:
            issues["bundle.missing_pair"] += 1
            continue
        expected_family, expected_version = _METHODS[method]
        if (item.metadata.source_family.value != expected_family or private.source_family.value != expected_family
                or item.metadata.provenance_ref != private.provenance_ref or item.metadata.gold_grade.value != "G2"
                or gold.grade.value != "G2"):
            issues["bundle.identity"] += 1
        if (gold.rule_version != expected_version or private.rule_version != expected_version
                or gold.policy_id != private.policy_id or gold.rule_id != private.rule_id
                or gold.rule_output != private.rule_output):
            issues["bundle.policy_mismatch"] += 1
        if method == _MIMIC and private.content_sha256 != _sha(json.dumps(item.state, sort_keys=True, ensure_ascii=False)):
            issues["mimic.state_hash"] += 1
        if method == _PMC:
            _check_pmc(item, gold, private, issues)
        else:
            _check_mimic(item, gold, private, issues)
    return V2QualityReport(valid=not issues, records_checked=len(items), targeted_records=checked, codes=dict(sorted(issues.items())))
