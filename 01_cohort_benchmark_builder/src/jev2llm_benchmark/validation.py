"""End-to-end schema, policy, privacy, leakage, and quota validation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

from pydantic import ValidationError

from .io import iter_jsonl
from .leakage import detect_leakage, detect_structural_leakage
from .privacy import scan_record
from .safety import safe_validation_errors
from .schemas import (
    BenchmarkItem,
    ChoiceCriteria,
    ChoiceGold,
    GoldGrade,
    GoldRecord,
    NoulGold,
    PrivateProvenanceRecord,
    ScoreCriteria,
    ScoreGold,
    ValidationIssue,
    ValidationReport,
)
from .taxonomy import Taxonomy

# Only locally deterministic generators may automatically create G1/G2 release data.
AUTOMATIC_GENERATION_METHODS = frozenset({
    "mimic_deterministic_v3", "mimic_deterministic_v4", "mimic_deterministic_v4_1", "mimic_deterministic_v4_2", "mimic_deterministic_v4_3",
    "mimic_v3_rules",
    "pmc_local_fact_rules_v2", "pmc_local_fact_rules_v2_1", "pmc_local_fact_rules_v2_2", "pmc_local_fact_rules_v2_3", "pmc_local_fact_rules_v2_4", "pmc_local_fact_rules_v2_5", "pmc_local_fact_rules_v2_6",
})
ALLOWED_POLICY_IDS = frozenset({
    "pmc.local.explicit_assertion.v2", "pmc.local.explicit_assertion.v2.1",
    "pmc.local.explicit_assertion.v2.2", "pmc.local.explicit_assertion.v2.3", "pmc.local.explicit_assertion.v2.4", "pmc.local.explicit_assertion.v2.5", "pmc.local.explicit_assertion.v2.6",
})
ALLOWED_RULE_VERSIONS = frozenset({
    "mimic-gold-policy-5.0.0",
    "mimic-gold-policy-3.0.0", "mimic-gold-policy-4.0.0", "mimic-gold-policy-4.1.0", "mimic-gold-policy-4.2.0", "mimic-gold-policy-4.3.0",
    "pmc-local-facts-2.0.0", "pmc-local-facts-2.1.0", "pmc-local-facts-2.2.0", "pmc-local-facts-2.3.0", "pmc-local-facts-2.4.0", "pmc-local-facts-2.5.0", "pmc-local-facts-2.6.0",
})
POLICY_VERSIONS = {
    "mimic_deterministic_v3": ("mimic-gold-policy-3.0.0", None),
    "mimic_deterministic_v4": ("mimic-gold-policy-4.0.0", None),
    "mimic_deterministic_v4_1": ("mimic-gold-policy-4.1.0", None),
    "mimic_deterministic_v4_2": ("mimic-gold-policy-4.2.0", None),
    "mimic_deterministic_v4_3": ("mimic-gold-policy-4.3.0", None),
    "mimic_v3_rules": ("mimic-gold-policy-5.0.0", None),
    "pmc_local_fact_rules_v2": ("pmc-local-facts-2.0.0", "pmc.local.explicit_assertion.v2"),
    "pmc_local_fact_rules_v2_1": ("pmc-local-facts-2.1.0", "pmc.local.explicit_assertion.v2.1"),
    "pmc_local_fact_rules_v2_2": ("pmc-local-facts-2.2.0", "pmc.local.explicit_assertion.v2.2"),
    "pmc_local_fact_rules_v2_3": ("pmc-local-facts-2.3.0", "pmc.local.explicit_assertion.v2.3"),
    "pmc_local_fact_rules_v2_4": ("pmc-local-facts-2.4.0", "pmc.local.explicit_assertion.v2.4"),
    "pmc_local_fact_rules_v2_5": ("pmc-local-facts-2.5.0", "pmc.local.explicit_assertion.v2.5"),
    "pmc_local_fact_rules_v2_6": ("pmc-local-facts-2.6.0", "pmc.local.explicit_assertion.v2.6"),
}

# Integrity validation recognizes historical versions; eligibility for new
# assemblies, blind review and release is deliberately narrower.
LATEST_V2_CONTRACTS = {
    "pmc_patients": ("pmc_local_fact_rules_v2_6", "pmc-local-facts-2.6.0", "pmc.local.explicit_assertion.v2.6"),
    "mimic": ("mimic_deterministic_v4_3", "mimic-gold-policy-4.3.0", None),
}


# MIMIC v3 (ED triage track + inpatient early prognosis), see mimic/v3.py.
V3_MIMIC_POLICY_IDS = frozenset({
    "v3.ed.triage_acuity", "v3.ed.disposition", "v3.ed.critical_outcome", "v3.ed.return_72h", "v3.ed.primary_dx_organ",
    "v3.inpatient.death", "v3.inpatient.icu_after_24h", "v3.inpatient.non_home_discharge", "v3.inpatient.readmit_30d",
    "v3mm.cxr.chexpert_finding",
})


def _issue(code: str, *, loc: Iterable[str | int] = (), error_type: str | None = None) -> ValidationIssue:
    return ValidationIssue(severity="error", code=code, loc=list(loc)[:20], type=error_type)


def validation_issues(code: str, exc: ValidationError, *, prefix: Iterable[str | int] = ()) -> list[ValidationIssue]:
    safe = safe_validation_errors(exc)
    if not safe:
        return [_issue(code, loc=prefix, error_type="validation_error")]
    return [
        _issue(code, loc=[*prefix, *error["loc"]], error_type=error["type"])
        for error in safe
    ]


def _answer_strings(gold: GoldRecord, item: BenchmarkItem) -> list[str]:
    answer = gold.answer
    if isinstance(answer, ChoiceGold):
        if isinstance(item.criteria, ChoiceCriteria):
            labels = {option.id: option.label for option in item.criteria.options}
            return [labels[value] for value in [answer.option_id, *answer.acceptable_option_ids] if value in labels]
        return [answer.option_id]
    if isinstance(answer, (NoulGold, ScoreGold)):
        return []
    return []


def _policy_id_allowed(item: BenchmarkItem, policy_id: str) -> bool:
    if item.metadata.source_family.value == "mimic":
        return policy_id in {
            "investigation.lab_test_family",
            "medication.strict_family",
            "procedure.presence",
            "outcome.in_hospital_death",
            "follow_up.complete_readmission",
        } or policy_id in V3_MIMIC_POLICY_IDS
    return policy_id in ALLOWED_POLICY_IDS


def validate_item(item: BenchmarkItem, taxonomy: Taxonomy | None = None) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if taxonomy is not None:
        try:
            taxonomy.validate_cell(item.organ.value, item.task_type.value)
        except ValueError:
            issues.append(_issue("taxonomy.invalid_cell", loc=("organ", "task_type")))
    if item.metadata.gold_grade == GoldGrade.G3 and not item.metadata.reviewed:
        issues.append(_issue("gold.unreviewed_g3", loc=("metadata", "reviewed")))
    if (
        item.metadata.gold_grade in {GoldGrade.G1, GoldGrade.G2}
        and item.metadata.generation_method not in AUTOMATIC_GENERATION_METHODS
    ):
        issues.append(_issue("policy.generation_method", loc=("metadata", "generation_method")))
    for finding in scan_record(item.model_dump(mode="json")):
        issues.append(_issue(f"privacy.{finding.code}", loc=tuple(part for part in finding.path.removeprefix("$.").split(".") if part)))
    return issues


def validate_gold_pair(item: BenchmarkItem, gold: GoldRecord) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if item.item_id != gold.item_id:
        return [_issue("gold.item_id", loc=("item_id",))]
    if item.primitive.value != gold.answer.kind:
        issues.append(_issue("gold.primitive", loc=("answer", "kind")))
    if gold.grade != item.metadata.gold_grade:
        issues.append(_issue("gold.grade", loc=("grade",)))
    if gold.grade == GoldGrade.G3 and (not item.metadata.reviewed or not gold.reviewer):
        issues.append(_issue("gold.g3_review", loc=("reviewer",)))
    if gold.grade in {GoldGrade.G1, GoldGrade.G2}:
        required = {"policy_id": gold.policy_id, "rule_id": gold.rule_id, "rule_version": gold.rule_version}
        for field, value in required.items():
            if not isinstance(value, str) or not value.strip():
                issues.append(_issue(f"policy.{field}", loc=(field,)))
        if gold.policy_id and not _policy_id_allowed(item, gold.policy_id):
            issues.append(_issue("policy.policy_id_allowlist", loc=("policy_id",)))
        if gold.rule_version and gold.rule_version not in ALLOWED_RULE_VERSIONS:
            issues.append(_issue("policy.rule_version_allowlist", loc=("rule_version",)))
        if item.metadata.generation_method not in AUTOMATIC_GENERATION_METHODS:
            issues.append(_issue("policy.generation_method", loc=("metadata", "generation_method")))
        expected = POLICY_VERSIONS.get(item.metadata.generation_method)
        if expected is not None:
            expected_version, expected_policy = expected
            if gold.rule_version != expected_version or (expected_policy is not None and gold.policy_id != expected_policy):
                issues.append(_issue("policy.method_version_mismatch", loc=("rule_version", "policy_id")))
    if isinstance(gold.answer, ChoiceGold) and isinstance(item.criteria, ChoiceCriteria):
        option_ids = {option.id for option in item.criteria.options}
        answer_ids = {gold.answer.option_id, *gold.answer.acceptable_option_ids}
        if not answer_ids <= option_ids:
            issues.append(_issue("gold.choice", loc=("answer", "option_id")))
    if isinstance(gold.answer, ScoreGold) and isinstance(item.criteria, ScoreCriteria):
        minimum = item.criteria.levels[0].value
        maximum = item.criteria.levels[-1].value
        if not minimum <= gold.answer.value <= maximum:
            issues.append(_issue("gold.score", loc=("answer", "value")))
    for finding in detect_structural_leakage(item.state):
        issues.append(_issue(f"leakage.{finding.method}", loc=("state", finding.field)))
    public_fields = {"question": item.question, **{key: str(value) for key, value in item.state.items()}}
    for finding in detect_leakage(public_fields, _answer_strings(gold, item)):
        issues.append(_issue(f"leakage.{finding.method}", loc=(finding.field,)))
    return issues


def validate_policy_triplet(
    item: BenchmarkItem,
    gold: GoldRecord,
    private: PrivateProvenanceRecord,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if gold.grade not in {GoldGrade.G1, GoldGrade.G2}:
        return issues
    for field in ("policy_id", "rule_id", "rule_version"):
        gold_value = getattr(gold, field)
        private_value = getattr(private, field)
        if not isinstance(private_value, str) or not private_value.strip():
            issues.append(_issue(f"private.{field}", loc=(field,)))
        if gold_value != private_value:
            issues.append(_issue(f"policy.{field}_mismatch", loc=(field,)))
    return issues


def validate_files(
    item_path: str | Path,
    *,
    gold_path: str | Path | None = None,
    taxonomy: Taxonomy | None = None,
) -> ValidationReport:
    issues: list[ValidationIssue] = []
    items: dict[str, BenchmarkItem] = {}
    records_checked = 0
    for line_number, raw in enumerate(iter_jsonl(item_path), 1):
        records_checked += 1
        try:
            item = BenchmarkItem.model_validate(raw)
        except ValidationError as exc:
            issues.extend(validation_issues("schema.item", exc, prefix=("items", line_number)))
            continue
        if item.item_id in items:
            issues.append(_issue("duplicate.item_id", loc=("items", line_number)))
        items[item.item_id] = item
        issues.extend(validate_item(item, taxonomy))
    if gold_path is not None:
        gold_ids: set[str] = set()
        for line_number, raw in enumerate(iter_jsonl(gold_path), 1):
            try:
                gold = GoldRecord.model_validate(raw)
            except ValidationError as exc:
                issues.extend(validation_issues("schema.gold", exc, prefix=("gold", line_number)))
                continue
            if gold.item_id in gold_ids:
                issues.append(_issue("duplicate.gold_id", loc=("gold", line_number)))
            gold_ids.add(gold.item_id)
            item = items.get(gold.item_id)
            if item is None:
                issues.append(_issue("gold.orphan", loc=("gold", line_number)))
            else:
                issues.extend(validate_gold_pair(item, gold))
        if set(items) - gold_ids:
            issues.append(_issue("gold.missing", loc=("gold",)))
    return ValidationReport(
        valid=not any(issue.severity == "error" for issue in issues),
        records_checked=records_checked,
        issues=issues,
    )


def coverage_counts(items: Iterable[BenchmarkItem]) -> Mapping[tuple[str, str], int]:
    return dict(Counter((item.organ.value, item.task_type.value) for item in items))
