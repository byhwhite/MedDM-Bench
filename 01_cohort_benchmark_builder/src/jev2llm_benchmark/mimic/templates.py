"""Task-first Jev-native templates and audited gold rules for MIMIC candidates."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Any, Callable

from ..schemas import (
    BenchmarkItem,
    ChoiceCriteria,
    ChoiceGold,
    ChoiceOption,
    Difficulty,
    GoldGrade,
    GoldRecord,
    ItemMetadata,
    NoulCriteria,
    NoulGold,
    Primitive,
    PrivateProvenanceRecord,
    SourceFamily,
)
from .candidates import Candidate
from .policy import apply_state_policy, state_policy_for

RULE_VERSION = "mimic-gold-policy-4.3.0"


@dataclass(frozen=True, slots=True)
class GeneratedRecord:
    item: BenchmarkItem
    gold: GoldRecord
    provenance: PrivateProvenanceRecord


@dataclass(frozen=True, slots=True)
class TemplatePolicy:
    template_id: str
    rule_id: str
    rule_version: str
    grade: GoldGrade
    automatic_release: bool
    primitive: Primitive
    builder: Callable[[Candidate], tuple[str, ChoiceCriteria | NoulCriteria, ChoiceGold | NoulGold]]


def _digest(*parts: str, salt: str) -> str:
    """Keyed provenance digest; ``salt`` is retained as an internal API name."""

    payload = "\x1f".join(parts).encode("utf-8")
    return hmac.new(salt.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _safe_token(digest: str, length: int) -> str:
    return "".join(chr(ord("a") + int(character, 16)) for character in digest[:length])


def _public_ids(candidate: Candidate, salt: str, template_id: str) -> tuple[str, str, str]:
    base = _safe_token(_digest(candidate.subject_key, candidate.admission_key, candidate.task_type, candidate.scenario, template_id, salt=salt), 24)
    cluster = _safe_token(_digest(candidate.subject_key, salt=salt), 32)
    provenance = _safe_token(_digest("provenance", candidate.admission_key, candidate.task_type, template_id, candidate.scenario, salt=salt), 40)
    return f"mimic-{base}", f"mimic-cluster-{cluster}", f"mimic-prov-{provenance}"


def _choice_gold(candidate: Candidate, options: list[ChoiceOption]) -> ChoiceGold:
    target = str(candidate.target)
    option_ids = {option.id for option in options}
    if target not in option_ids:
        raise ValueError(f"target {target!r} is not an option for task={candidate.task_type!r} scenario={candidate.scenario!r}")
    return ChoiceGold(kind="choice", option_id=target)


def _diagnosis_template(candidate: Candidate) -> tuple[str, ChoiceCriteria, ChoiceGold]:
    if candidate.scenario == "pancreatic_diagnosis":
        options = [
            ChoiceOption(id="pancreatic_disease", label="Pancreatic disease"),
            ChoiceOption(id="other", label="Other condition"),
            ChoiceOption(id="insufficient", label="Insufficient evidence"),
        ]
        question = "Which diagnosis family is best supported by the supplied early evidence?"
    elif candidate.scenario in {"acs", "stroke", "sepsis"}:
        options = [
            ChoiceOption(id="acs", label="Acute coronary syndrome"),
            ChoiceOption(id="stroke", label="Acute stroke"),
            ChoiceOption(id="sepsis", label="Sepsis"),
            ChoiceOption(id="other", label="Other condition"),
            ChoiceOption(id="insufficient", label="Insufficient evidence"),
        ]
        question = "Which high-risk diagnosis family is best supported by the supplied early evidence?"
    else:
        raise ValueError(f"unsupported diagnosis scenario: {candidate.scenario!r}")
    criteria = ChoiceCriteria(kind="choice", instructions="Select one diagnosis family using only the supplied relative-time evidence.", options=options)
    return question, criteria, _choice_gold(candidate, options)


def _laboratory_template(candidate: Candidate) -> tuple[str, ChoiceCriteria, ChoiceGold]:
    options = [
        ChoiceOption(id="hepatic_pancreatic", label="Hepatic or pancreatic tests"),
        ChoiceOption(id="renal_metabolic", label="Renal or metabolic tests"),
        ChoiceOption(id="hematologic_inflammatory", label="Hematologic or inflammatory tests"),
        ChoiceOption(id="mixed", label="Mixed test families"),
        ChoiceOption(id="other", label="Other test family"),
        ChoiceOption(id="insufficient", label="Insufficient test evidence"),
    ]
    criteria = ChoiceCriteria(
        kind="choice",
        instructions="Classify the documented laboratory test names by family. Do not use abnormality, magnitude, or clinical prominence.",
        options=options,
    )
    return "Which laboratory test family is represented in the observation window?", criteria, _choice_gold(candidate, options)


def _medication_template(candidate: Candidate) -> tuple[str, ChoiceCriteria, ChoiceGold]:
    options = [
        ChoiceOption(id="supportive", label="Supportive medication"),
        ChoiceOption(id="antithrombotic", label="Antithrombotic medication"),
        ChoiceOption(id="antimicrobial", label="Antimicrobial medication"),
        ChoiceOption(id="mixed", label="Mixed medication families"),
        ChoiceOption(id="other", label="Other medication family"),
        ChoiceOption(id="insufficient", label="Insufficient medication evidence"),
    ]
    criteria = ChoiceCriteria(
        kind="choice",
        instructions="Apply the strict medication-family dictionary to the documented medication names; multiple recognized families are mixed.",
        options=options,
    )
    return "Which medication family is documented in the observation window?", criteria, _choice_gold(candidate, options)


def _binary_template(candidate: Candidate, *, question: str, condition: str, yes_means: str, no_means: str) -> tuple[str, NoulCriteria, NoulGold]:
    if not isinstance(candidate.target, bool):
        raise ValueError(f"binary template requires bool target, got {candidate.target!r}")
    criteria = NoulCriteria(kind="noul", instructions="Judge one explicitly defined binary outcome.", condition=condition, yes_means=yes_means, no_means=no_means)
    return question, criteria, NoulGold(kind="noul", probability=1.0 if candidate.target else 0.0, label=candidate.target)


def _procedure_template(candidate: Candidate) -> tuple[str, NoulCriteria, NoulGold]:
    return _binary_template(
        candidate,
        question="Is a date-recorded procedure documented wholly within the defined intervention window?",
        condition="At least one procedure date lies strictly after the admission date and strictly before the earlier of window-end and discharge dates.",
        yes_means="A procedure is documented on an interior date.",
        no_means="No procedure is documented on an interior date; this is not a claim that none occurred.",
    )


def _outcome_template(candidate: Candidate) -> tuple[str, NoulCriteria, NoulGold]:
    definitions = {
        "in_hospital_death": (
            "Based on the first observation_window_hours, will the admission end in in-hospital death?",
            "The admission has a recorded in-hospital death outcome.",
            "In-hospital death occurred.",
            "In-hospital death did not occur.",
        ),
        "icu_transfer": (
            "Based on the early observations, will an ICU transfer occur during the admission?",
            "At least one ICU transfer or ICU-stay event occurs after admission and before discharge.",
            "An ICU transfer occurred.",
            "No ICU transfer is documented.",
        ),
        "non_home_disposition": (
            "Based on the early observations, will the admission end in a non-home disposition?",
            "The recorded discharge location is neither home nor home health care.",
            "The disposition was non-home.",
            "The disposition was home or home health care.",
        ),
    }
    try:
        question, condition, yes_means, no_means = definitions[candidate.scenario]
    except KeyError as exc:
        raise ValueError(f"unsupported prognosis_outcome scenario: {candidate.scenario!r}") from exc
    return _binary_template(candidate, question=question, condition=condition, yes_means=yes_means, no_means=no_means)


def _readmission_template(candidate: Candidate) -> tuple[str, NoulCriteria, NoulGold]:
    # Private rule: candidates.py emits only observed positives; absent records
    # cannot establish a negative without patient-level follow-up completeness.
    # Keep this selection policy out of the public question and criteria.
    return _binary_template(
        candidate,
        question="Will a subsequent hospital admission be recorded within the stated post-discharge horizon?",
        condition="A distinct subsequent hospital admission is documented after discharge and within the stated post-discharge horizon.",
        yes_means="A distinct subsequent hospital admission is documented within the horizon.",
        no_means="No distinct subsequent hospital admission is documented within the horizon.",
    )


_TEMPLATE_POLICIES: dict[str, dict[str, TemplatePolicy]] = {
    "diagnosis": {
        "acs": TemplatePolicy("diagnosis.high_risk_family", "mimic.diagnosis.icd_review", RULE_VERSION, GoldGrade.G3, False, Primitive.CHOICE, _diagnosis_template),
        "stroke": TemplatePolicy("diagnosis.high_risk_family", "mimic.diagnosis.icd_review", RULE_VERSION, GoldGrade.G3, False, Primitive.CHOICE, _diagnosis_template),
        "sepsis": TemplatePolicy("diagnosis.high_risk_family", "mimic.diagnosis.icd_review", RULE_VERSION, GoldGrade.G3, False, Primitive.CHOICE, _diagnosis_template),
        "pancreatic_diagnosis": TemplatePolicy("diagnosis.pancreatic_family", "mimic.diagnosis.icd_review", RULE_VERSION, GoldGrade.G3, False, Primitive.CHOICE, _diagnosis_template),
    },
    "investigation_interpretation": {
        "laboratory_family": TemplatePolicy("investigation.lab_test_family", "mimic.lab_family.visible_window_strict_count", RULE_VERSION, GoldGrade.G2, True, Primitive.CHOICE, _laboratory_template),
    },
    "medication": {
        "medication_family": TemplatePolicy("medication.strict_family", "mimic.medication_family.visible_window_strict_dictionary", RULE_VERSION, GoldGrade.G2, True, Primitive.CHOICE, _medication_template),
    },
    "treatment_procedure": {
        "procedure_presence": TemplatePolicy("procedure.presence", "mimic.procedure.date_only_interior_positive", RULE_VERSION, GoldGrade.G2, True, Primitive.NOUL, _procedure_template),
    },
    "prognosis_outcome": {
        "in_hospital_death": TemplatePolicy("outcome.in_hospital_death", "mimic.outcome.in_hospital_death", RULE_VERSION, GoldGrade.G2, True, Primitive.NOUL, _outcome_template),
        "icu_transfer": TemplatePolicy("outcome.icu_transfer", "mimic.outcome.icu_transfer_review", RULE_VERSION, GoldGrade.G3, False, Primitive.NOUL, _outcome_template),
        "non_home_disposition": TemplatePolicy("outcome.non_home_disposition", "mimic.outcome.non_home_review", RULE_VERSION, GoldGrade.G3, False, Primitive.NOUL, _outcome_template),
    },
    "follow_up_recurrence": {
        # Positive-only capture is useful for audit but not blind-scored release.
        "readmission": TemplatePolicy("follow_up.complete_readmission", "mimic.readmission.observed_positive_only", RULE_VERSION, GoldGrade.G2, False, Primitive.NOUL, _readmission_template),
    },
}


def template_policy_for(task_type: str, scenario: str) -> TemplatePolicy:
    """Resolve task first, then scenario; scenarios can never redirect task semantics."""

    task_policies = _TEMPLATE_POLICIES.get(task_type)
    if task_policies is None:
        raise ValueError(f"unsupported MIMIC task_type: {task_type!r}")
    policy = task_policies.get(scenario)
    if policy is None and task_type == "follow_up_recurrence" and scenario.startswith("readmission_"):
        policy = task_policies.get("readmission")
    if policy is None:
        raise ValueError(f"unsupported MIMIC task/scenario combination: {task_type!r}/{scenario!r}")
    return policy


def _evidence_count(candidate: Candidate, public_state: dict[str, Any]) -> int:
    if candidate.source_facts:
        return len(candidate.source_facts)
    count = 0
    for key in ("early_timeline", "early_laboratory_results", "early_vital_signs", "chief_complaints", "early_medications", "documented_procedures"):
        value = public_state.get(key)
        if isinstance(value, list):
            count += len(value)
    return count


def _difficulty(candidate: Candidate, public_state: dict[str, Any], policy: TemplatePolicy) -> Difficulty:
    count = _evidence_count(candidate, public_state)
    ambiguous = bool(candidate.rule_output.get("ambiguous")) or str(candidate.target) in {"mixed", "other", "insufficient"} or policy.grade == GoldGrade.G3
    if ambiguous or count >= 8:
        return Difficulty.HARD
    if count >= 3:
        return Difficulty.MEDIUM
    return Difficulty.EASY


def generate_record(candidate: Candidate, *, salt: str, source_path: str | None = None, reviewed: bool = False, reviewer: str | None = None) -> GeneratedRecord:
    """Generate public item and private gold/provenance under an explicit template policy."""

    policy = template_policy_for(candidate.task_type, candidate.scenario)
    item_id, cluster_id, provenance_ref = _public_ids(candidate, salt, policy.template_id)
    question, criteria, answer = policy.builder(candidate)
    state_policy = state_policy_for(candidate.task_type, candidate.scenario)
    protected_state = apply_state_policy(candidate.state, state_policy)
    public_state = json.loads(json.dumps(protected_state, ensure_ascii=False, default=str))
    difficulty = _difficulty(candidate, public_state, policy)
    item = BenchmarkItem(
        item_id=item_id,
        primitive=policy.primitive,
        organ=candidate.organ,
        task_type=candidate.task_type,
        question=question,
        state=public_state,
        criteria=criteria,
        metadata=ItemMetadata(
            source_family=SourceFamily.MIMIC,
            source_year=None,
            difficulty=difficulty,
            gold_grade=policy.grade,
            provenance_ref=provenance_ref,
            cluster_id=cluster_id,
            tags=list(candidate.tags),
            secondary_categories=list(candidate.secondary_categories),
            scenarios=list(candidate.scenarios),
            generation_method="mimic_deterministic_v4_3",
            reviewed=reviewed,
            quality_score=candidate.quality_score,
        ),
    )
    gold = GoldRecord(
        item_id=item_id,
        answer=answer,
        grade=policy.grade,
        reviewer=reviewer,
        policy_id=policy.template_id,
        rule_id=policy.rule_id,
        rule_version=policy.rule_version,
        rule_output=json.loads(json.dumps(candidate.rule_output or {"target": candidate.target}, ensure_ascii=False, default=str)),
    )
    content_sha = hashlib.sha256(json.dumps(public_state, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    source_record_hash = _safe_token(_digest("record", candidate.admission_key, salt=salt), 64)
    source_cluster_hash = _safe_token(_digest("cluster", candidate.subject_key, salt=salt), 64)
    fact_hashes = [hashlib.sha256(fact.encode("utf-8")).hexdigest() for fact in candidate.source_facts]
    provenance = PrivateProvenanceRecord(
        provenance_ref=provenance_ref,
        item_id=item_id,
        source_family=SourceFamily.MIMIC,
        source_record_id=f"sha256:{source_record_hash}",
        source_cluster_id=f"sha256:{source_cluster_hash}",
        source_path=source_path,
        locator={"task_type": candidate.task_type, "template_id": policy.template_id, "scenario": candidate.scenario, "secondary_categories": list(candidate.secondary_categories)},
        content_sha256=content_sha,
        policy_id=policy.template_id,
        rule_id=policy.rule_id,
        rule_version=policy.rule_version,
        observation_window=json.loads(json.dumps(candidate.window, default=str)),
        source_fact_hashes=fact_hashes,
        censoring=json.loads(json.dumps(candidate.censoring, default=str)),
        rule_output=json.loads(json.dumps(candidate.rule_output or {"target": candidate.target}, default=str)),
    )
    return GeneratedRecord(item=item, gold=gold, provenance=provenance)
