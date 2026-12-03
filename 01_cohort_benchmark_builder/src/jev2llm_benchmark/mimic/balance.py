"""Fixed-seed balanced MIMIC cohort and candidate reservoir sampling."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, TypeVar

from ..schemas import OrganSystem, TaskType
from .candidates import Candidate
from .cohort import AdmissionRecord
from .icd import DiagnosisLabel

T = TypeVar("T")
Cell = tuple[str, str]
Stratum = tuple[str, str]

HIGH_RISK_SCENARIOS: tuple[str, ...] = ("acs", "stroke", "sepsis", "adverse_drug_event")
# These task types have no auto-publishable G2 rule in the deterministic generator.
UNSUPPORTED_TASK_TYPES: tuple[str, ...] = (
    "screening_risk",
    "diagnosis",
    "differential_diagnosis",
    "adverse_event_complication",
)


def _seed_for(seed: int, *parts: str) -> int:
    digest = hashlib.sha256("\0".join((str(seed), *parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class Reservoir:
    """A conventional bounded reservoir with an isolated deterministic RNG."""

    def __init__(self, size: int, *, seed: int) -> None:
        if size <= 0:
            raise ValueError("reservoir size must be positive")
        self.size = size
        self.seen = 0
        self.values: list[Any] = []
        self._rng = random.Random(seed)

    def offer(self, value: T) -> None:
        self.seen += 1
        if len(self.values) < self.size:
            self.values.append(value)
            return
        selected = self._rng.randrange(self.seen)
        if selected < self.size:
            self.values[selected] = value


@dataclass(frozen=True, slots=True)
class CohortBalance:
    admission_ids: frozenset[str]
    report: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CandidateBalance:
    candidates: tuple[Candidate, ...]
    report: dict[str, Any]


def reservoir_sample(values: Iterable[T], *, size: int, seed: int) -> tuple[T, ...]:
    reservoir = Reservoir(size, seed=seed)
    for value in values:
        reservoir.offer(value)
    return tuple(reservoir.values)


def _primary_organ(diagnoses: Iterable[DiagnosisLabel]) -> str:
    return next((diagnosis.organ for diagnosis in diagnoses if diagnosis.organ), "")


def select_balanced_admissions(
    admissions: Mapping[str, AdmissionRecord],
    diagnoses: Mapping[str, tuple[DiagnosisLabel, ...]] | Iterable[tuple[str, tuple[DiagnosisLabel, ...]]],
    *,
    per_organ: int,
    per_scenario: int,
    seed: int,
) -> CohortBalance:
    """Select a bounded union of per-organ and high-risk-scenario reservoirs."""

    if per_organ <= 0 or per_scenario <= 0:
        raise ValueError("per_organ and per_scenario must be positive")
    strata: tuple[Stratum, ...] = tuple(("organ", organ.value) for organ in OrganSystem) + tuple(
        ("scenario", scenario) for scenario in HIGH_RISK_SCENARIOS
    )
    reservoirs = {
        stratum: Reservoir(
            per_organ if stratum[0] == "organ" else per_scenario,
            seed=_seed_for(seed, *stratum),
        )
        for stratum in strata
    }
    diagnosis_items = diagnoses.items() if isinstance(diagnoses, Mapping) else diagnoses
    for admission_key, labels in diagnosis_items:
        if admission_key not in admissions:
            continue
        organ = _primary_organ(labels)
        if organ:
            reservoirs[("organ", organ)].offer(admission_key)
        scenarios = {scenario for diagnosis in labels for scenario in diagnosis.scenarios}
        for scenario in sorted(scenarios.intersection(HIGH_RISK_SCENARIOS)):
            reservoirs[("scenario", scenario)].offer(admission_key)

    selected = frozenset(str(value) for reservoir in reservoirs.values() for value in reservoir.values)
    coverage: dict[str, Any] = {}
    shortages: list[dict[str, Any]] = []
    for stratum in strata:
        reservoir = reservoirs[stratum]
        target = per_organ if stratum[0] == "organ" else per_scenario
        selected_count = len(reservoir.values)
        shortage = target - selected_count
        key = f"{stratum[0]}/{stratum[1]}"
        coverage[key] = {
            "eligible_seen": reservoir.seen,
            "selected": selected_count,
            "target": target,
            "shortage": shortage,
        }
        if shortage:
            shortages.append({"kind": stratum[0], "name": stratum[1], **coverage[key]})
    patient_counts = Counter(admissions[hadm].subject_key for hadm in selected)
    return CohortBalance(
        admission_ids=selected,
        report={
            "seed": seed,
            "per_organ": per_organ,
            "per_scenario": per_scenario,
            "selected_unique_admissions": len(selected),
            "selected_unique_patients": len(patient_counts),
            "cluster_concentration": _concentration(patient_counts),
            "coverage": coverage,
            "shortage_strata": len(shortages),
            "shortages": shortages,
        },
    )


def _state_tokens(state: Mapping[str, Any]) -> frozenset[str]:
    canonical = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).casefold()
    return frozenset(re.findall(r"[a-z0-9_.+-]+", canonical))


def _near_duplicate_state(
    candidate: Candidate,
    selected_states: list[tuple[frozenset[str], str]],
    *,
    threshold: float,
) -> bool:
    tokens = _state_tokens(candidate.state)
    # Empty/minimal states do not carry enough clinical content for a meaningful
    # near-duplicate judgment; exact cross-task identity is still capped separately.
    if len(tokens) < 4:
        return False
    for other_tokens, other_task in selected_states:
        if other_task == candidate.task_type or len(other_tokens) < 4:
            continue
        union = len(tokens | other_tokens)
        similarity = len(tokens & other_tokens) / union if union else 1.0
        if similarity >= threshold:
            return True
    return False


def _candidate_rank(candidate: Candidate, seed: int) -> bytes:
    state = json.dumps(candidate.state, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    payload = "\0".join(
        (str(seed), candidate.subject_key, candidate.admission_key, candidate.organ, candidate.task_type, candidate.scenario, state)
    )
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _concentration(counts: Counter[str]) -> dict[str, Any]:
    total = sum(counts.values())
    ordered = sorted(counts.items(), key=lambda value: (-value[1], value[0]))
    return {
        "clusters": len(counts),
        "max_items": ordered[0][1] if ordered else 0,
        "max_share": (ordered[0][1] / total) if ordered and total else 0.0,
        "top_clusters": [{"cluster": key, "items": count, "share": count / total} for key, count in ordered[:10]] if total else [],
    }


def balance_candidates(
    candidates: Iterable[Candidate],
    *,
    per_cell: int,
    seed: int,
    max_per_patient: int = 8,
    max_per_cell_patient: int = 2,
    max_per_admission: int = 4,
    max_same_state_across_tasks: int = 1,
    state_similarity_threshold: float = 0.98,
) -> CandidateBalance:
    """Select fixed-seed per-cell reservoirs subject to patient, admission, state, and class constraints."""

    limits = (per_cell, max_per_patient, max_per_cell_patient, max_per_admission, max_same_state_across_tasks)
    if any(value <= 0 for value in limits):
        raise ValueError("per_cell and concentration limits must be positive")
    if not 0.0 <= state_similarity_threshold <= 1.0:
        raise ValueError("state_similarity_threshold must be between 0 and 1")

    cells = tuple((organ.value, task.value) for organ in OrganSystem for task in TaskType)
    pool_size = max(64, per_cell * 8)
    reservoirs: dict[tuple[Cell, str], Reservoir] = {}
    generated_by_scenario: Counter[str] = Counter()
    generated_by_organ: Counter[str] = Counter()
    generated_by_task: Counter[str] = Counter()
    eligible_by_cell: Counter[Cell] = Counter()
    class_seen: dict[Cell, Counter[str]] = defaultdict(Counter)

    for candidate in candidates:
        cell = (candidate.organ, candidate.task_type)
        if cell not in cells:
            continue
        outcome_class = candidate.outcome_class or "unstratified"
        key = (cell, outcome_class)
        if key not in reservoirs:
            reservoirs[key] = Reservoir(pool_size, seed=_seed_for(seed, *cell, outcome_class))
        reservoirs[key].offer(candidate)
        eligible_by_cell[cell] += 1
        class_seen[cell][outcome_class] += 1
        generated_by_organ[candidate.organ] += 1
        generated_by_task[candidate.task_type] += 1
        generated_by_scenario[candidate.scenario] += 1

    patient_counts: Counter[str] = Counter()
    admission_counts: Counter[str] = Counter()
    cell_patient_counts: dict[Cell, Counter[str]] = defaultdict(Counter)
    selected_states: list[tuple[frozenset[str], str]] = []
    selected_state_tasks: dict[str, set[str]] = defaultdict(set)
    cap_rejections: Counter[str] = Counter()
    selected_by_cell: dict[Cell, list[Candidate]] = defaultdict(list)
    selected_classes: dict[Cell, Counter[str]] = defaultdict(Counter)

    def state_key(candidate: Candidate) -> str:
        canonical = json.dumps(candidate.state, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def can_select(candidate: Candidate, cell: Cell) -> bool:
        if patient_counts[candidate.subject_key] >= max_per_patient:
            cap_rejections["max_per_patient"] += 1
            return False
        if cell_patient_counts[cell][candidate.subject_key] >= max_per_cell_patient:
            cap_rejections["max_per_cell_patient"] += 1
            return False
        if admission_counts[candidate.admission_key] >= max_per_admission:
            cap_rejections["max_per_admission"] += 1
            return False
        key = state_key(candidate)
        prior_tasks = selected_state_tasks[key]
        if candidate.task_type not in prior_tasks and len(prior_tasks) >= max_same_state_across_tasks:
            cap_rejections["same_state_across_tasks"] += 1
            return False
        if _near_duplicate_state(candidate, selected_states, threshold=state_similarity_threshold):
            cap_rejections["near_duplicate_state_across_tasks"] += 1
            return False
        return True

    def take_from(pool: list[Candidate], cell: Cell, outcome_class: str) -> Candidate | None:
        while pool:
            candidate = pool.pop(0)
            if not can_select(candidate, cell):
                continue
            selected_by_cell[cell].append(candidate)
            selected_classes[cell][outcome_class] += 1
            patient_counts[candidate.subject_key] += 1
            admission_counts[candidate.admission_key] += 1
            cell_patient_counts[cell][candidate.subject_key] += 1
            selected_state_tasks[state_key(candidate)].add(candidate.task_type)
            selected_states.append((_state_tokens(candidate.state), candidate.task_type))
            return candidate
        return None

    def undo(candidate: Candidate, cell: Cell, outcome_class: str) -> None:
        selected_by_cell[cell].remove(candidate)
        selected_classes[cell][outcome_class] -= 1
        patient_counts[candidate.subject_key] -= 1
        admission_counts[candidate.admission_key] -= 1
        cell_patient_counts[cell][candidate.subject_key] -= 1
        selected_states.remove((_state_tokens(candidate.state), candidate.task_type))
        key = state_key(candidate)
        selected_state_tasks[key] = {
            task for tokens, task in selected_states if tokens == _state_tokens(candidate.state)
        }

    for cell in cells:
        pools: dict[str, list[Candidate]] = {}
        for outcome_class in ("positive", "negative", "unstratified"):
            reservoir = reservoirs.get((cell, outcome_class))
            pools[outcome_class] = sorted(
                reservoir.values if reservoir else [],
                key=lambda candidate: _candidate_rank(candidate, _seed_for(seed, *cell, outcome_class)),
            )
        binary_seen = class_seen[cell]["positive"] + class_seen[cell]["negative"]
        if binary_seen:
            # When both classes exist, force representation of both. A one-class
            # source remains visible as an explicit shortage instead of being hidden.
            if class_seen[cell]["positive"] and class_seen[cell]["negative"] and per_cell >= 2:
                positive = take_from(pools["positive"], cell, "positive")
                negative = take_from(pools["negative"], cell, "negative")
                if positive is None or negative is None:
                    if positive is not None:
                        undo(positive, cell, "positive")
                    if negative is not None:
                        undo(negative, cell, "negative")
                    continue
            while len(selected_by_cell[cell]) < per_cell:
                available = [outcome for outcome in ("positive", "negative") if pools[outcome]]
                if not available:
                    break
                outcome = min(available, key=lambda value: (selected_classes[cell][value], value))
                if not take_from(pools[outcome], cell, outcome):
                    continue
        else:
            while len(selected_by_cell[cell]) < per_cell and take_from(pools["unstratified"], cell, "unstratified"):
                pass

    output = tuple(candidate for cell in cells for candidate in selected_by_cell[cell])
    selected_by_organ = Counter(candidate.organ for candidate in output)
    selected_by_task = Counter(candidate.task_type for candidate in output)
    selected_by_scenario = Counter(candidate.scenario for candidate in output)
    coverage: dict[str, Any] = {}
    shortages: list[dict[str, Any]] = []
    class_support: dict[str, Any] = {}
    for cell in cells:
        selected_count = len(selected_by_cell[cell])
        shortage = per_cell - selected_count
        key = f"{cell[0]}/{cell[1]}"
        reason = None
        if cell[1] in UNSUPPORTED_TASK_TYPES:
            reason = "unsupported_no_auto_publishable_g2_rule"
        elif class_seen[cell]["positive"] + class_seen[cell]["negative"] and (
            not class_seen[cell]["positive"] or not class_seen[cell]["negative"]
        ):
            reason = "insufficient_outcome_class_support"
        elif shortage:
            reason = "insufficient_eligible_after_caps"
        coverage[key] = {
            "eligible_seen": eligible_by_cell[cell],
            "selected": selected_count,
            "target": per_cell,
            "shortage": shortage,
            **({"reason": reason} if reason else {}),
        }
        if class_seen[cell]["positive"] + class_seen[cell]["negative"]:
            class_shortage = {
                outcome: max(0, 1 - selected_classes[cell][outcome])
                for outcome in ("positive", "negative")
            }
            class_support[key] = {
                "eligible": dict(sorted(class_seen[cell].items())),
                "selected": dict(sorted(selected_classes[cell].items())),
                "shortage": class_shortage,
            }
        if shortage:
            shortages.append({"organ": cell[0], "task_type": cell[1], **coverage[key]})

    per_cell_concentration = {
        f"{cell[0]}/{cell[1]}": _concentration(Counter(candidate.subject_key for candidate in selected_by_cell[cell]))
        for cell in cells
        if selected_by_cell[cell]
    }
    return CandidateBalance(
        candidates=output,
        report={
            "seed": seed,
            "per_cell": per_cell,
            "limits": {
                "max_per_patient": max_per_patient,
                "max_per_cell_patient": max_per_cell_patient,
                "max_per_admission": max_per_admission,
                "max_same_state_across_tasks": max_same_state_across_tasks,
                "state_similarity_threshold": state_similarity_threshold,
            },
            "selected_total": len(output),
            "unsupported_task_types": list(UNSUPPORTED_TASK_TYPES),
            "generated_distribution": {
                "organ": dict(sorted(generated_by_organ.items())),
                "task_type": dict(sorted(generated_by_task.items())),
                "scenario": dict(sorted(generated_by_scenario.items())),
            },
            "selected_distribution": {
                "organ": dict(sorted(selected_by_organ.items())),
                "task_type": dict(sorted(selected_by_task.items())),
                "scenario": dict(sorted(selected_by_scenario.items())),
            },
            "cluster_concentration": {
                "overall": _concentration(patient_counts),
                "per_cell": per_cell_concentration,
            },
            "max_share": _concentration(patient_counts)["max_share"],
            "cap_rejections": dict(sorted(cap_rejections.items())),
            "class_support": class_support,
            "coverage": coverage,
            "shortage_cells": len(shortages),
            "shortages": shortages,
        },
    )
