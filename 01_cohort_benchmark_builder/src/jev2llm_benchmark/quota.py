"""Deterministic quota calculation and balanced candidate selection."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from .schemas import BenchmarkItem, Difficulty, Primitive
from .taxonomy import Taxonomy

T = TypeVar("T", bound=BenchmarkItem)
Cell = tuple[str, str]


@dataclass(frozen=True, slots=True)
class QuotaConfig:
    default_target: int = 100
    max_per_cell: int = 300
    priority_cells: Mapping[Cell, int] = field(default_factory=dict)
    primitive_ratios: Mapping[Primitive, float] = field(
        default_factory=lambda: {Primitive.CHOICE: 0.45, Primitive.NOUL: 0.35, Primitive.SCORE: 0.20}
    )
    difficulty_ratios: Mapping[Difficulty, float] = field(
        default_factory=lambda: {Difficulty.EASY: 0.30, Difficulty.MEDIUM: 0.45, Difficulty.HARD: 0.25}
    )
    source_mix: Mapping[str, float] = field(default_factory=lambda: {"mimic": 0.60, "pmc_patients": 0.40})
    max_per_cluster: int = 3
    seed: int = 1729

    def __post_init__(self) -> None:
        if self.default_target < 0 or self.max_per_cell <= 0 or self.max_per_cluster <= 0:
            raise ValueError("quota and cluster limits must be positive")
        for name, ratios in (
            ("primitive", self.primitive_ratios),
            ("difficulty", self.difficulty_ratios),
            ("source mix", self.source_mix),
        ):
            if not ratios or any(value < 0 for value in ratios.values()):
                raise ValueError(f"{name} ratios must be non-negative")
            if abs(sum(ratios.values()) - 1.0) > 1e-6:
                raise ValueError(f"{name} ratios must sum to 1")
        if any(value < 0 or value > self.max_per_cell for value in self.priority_cells.values()):
            raise ValueError("priority cell targets must be within max_per_cell")

    def target_for(self, cell: Cell) -> int:
        return min(self.max_per_cell, max(0, int(self.priority_cells.get(cell, self.default_target))))


@dataclass(frozen=True, slots=True)
class SelectionReport:
    requested: int
    selected: int
    by_cell: Mapping[Cell, int]
    shortages: Mapping[Cell, int]
    by_primitive: Mapping[str, int]
    by_difficulty: Mapping[str, int]


def quota_plan(taxonomy: Taxonomy, config: QuotaConfig) -> dict[Cell, int]:
    return {cell.key: config.target_for(cell.key) for cell in taxonomy.cells()}


def _stable_rank(item: BenchmarkItem, seed: int) -> tuple[float, str]:
    digest = hashlib.sha256(f"{seed}:{item.item_id}".encode()).hexdigest()
    jitter = int(digest[:12], 16) / float(16**12)
    return (-item.metadata.quality_score, f"{jitter:0.12f}:{item.item_id}")


def _targets(total: int, ratios: Mapping[object, float]) -> dict[object, int]:
    raw = {key: total * value for key, value in ratios.items()}
    result = {key: int(value) for key, value in raw.items()}
    remainder = total - sum(result.values())
    for key in sorted(raw, key=lambda item: (raw[item] - result[item]), reverse=True)[:remainder]:
        result[key] += 1
    return result


def _select_cell(items: Sequence[BenchmarkItem], target: int, config: QuotaConfig) -> list[BenchmarkItem]:
    ordered = sorted(items, key=lambda item: _stable_rank(item, config.seed))
    primitive_targets = _targets(target, config.primitive_ratios)
    difficulty_targets = _targets(target, config.difficulty_ratios)
    primitive_counts: Counter[Primitive] = Counter()
    difficulty_counts: Counter[Difficulty] = Counter()
    cluster_counts: Counter[str] = Counter()
    selected: list[BenchmarkItem] = []

    def eligible(item: BenchmarkItem, strict: bool) -> bool:
        if cluster_counts[item.metadata.cluster_id] >= config.max_per_cluster:
            return False
        if strict and primitive_counts[item.primitive] >= primitive_targets.get(item.primitive, target):
            return False
        if strict and difficulty_counts[item.metadata.difficulty] >= difficulty_targets.get(item.metadata.difficulty, target):
            return False
        return True

    for strict in (True, False):
        for item in ordered:
            if len(selected) >= target:
                break
            if item in selected or not eligible(item, strict):
                continue
            selected.append(item)
            primitive_counts[item.primitive] += 1
            difficulty_counts[item.metadata.difficulty] += 1
            cluster_counts[item.metadata.cluster_id] += 1
    return selected


def select_by_quota(
    candidates: Iterable[BenchmarkItem], taxonomy: Taxonomy, config: QuotaConfig
) -> tuple[list[BenchmarkItem], SelectionReport]:
    grouped: dict[Cell, list[BenchmarkItem]] = defaultdict(list)
    for item in candidates:
        organ = item.organ.value
        task_type = item.task_type.value
        taxonomy.validate_cell(organ, task_type)
        grouped[(organ, task_type)].append(item)
    plan = quota_plan(taxonomy, config)
    selected: list[BenchmarkItem] = []
    by_cell: dict[Cell, int] = {}
    shortages: dict[Cell, int] = {}
    for cell, target in plan.items():
        chosen = _select_cell(grouped.get(cell, []), target, config)
        selected.extend(chosen)
        by_cell[cell] = len(chosen)
        if len(chosen) < target:
            shortages[cell] = target - len(chosen)
    return selected, SelectionReport(
        requested=sum(plan.values()),
        selected=len(selected),
        by_cell=by_cell,
        shortages=shortages,
        by_primitive=dict(Counter(item.primitive.value for item in selected)),
        by_difficulty=dict(Counter(item.metadata.difficulty.value for item in selected)),
    )
