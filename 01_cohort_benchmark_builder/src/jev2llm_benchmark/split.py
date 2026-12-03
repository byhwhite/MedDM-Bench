"""Unified-set cluster-aware deduplication and sampling; intentionally creates no splits."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .dedup import DedupStats, deduplicate
from .quota import QuotaConfig, SelectionReport, select_by_quota
from .schemas import BenchmarkItem
from .taxonomy import Taxonomy


@dataclass(frozen=True, slots=True)
class UnifiedSelectionResult:
    items: tuple[BenchmarkItem, ...]
    dedup: DedupStats
    quota: SelectionReport
    split_name: str = "benchmark"


def build_unified_set(
    candidates: Iterable[BenchmarkItem],
    taxonomy: Taxonomy,
    quota_config: QuotaConfig,
    *,
    near_threshold: float = 0.9,
) -> UnifiedSelectionResult:
    deduplicated, dedup_stats = deduplicate(
        candidates,
        text_key=lambda item: f"{item.question}\n{item.state}",
        cluster_key=lambda item: item.metadata.cluster_id,
        max_per_cluster=quota_config.max_per_cluster,
        near_threshold=near_threshold,
    )
    selected, quota_report = select_by_quota(deduplicated, taxonomy, quota_config)
    selected.sort(key=lambda item: (item.organ.value, item.task_type.value, item.item_id))
    return UnifiedSelectionResult(tuple(selected), dedup_stats, quota_report)
