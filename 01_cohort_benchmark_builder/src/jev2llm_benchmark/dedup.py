"""Deterministic exact, near-duplicate, and cluster-level deduplication."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from math import floor
from typing import TypeVar

T = TypeVar("T")

NEAR_DUPLICATE_SCOPE = "organ+task_type+primitive"
DEFAULT_MAX_SHINGLE_POSTING = 64
DEFAULT_MIN_RARE_SHINGLES = 8
DEFAULT_MAX_RARE_SHINGLES = 32


@dataclass(frozen=True, slots=True)
class DedupStats:
    input_count: int
    output_count: int
    exact_duplicates: int
    near_duplicates: int
    cluster_duplicates: int


def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<num>", text)
    text = re.sub(r"[^\w<>]+", " ", text)
    return " ".join(text.split())


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def _shingles(text: str, size: int = 5) -> set[str]:
    tokens = normalize_for_dedup(text).split()
    if len(tokens) < size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)}


def jaccard_similarity(left: str, right: str, shingle_size: int = 5) -> float:
    a = _shingles(left, shingle_size)
    b = _shingles(right, shingle_size)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def minimum_jaccard_intersection(left_size: int, right_size: int, threshold: float) -> int:
    """Return the exact minimum intersection required for a Jaccard threshold."""

    if threshold <= 0.0:
        return 0
    return floor((threshold * (left_size + right_size)) / (1.0 + threshold)) + 1


@dataclass(slots=True)
class ScopedShingleIndex:
    """Bounded inverted index for deterministic, scope-local near-duplicate checks."""

    threshold: float
    max_posting: int = DEFAULT_MAX_SHINGLE_POSTING
    min_rare_shingles: int = DEFAULT_MIN_RARE_SHINGLES
    max_rare_shingles: int = DEFAULT_MAX_RARE_SHINGLES
    _postings: dict[Hashable, dict[str, list[int] | None]] = field(default_factory=dict)
    _shingles: dict[Hashable, list[set[str]]] = field(default_factory=dict)
    _identifiers: dict[Hashable, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("near duplicate threshold must be within [0, 1]")
        if self.max_posting <= 0:
            raise ValueError("max shingle posting must be positive")
        if self.min_rare_shingles <= 0:
            raise ValueError("minimum rare shingles must be positive")
        if self.max_rare_shingles < self.min_rare_shingles:
            raise ValueError("maximum rare shingles must be at least the minimum")

    def find(self, scope: Hashable, shingles: set[str]) -> tuple[str, float] | None:
        if not shingles:
            return None
        scope_postings = self._postings.get(scope, {})
        ranked = sorted(
            (
                (len(posting), shingle, posting)
                for shingle in shingles
                if (posting := scope_postings.get(shingle)) is not None
            ),
            key=lambda value: (value[0], value[1]),
        )
        if len(ranked) < self.min_rare_shingles:
            return None
        overlap_counts: dict[int, int] = {}
        for _, _, posting in ranked[: self.max_rare_shingles]:
            for index in posting:
                overlap_counts[index] = overlap_counts.get(index, 0) + 1

        prior_shingles = self._shingles[scope]
        prior_identifiers = self._identifiers[scope]
        for index in sorted(overlap_counts):
            other = prior_shingles[index]
            minimum_intersection = minimum_jaccard_intersection(len(shingles), len(other), self.threshold)
            if overlap_counts[index] < min(minimum_intersection, self.min_rare_shingles):
                continue
            if min(len(shingles), len(other)) < minimum_intersection:
                continue
            intersection = len(shingles & other)
            if intersection < minimum_intersection:
                continue
            union = len(shingles) + len(other) - intersection
            similarity = intersection / union if union else 1.0
            if similarity >= self.threshold:
                return prior_identifiers[index], similarity
        return None

    def add(self, scope: Hashable, identifier: str, shingles: set[str]) -> None:
        prior_shingles = self._shingles.setdefault(scope, [])
        prior_identifiers = self._identifiers.setdefault(scope, [])
        scope_postings = self._postings.setdefault(scope, {})
        index = len(prior_shingles)
        prior_shingles.append(shingles)
        prior_identifiers.append(identifier)
        for shingle in shingles:
            posting = scope_postings.get(shingle)
            if shingle not in scope_postings:
                scope_postings[shingle] = [index]
            elif posting is not None:
                if len(posting) < self.max_posting:
                    posting.append(index)
                else:
                    scope_postings[shingle] = None


def deduplicate(
    records: Iterable[T],
    *,
    text_key: Callable[[T], str],
    cluster_key: Callable[[T], str] | None = None,
    max_per_cluster: int | None = None,
    near_threshold: float = 0.9,
) -> tuple[list[T], DedupStats]:
    selected: list[T] = []
    selected_texts: list[str] = []
    exact_seen: set[str] = set()
    cluster_counts: dict[str, int] = {}
    input_count = exact_duplicates = near_duplicates = cluster_duplicates = 0
    for record in records:
        input_count += 1
        text = text_key(record)
        exact = fingerprint(text)
        if exact in exact_seen:
            exact_duplicates += 1
            continue
        if any(jaccard_similarity(text, prior) >= near_threshold for prior in selected_texts):
            near_duplicates += 1
            continue
        if cluster_key is not None and max_per_cluster is not None:
            cluster = cluster_key(record)
            if cluster_counts.get(cluster, 0) >= max_per_cluster:
                cluster_duplicates += 1
                continue
            cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
        exact_seen.add(exact)
        selected_texts.append(text)
        selected.append(record)
    return selected, DedupStats(
        input_count=input_count,
        output_count=len(selected),
        exact_duplicates=exact_duplicates,
        near_duplicates=near_duplicates,
        cluster_duplicates=cluster_duplicates,
    )
