"""Strict multi-source assembly of paired item, gold, and provenance streams."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dedup import NEAR_DUPLICATE_SCOPE, ScopedShingleIndex, _shingles, fingerprint
from .io import iter_models, sha256_file, write_jsonl_atomic
from .quota import Cell, QuotaConfig, quota_plan
from .schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord
from .taxonomy import Taxonomy
from .validation import LATEST_V2_CONTRACTS, validate_gold_pair, validate_item


@dataclass(frozen=True, slots=True)
class SourceTriple:
    """One independently paired source candidate stream."""

    items: Path
    gold: Path
    private: Path
    name: str


@dataclass(frozen=True, slots=True)
class PairedCandidate:
    item: BenchmarkItem
    gold: GoldRecord
    private: PrivateProvenanceRecord
    source_name: str


@dataclass(frozen=True, slots=True)
class AssemblyResult:
    output: Path
    items_path: Path
    gold_path: Path
    private_path: Path
    coverage_path: Path
    shortage_path: Path
    manifest_path: Path
    coverage: Mapping[str, Any]


_ROLE_NAMES = {
    "items": ("items.jsonl.gz", "items.jsonl", "candidates.jsonl.gz", "candidates.jsonl"),
    "gold": ("gold.jsonl.gz", "gold.jsonl"),
    "private": ("private_provenance.jsonl.gz", "private_provenance.jsonl", "private.jsonl.gz", "private.jsonl"),
}


def resolve_source_bundle(path: str | Path, *, name: str | None = None) -> SourceTriple:
    """Resolve an items/gold/private bundle, rejecting missing or ambiguous roles."""

    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError("source.not_directory count=1")
    resolved: dict[str, Path] = {}
    for role, filenames in _ROLE_NAMES.items():
        matches = [root / filename for filename in filenames if (root / filename).is_file()]
        if not matches:
            raise ValueError(f"source.missing_{role}_file count=1")
        if len(matches) > 1:
            raise ValueError(f"source.ambiguous_{role}_files count={len(matches)}")
        resolved[role] = matches[0]
    return SourceTriple(items=resolved["items"], gold=resolved["gold"], private=resolved["private"], name=name or root.name)


def resolve_staging_bundle(path: str | Path) -> tuple[Path, Path, Path]:
    triple = resolve_source_bundle(path)
    return triple.items, triple.gold, triple.private


def explicit_source_triple(items: str | Path, gold: str | Path, private: str | Path, *, name: str) -> SourceTriple:
    paths = tuple(Path(value).resolve() for value in (items, gold, private))
    missing_count = sum(not path.is_file() for path in paths)
    if missing_count:
        raise ValueError(f"source.missing_files count={missing_count}")
    return SourceTriple(items=paths[0], gold=paths[1], private=paths[2], name=name)


def _load_unique(path: Path, model: type[Any], *, source_name: str, role: str) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for record in iter_models(path, model):
        item_id = record.item_id
        if item_id in records:
            raise ValueError(f"source.duplicate_{role}_item_id count=1")
        records[item_id] = record
    return records


def _pair_source(source: SourceTriple, taxonomy: Taxonomy) -> list[PairedCandidate]:
    items = _load_unique(source.items, BenchmarkItem, source_name=source.name, role="items")
    gold = _load_unique(source.gold, GoldRecord, source_name=source.name, role="gold")
    private = _load_unique(source.private, PrivateProvenanceRecord, source_name=source.name, role="private")
    item_ids = set(items)
    differences = {
        f"{role}_{direction}": len(item_ids - ids if direction == "missing" else ids - item_ids)
        for role, ids in (("gold", set(gold)), ("private", set(private)))
        for direction in ("missing", "extra")
    }
    if any(differences.values()):
        counts = " ".join(f"{key}={value}" for key, value in differences.items())
        raise ValueError(f"source.not_one_to_one_paired: is not one-to-one paired; {counts}")

    families: set[str] = set()
    paired: list[PairedCandidate] = []
    provenance_refs: set[str] = set()
    for item_id in sorted(items):
        item = items[item_id]
        answer = gold[item_id]
        provenance = private[item_id]
        issues = [*validate_item(item, taxonomy), *validate_gold_pair(item, answer)]
        if issues:
            summary = ",".join(sorted({issue.code for issue in issues[:5]}))
            raise ValueError(f"source.validation_failed codes={summary}")
        if provenance.provenance_ref != item.metadata.provenance_ref:
            raise ValueError("source.provenance_ref_mismatch count=1")
        if provenance.source_family != item.metadata.source_family:
            raise ValueError("source.source_family_mismatch count=1")
        if provenance.provenance_ref in provenance_refs:
            raise ValueError("source.duplicate_provenance_ref count=1")
        provenance_refs.add(provenance.provenance_ref)
        families.add(item.metadata.source_family.value)
        paired.append(PairedCandidate(item=item, gold=answer, private=provenance, source_name=source.name))
    if len(families) > 1:
        raise ValueError(f"source.mixed_source_families count={len(families)}")
    return paired


def load_paired_sources(sources: Sequence[SourceTriple], taxonomy: Taxonomy) -> list[PairedCandidate]:
    if not sources:
        raise ValueError("at least one source bundle or item/gold/private triple is required")
    candidates: list[PairedCandidate] = []
    item_sources: dict[str, str] = {}
    provenance_sources: dict[str, str] = {}
    for source in sources:
        for candidate in _pair_source(source, taxonomy):
            item_id = candidate.item.item_id
            prior = item_sources.get(item_id)
            if prior is not None:
                raise ValueError("source.duplicate_item_id_across_sources count=1")
            provenance_ref = candidate.item.metadata.provenance_ref
            prior_provenance = provenance_sources.get(provenance_ref)
            if prior_provenance is not None:
                raise ValueError("source.duplicate_provenance_ref_across_sources count=1")
            item_sources[item_id] = source.name
            provenance_sources[provenance_ref] = source.name
            candidates.append(candidate)
    return candidates


def _public_content(candidate: PairedCandidate) -> str:
    item = candidate.item
    return json.dumps(
        {"question": item.question, "state": item.state, "criteria": item.criteria.model_dump(mode="json")},
        sort_keys=True,
        separators=(",", ":"),
    )


def _near_duplicate_scope(candidate: PairedCandidate) -> tuple[str, str, str]:
    item = candidate.item
    return item.organ.value, item.task_type.value, item.primitive.value


def _candidate_rank(candidate: PairedCandidate, seed: int) -> tuple[float, str, str]:
    item = candidate.item
    digest = hashlib.sha256(f"{seed}:{item.item_id}".encode()).hexdigest()
    return (-item.metadata.quality_score, digest, item.item_id)


def deduplicate_candidates(
    candidates: Iterable[PairedCandidate], *, seed: int, near_threshold: float
) -> tuple[list[PairedCandidate], dict[str, Any]]:
    ordered = sorted(candidates, key=lambda candidate: _candidate_rank(candidate, seed))
    selected: list[PairedCandidate] = []
    exact_seen: set[str] = set()
    near_index = ScopedShingleIndex(threshold=near_threshold)
    exact_duplicates = near_duplicates = 0
    for candidate in ordered:
        content = _public_content(candidate)
        exact = fingerprint(content)
        if exact in exact_seen:
            exact_duplicates += 1
            continue
        exact_seen.add(exact)
        shingles = _shingles(content)
        scope = _near_duplicate_scope(candidate)
        if near_index.find(scope, shingles) is not None:
            near_duplicates += 1
            continue
        selected.append(candidate)
        near_index.add(scope, candidate.item.item_id, shingles)
    return selected, {
        "input_count": len(ordered),
        "output_count": len(selected),
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "exact_scope": "global_public_content",
        "near_scope": NEAR_DUPLICATE_SCOPE,
        "candidate_index": "rarest_shingles_bounded_postings",
        "max_shingle_posting": near_index.max_posting,
        "max_rare_shingles": near_index.max_rare_shingles,
    }


def _ratio_targets(total: int, ratios: Mapping[Any, float]) -> dict[Any, int]:
    raw = {key: total * value for key, value in ratios.items()}
    targets = {key: int(value) for key, value in raw.items()}
    remainder = total - sum(targets.values())
    order = sorted(raw, key=lambda key: (-(raw[key] - targets[key]), str(key)))
    for key in order[:remainder]:
        targets[key] += 1
    return targets


def _gold_label(candidate: PairedCandidate) -> str:
    answer = candidate.gold.answer
    if answer.kind == "choice":
        return f"choice:{answer.option_id}"
    if answer.kind == "noul":
        if answer.label is not None:
            return f"noul:{str(answer.label).lower()}"
        return f"noul:p{round(answer.probability * 10):02d}"
    return f"score:{answer.value:g}"


def _select_candidates(
    candidates: Sequence[PairedCandidate], taxonomy: Taxonomy, config: QuotaConfig
) -> tuple[list[PairedCandidate], dict[str, Any]]:
    grouped: dict[Cell, list[PairedCandidate]] = defaultdict(list)
    for candidate in candidates:
        item = candidate.item
        grouped[(item.organ.value, item.task_type.value)].append(candidate)
    plan = quota_plan(taxonomy, config)
    selected: list[PairedCandidate] = []
    cluster_counts: Counter[str] = Counter()
    cell_rows: list[dict[str, Any]] = []
    total_fallback = 0

    for taxonomy_cell in taxonomy.cells():
        cell = taxonomy_cell.key
        target = plan[cell]
        pool = sorted(grouped.get(cell, ()), key=lambda candidate: _candidate_rank(candidate, config.seed))
        source_targets = _ratio_targets(target, config.source_mix)
        primitive_targets = _ratio_targets(target, config.primitive_ratios)
        difficulty_targets = _ratio_targets(target, config.difficulty_ratios)
        source_counts: Counter[str] = Counter()
        primitive_counts: Counter[Any] = Counter()
        difficulty_counts: Counter[Any] = Counter()
        label_counts: Counter[str] = Counter()
        chosen: list[PairedCandidate] = []
        chosen_ids: set[str] = set()

        def score(candidate: PairedCandidate) -> tuple[float, float, float, float, float, int]:
            item = candidate.item
            source = item.metadata.source_family.value
            source_target = source_targets.get(source, 0)
            primitive_target = primitive_targets.get(item.primitive, 0)
            difficulty_target = difficulty_targets.get(item.metadata.difficulty, 0)
            label = _gold_label(candidate)
            source_deficit = max(0, source_target - source_counts[source]) / max(1, source_target)
            primitive_deficit = max(0, primitive_target - primitive_counts[item.primitive]) / max(1, primitive_target)
            difficulty_deficit = max(0, difficulty_target - difficulty_counts[item.metadata.difficulty]) / max(1, difficulty_target)
            label_diversity = 1.0 / (1 + label_counts[label])
            stable = int(hashlib.sha256(f"{config.seed}:{item.item_id}".encode()).hexdigest()[:16], 16)
            return (source_deficit, primitive_deficit, difficulty_deficit, label_diversity, item.metadata.quality_score, -stable)

        def fill(*, enforce_source_target: bool) -> None:
            while len(chosen) < target:
                eligible: list[PairedCandidate] = []
                for candidate in pool:
                    item = candidate.item
                    if item.item_id in chosen_ids:
                        continue
                    if cluster_counts[item.metadata.cluster_id] >= config.max_per_cluster:
                        continue
                    source = item.metadata.source_family.value
                    if enforce_source_target and (
                        source not in source_targets or source_counts[source] >= source_targets[source]
                    ):
                        continue
                    eligible.append(candidate)
                if not eligible:
                    return
                candidate = max(eligible, key=score)
                item = candidate.item
                chosen.append(candidate)
                chosen_ids.add(item.item_id)
                cluster_counts[item.metadata.cluster_id] += 1
                source_counts[item.metadata.source_family.value] += 1
                primitive_counts[item.primitive] += 1
                difficulty_counts[item.metadata.difficulty] += 1
                label_counts[_gold_label(candidate)] += 1

        fill(enforce_source_target=True)
        fill(enforce_source_target=False)
        selected.extend(chosen)
        fallback = sum(max(0, count - source_targets.get(source, 0)) for source, count in source_counts.items())
        total_fallback += fallback
        cell_rows.append(
            {
                "organ": cell[0],
                "task_type": cell[1],
                "target": target,
                "available_after_dedup": len(pool),
                "selected": len(chosen),
                "shortage": max(0, target - len(chosen)),
                "source_targets": dict(sorted((str(key), value) for key, value in source_targets.items())),
                "source_counts": dict(sorted(source_counts.items())),
                "source_fallback": fallback,
                "primitive_counts": dict(sorted((key.value, value) for key, value in primitive_counts.items())),
                "difficulty_counts": dict(sorted((key.value, value) for key, value in difficulty_counts.items())),
                "unique_gold_labels": len(label_counts),
            }
        )

    selected.sort(key=lambda candidate: (candidate.item.organ.value, candidate.item.task_type.value, candidate.item.item_id))
    cap_blocked = sum(
        1
        for candidate in candidates
        if candidate not in selected and cluster_counts[candidate.item.metadata.cluster_id] >= config.max_per_cluster
    )
    return selected, {
        "requested": sum(plan.values()),
        "selected": len(selected),
        "shortage_total": sum(row["shortage"] for row in cell_rows),
        "shortage_cells": sum(1 for row in cell_rows if row["shortage"]),
        "source_fallback": total_fallback,
        "cluster_cap": config.max_per_cluster,
        "cluster_cap_blocked_candidates": cap_blocked,
        "maximum_selected_per_cluster": max(cluster_counts.values(), default=0),
        "priority_at_most_300": all(target <= 300 for target in plan.values()),
        "cells": cell_rows,
    }


def _source_summary(candidates: Iterable[PairedCandidate]) -> dict[str, int]:
    return dict(sorted(Counter(candidate.item.metadata.source_family.value for candidate in candidates).items()))


_V2_GENERATION_METHODS = {family: contract[0] for family, contract in LATEST_V2_CONTRACTS.items()}


def assemble_unified(
    sources: Sequence[SourceTriple],
    *,
    taxonomy: Taxonomy,
    config: QuotaConfig,
    output_dir: str | Path,
    near_threshold: float = 0.9,
) -> AssemblyResult:
    """Validate source triples, select paired IDs, and atomically write restricted staging."""

    paired = load_paired_sources(sources, taxonomy)
    is_v2_candidate = bool(paired) and all(
        candidate.item.metadata.generation_method
        == _V2_GENERATION_METHODS.get(candidate.item.metadata.source_family.value)
        for candidate in paired
    )
    deduplicated, dedup_report = deduplicate_candidates(paired, seed=config.seed, near_threshold=near_threshold)
    selected, selection_report = _select_candidates(deduplicated, taxonomy, config)
    selected_ids = {candidate.item.item_id for candidate in selected}
    if len(selected_ids) != len(selected):
        raise RuntimeError("internal error: selected item IDs are not unique")

    coverage = {
        "schema_version": "1.0.0",
        "release_policy": "restricted",
        "items_schema_visibility": "public_fields_only; redistribution is not authorized by schema visibility",
        "pairing": {"sources": len(sources), "items": len(paired), "gold": len(paired), "private": len(paired)},
        "source_counts": {
            "input": _source_summary(paired),
            "after_dedup": _source_summary(deduplicated),
            "selected": _source_summary(selected),
        },
        "dedup": dedup_report,
        "selection": selection_report,
    }
    shortages = [row for row in selection_report["cells"] if row["shortage"]]
    shortage_report = {
        "schema_version": "1.0.0",
        "release_policy": "restricted",
        "requested": selection_report["requested"],
        "selected": selection_report["selected"],
        "shortage_total": selection_report["shortage_total"],
        "shortage_cells": len(shortages),
        "cells": shortages,
    }

    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError("assembly.output_exists count=1")
    temporary = destination.with_name(destination.name + f".staging.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError("assembly.temporary_output_exists count=1")
    temporary.mkdir(parents=True, mode=0o700)
    os.chmod(temporary, 0o700)
    try:
        items_path = temporary / "items.jsonl.gz"
        gold_path = temporary / "gold.jsonl.gz"
        private_path = temporary / "private_provenance.jsonl.gz"
        coverage_path = temporary / "coverage.json"
        shortage_path = temporary / "shortage.json"
        manifest_path = temporary / "assembly_manifest.json"
        write_jsonl_atomic(items_path, (candidate.item for candidate in selected))
        write_jsonl_atomic(gold_path, (candidate.gold for candidate in selected))
        write_jsonl_atomic(private_path, (candidate.private for candidate in selected))
        coverage_path.write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        shortage_path.write_text(json.dumps(shortage_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest = {
            "schema_version": "1.0.0",
            "release_policy": "restricted",
            "selected_item_ids_sha256": hashlib.sha256("\n".join(sorted(selected_ids)).encode()).hexdigest(),
            **({"review_candidate_version": "2"} if is_v2_candidate else {}),
            "inputs": [
                {
                    "name": source.name,
                    "items_sha256": sha256_file(source.items),
                    "gold_sha256": sha256_file(source.gold),
                    "private_sha256": sha256_file(source.private),
                }
                for source in sources
            ],
            "outputs": {
                "items": "items.jsonl.gz",
                "gold": "gold.jsonl.gz",
                "private": "private_provenance.jsonl.gz",
                "coverage": "coverage.json",
                "shortage": "shortage.json",
            },
            "dedup": dedup_report,
            "selection": {key: value for key, value in selection_report.items() if key != "cells"},
            "quota_config": {
                "default_target": config.default_target,
                "max_per_cell": config.max_per_cell,
                "priority_cells": {f"{cell[0]}/{cell[1]}": value for cell, value in config.priority_cells.items()},
                "primitive_ratios": {key.value: value for key, value in config.primitive_ratios.items()},
                "difficulty_ratios": {key.value: value for key, value in config.difficulty_ratios.items()},
                "source_mix": dict(config.source_mix),
                "max_per_cluster": config.max_per_cluster,
                "seed": config.seed,
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        for path in temporary.iterdir():
            os.chmod(path, 0o600)
        os.replace(temporary, destination)
        os.chmod(destination, 0o700)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    return AssemblyResult(
        output=destination,
        items_path=destination / "items.jsonl.gz",
        gold_path=destination / "gold.jsonl.gz",
        private_path=destination / "private_provenance.jsonl.gz",
        coverage_path=destination / "coverage.json",
        shortage_path=destination / "shortage.json",
        manifest_path=destination / "assembly_manifest.json",
        coverage=coverage,
    )
