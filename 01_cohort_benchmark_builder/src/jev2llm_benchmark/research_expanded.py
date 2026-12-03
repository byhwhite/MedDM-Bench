"""Offline maximum-cardinality expansion of the sealed screened research cohort.

SciPy/HiGHS is an optional accelerator. The exact (potentially slower) Python
branch-and-bound solver keeps the module usable without adding a runtime dependency.
This is restricted research staging, never a release or a review submission.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

from . import _json_compat as orjson

from . import research_candidate as base
from .schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord

_MARKER = "research-expanded-144-cell-restricted-v1"
_PER_CELL_MIN = 10
_PER_CELL_MAX = 150


def _prospective(item: BenchmarkItem, gold: GoldRecord, private: PrivateProvenanceRecord) -> bool:
    """Only the MIMIC prospective mortality Noul rule qualifies, not other outcomes."""
    return (private.source_family.value == "mimic" and
            item.metadata.source_family.value == "mimic" and
            item.task_type.value == "prognosis_outcome" and item.primitive.value == "noul" and
            gold.answer.kind == "noul" and gold.policy_id == "outcome.in_hospital_death" and
            gold.rule_id == "mimic.outcome.in_hospital_death" and
            gold.rule_version == "mimic-gold-policy-4.3.0")


def _eligible(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]], seed: str,
              minimum: int, maximum: int) -> tuple[list[int], list[tuple[str, str]], list[bool]]:
    if minimum < 1 or maximum < minimum:
        base._fail("invalid_limits")
    allowed: list[int] = []
    cells: list[tuple[str, str]] = []
    prospective: list[bool] = []
    counts: Counter[tuple[str, str]] = Counter()
    for original, (item, gold, private) in enumerate(rows):
        if hashlib.sha256(item.item_id.encode("utf-8")).hexdigest() == base._OLD_PENDING_ITEM_SHA256:
            continue
        cell = (item.organ.value, item.task_type.value)
        if cell not in base._CELLS:
            base._fail("invalid_cell")
        allowed.append(original)
        cells.append(cell)
        prospective.append(_prospective(item, gold, private))
        counts[cell] += 1
    if any(counts[cell] < minimum for cell in base._CELLS):
        base._fail("insufficient_independent_cohort")
    # The order is independent of input order and is also the seeded tie breaker.
    order = sorted(range(len(allowed)), key=lambda j: (
        hashlib.sha256((seed + ":" + rows[allowed[j]][0].item_id).encode()).digest(),
        rows[allowed[j]][0].item_id))
    return [allowed[j] for j in order], [cells[j] for j in order], [prospective[j] for j in order]


def _solve_milp(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]],
                indices: list[int], cells: list[tuple[str, str]], prospective: list[bool],
                minimum: int, maximum: int) -> list[int] | None:
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        return None
    n = len(indices)
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for j, index in enumerate(indices):
        item, _, private = rows[index]
        groups[("cell", *cells[j])].append(j)
        groups[("source", private.source_family.value, private.source_cluster_id)].append(j)
        groups[("record", private.source_record_id)].append(j)
        groups[("public", item.metadata.cluster_id)].append(j)
    # Single sparse matrix: cell bounds, three global uniqueness rules, and
    # sum(prospective) >= .1 * sum(selected), expressed with integer coefficients.
    rr: list[int] = []
    cc: list[int] = []
    vv: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for key, members in sorted(groups.items()):
        row = len(lower)
        rr.extend([row] * len(members))
        cc.extend(members)
        vv.extend([1.0] * len(members))
        lower.append(float(minimum) if key[0] == "cell" else 0.0)
        upper.append(float(maximum) if key[0] == "cell" else 1.0)
    row = len(lower)
    rr.extend([row] * n)
    cc.extend(range(n))
    vv.extend([9.0 if flag else -1.0 for flag in prospective])
    lower.append(0.0)
    upper.append(float("inf"))
    matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), n)).tocsr()
    # Optimize the integer cardinality itself. A fractional tie-break added to
    # this objective can interact with MILP feasibility/optimality tolerances and
    # must never be used as a certificate that a smaller cohort is maximal.
    # Seed-sorted columns provide a reproducible ordering for ties.
    result = milp(-np.ones(n, dtype=float), integrality=np.ones(n), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"mip_rel_gap": 0.0})
    if result.status != 0 or result.x is None or result.mip_gap is None or result.mip_gap > 1e-9:
        base._fail("solver_unconfirmed")
    chosen = [indices[j] for j, value in enumerate(result.x) if value > .5]
    if abs(float(result.fun) + len(chosen)) > 1e-6:
        base._fail("solver_unconfirmed")
    return chosen


def _solve_python(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]],
                  indices: list[int], cells: list[tuple[str, str]], prospective: list[bool],
                  minimum: int, maximum: int) -> list[int]:
    """Exact branch and bound over conflict components; no third-party dependency.

    This general three-uniqueness-key problem is NP-hard, unlike bipartite flow.
    The accelerated MILP above should be used for the full sealed population.
    """
    n = len(indices)
    by_cell: dict[tuple[str, str], list[int]] = defaultdict(list)
    keys = []
    for j, index in enumerate(indices):
        item, _, private = rows[index]
        by_cell[cells[j]].append(j)
        keys.append(((private.source_family.value, private.source_cluster_id),
                     private.source_record_id, item.metadata.cluster_id))
    ordered_cells = [cell for cell in base._CELLS if cell in by_cell]
    # Search exact maximum, using per-cell remaining capacity and global prospective
    # upper bounds; deterministic tie handling comes from the seeded order.
    best: list[int] = []
    chosen: list[int] = []
    counts: Counter[tuple[str, str]] = Counter()
    seen = [set(), set(), set()]
    suffix_cell: dict[tuple[str, str], int] = Counter(cells)
    suffix_prospective = sum(prospective)
    def visit(pos: int, prospective_count: int, remaining_prospective: int) -> None:
        nonlocal best
        capacity = sum(min(maximum - counts[c], suffix_cell[c]) for c in ordered_cells)
        if len(chosen) + capacity < len(best):
            return
        if 9 * (prospective_count + remaining_prospective) < len(chosen) - prospective_count:
            return
        if pos == n:
            if (all(counts[cell] >= minimum for cell in ordered_cells) and
                    10 * prospective_count >= len(chosen) and len(chosen) > len(best)):
                best = chosen.copy()
            return
        cell = cells[pos]
        left = suffix_cell[cell]
        if counts[cell] + left < minimum:
            return
        suffix_cell[cell] -= 1
        rest_prospective = remaining_prospective - prospective[pos]
        triple = keys[pos]
        if counts[cell] < maximum and all(triple[k] not in seen[k] for k in range(3)):
            counts[cell] += 1
            chosen.append(pos)
            for k in range(3):
                seen[k].add(triple[k])
            visit(pos + 1, prospective_count + prospective[pos], rest_prospective)
            for k in range(3):
                seen[k].remove(triple[k])
            chosen.pop()
            counts[cell] -= 1
        if counts[cell] + suffix_cell[cell] >= minimum:
            visit(pos + 1, prospective_count, rest_prospective)
        suffix_cell[cell] += 1

    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(old_limit, 3 * n + 1000))
        visit(0, 0, suffix_prospective)
    finally:
        sys.setrecursionlimit(old_limit)
    if not best:
        base._fail("insufficient_independent_cohort")
    return [indices[j] for j in best]


def _select(rows: list[tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]], seed: str,
            minimum: int = _PER_CELL_MIN, maximum: int = _PER_CELL_MAX,
            *, use_scipy: bool = True) -> tuple[list[int], dict[str, Any]]:
    indices, cells, prospective = _eligible(rows, seed, minimum, maximum)
    chosen = (_solve_milp(rows, indices, cells, prospective, minimum, maximum)
              if use_scipy else None)
    if chosen is None:
        chosen = _solve_python(rows, indices, cells, prospective, minimum, maximum)
    selected = sorted(chosen)
    cell_counts: Counter[tuple[str, str]] = Counter()
    cell_primitive: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    cell_labels: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    sources: Counter[str] = Counter()
    primitive_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    clusters: set[tuple[str, str]] = set()
    records: set[str] = set()
    public: set[str] = set()
    prospect_count = 0
    for index in selected:
        item, gold, private = rows[index]
        cell = (item.organ.value, item.task_type.value)
        cell_counts[cell] += 1
        cell_primitive[cell][item.primitive.value] += 1
        primitive_counts[item.primitive.value] += 1
        label = base._label(gold)
        if label is not None:
            cell_labels[cell][label] += 1
            label_counts[label] += 1
        sources[private.source_family.value] += 1
        prospect_count += _prospective(item, gold, private)
        clusters.add((private.source_family.value, private.source_cluster_id))
        records.add(private.source_record_id)
        public.add(item.metadata.cluster_id)
    total = len(selected)
    if (any(not minimum <= cell_counts[cell] <= maximum for cell in base._CELLS) or
            total != len(clusters) or total != len(records) or total != len(public) or
            10 * prospect_count < total or any(
                hashlib.sha256(rows[i][0].item_id.encode()).hexdigest() == base._OLD_PENDING_ITEM_SHA256
                for i in selected)):
        base._fail("solver_unconfirmed")
    coverage = {"selected_count": total, "cell_count": len(base._CELLS),
                "prospective_mimic_in_hospital_death_noul_count": prospect_count,
                "prospective_fraction_minimum": "1/10",
                "excluded_old_pending_count": len(rows) - len(indices),
                "unique_source_clusters": len(clusters), "unique_source_records": len(records),
                "unique_public_clusters": len(public),
                "source_counts": dict(sorted(sources.items())),
                "primitive_counts": dict(sorted(primitive_counts.items())),
                "label_counts": dict(sorted(label_counts.items())),
                "cells": [{"organ": cell[0], "task_type": cell[1], "count": cell_counts[cell],
                           "primitive_counts": dict(sorted(cell_primitive[cell].items())),
                           "label_counts": dict(sorted(cell_labels[cell].items()))}
                          for cell in base._CELLS]}
    return selected, coverage


def build_research_expanded(parent_dir: str | Path, output_dir: str | Path, *,
                            expected_manifest_sha256: str = base._SEALED_MANIFEST_SHA256,
                            expected_count: int = 13273) -> dict[str, Any]:
    """Verify sealed bytes, solve exactly and create a new owner-only sibling."""
    parent, output = Path(parent_dir).absolute(), Path(output_dir).absolute()
    try:
        if (parent.parent != output.parent or parent == output or parent.parent.name != "staging" or
                not base._NAME.fullmatch(output.name) or output.name.startswith(".") or
                output.exists() or output.is_symlink()):
            base._fail("unsafe_output")
        base._directory(parent.parent)
        hashes, rows = base._read_sealed(parent, expected_manifest_sha256=expected_manifest_sha256,
                                        expected_count=expected_count)
        seed = hashlib.sha256(orjson.dumps([hashes[role] for role in ("manifest", "items", "gold", "private")])).hexdigest()
        indices, coverage = _select(rows, seed)
        selected = [rows[i] for i in indices]
        chosen_ids = {item.item_id for item, _, _ in selected}
        if len(chosen_ids) != len(selected):
            base._fail("solver_unconfirmed")
        if any(base._sha(parent / name) != hashes[role] for role, name in (("manifest", base._MANIFEST), *base._NAMES.items())):
            base._fail("input_changed")
        stage = Path(tempfile.mkdtemp(prefix=".research-expanded-", dir=output.parent))
        try:
            os.chmod(stage, 0o700)
            produced = {}
            for role, position in (("items", 0), ("gold", 1), ("private", 2)):
                path = stage / base._NAMES[role]
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as archive:
                        for row in selected:
                            archive.write(orjson.dumps(row[position].model_dump(mode="json"), option=orjson.OPT_SORT_KEYS) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                produced[role] = {"filename": path.name, "sha256": base._sha(path)}
            manifest = {"schema_version": "1.0.0", "research_expanded_version": _MARKER,
                        "research_only": True, "release_policy": "restricted", "release_ready": False,
                        "parent": {"candidate": parent.name,
                                   **{role + "_sha256": digest for role, digest in hashes.items()},
                                   "binding_sha256": base._ORIGINAL_BINDING},
                        "selection_seed_sha256": seed, "selected_item_ids_sha256": base._ids_digest(chosen_ids),
                        "selection_policy": "exact maximum cardinality; 10..150 per organ/task; at least 10% MIMIC prospective mortality Noul; global private source cluster/record and public cluster uniqueness; pending ID excluded by hash",
                        "coverage": coverage, "outputs": produced}
            base._write(stage / base._MANIFEST, orjson.dumps(manifest, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2) + b"\n")
            if any(base._sha(parent / name) != hashes[role] for role, name in (("manifest", base._MANIFEST), *base._NAMES.items())):
                base._fail("input_changed")
            output.mkdir(mode=0o700)
            try:
                for name in (*base._NAMES.values(), base._MANIFEST):
                    os.rename(stage / name, output / name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {key: coverage[key] for key in ("selected_count", "cell_count",
                    "prospective_mimic_in_hospital_death_noul_count", "source_counts", "primitive_counts", "label_counts")}
        finally:
            shutil.rmtree(stage)
    except base.ResearchFailure:
        raise
    except Exception:
        base._fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline sealed-screened maximum-size restricted research subset")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build_research_expanded(args.parent, args.output), sort_keys=True))
        return 0
    except base.ResearchFailure as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
