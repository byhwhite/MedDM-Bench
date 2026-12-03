"""Offline, pin-bound research assembly; never an official loader or gold repair.

``plan_research_discriminative`` is read-only. The separate builder requires the
plan's digest, not a human attestation. Neither API guesses a pool pin. Retained
JSONL rows are copied verbatim, including new pool rows. Production supports the
default Policy or the explicit sparse_diagnosis_policy() preset; both use
pmc.diagnosis_status. Other Policy/adapter overrides are for synthetic tests only.

SciPy/HiGHS is required for the integer selection (imported only when needed).
There is deliberately no greedy fallback that could mistake scarcity for a proof
of infeasibility, and no medication/follow-up downsampling.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import importlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping

from . import research_candidate as base
from .research_expanded import _prospective
from .schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord

MARKER = "research-discriminative-restricted-v1"
POOL_MARKER = "research-diagnosis-status-pool-v1"
POOL_RULE_VERSION = "pmc-diagnosis-status-research-v1"
POOL_POLICY_ID = "pmc.research.target_diagnosis_status"
PARENT_SHA256 = "eaee3dfed0d21cbcdc83132eeaff05ac184d1468ed4fda4aacfa178722d80161"
PARENT_MARKER = "research-polarity-reviewed-restricted-v2"
POOL_NAMES = {"manifest": "manifest.json", "items": "items.jsonl", "gold": "gold.jsonl",
              "private": "private_provenance.jsonl", "coverage": "coverage.json",
              "sources": "source_bindings.jsonl", "exclusions": "blocked_inventory.json"}
PARENT_NAMES = {"manifest": base._MANIFEST, **base._NAMES}
REMOVALS = ("old_diagnosis_nondiscriminative", "pmc_prognosis_score_nondiscriminative",
            "pmc_prognosis_noul_nondiscriminative")
STATUSES = ("present", "excluded")
SPARSE_NOTE = "Sparse diagnosis coverage is not a robust benchmark: cells below 10 and omitted diagnosis primitives are reported explicitly; two-sided supported source evidence is never replaced by a quota."


@dataclass(frozen=True)
class Policy:
    """Production defaults; use sparse_diagnosis_policy for supported sparse mode.

    Other field overrides are solely for small synthetic taxonomies. Both
    production presets retain the full pinned baseline and identity/hash checks.
    """

    cells: tuple[tuple[str, str], ...] = base._CELLS
    primitives: tuple[str, ...] = ("choice", "noul", "score")
    minimum: int = 10
    maximum: int = 150
    diagnosis_budget: int = 1860
    contract_minority: int = 2
    preferred_per_status: int = 5
    parent_count: int = 11158
    retained_count: int = 9880
    prospective_count: int = 1174
    removal_counts: tuple[int, int, int] = (1057, 218, 3)

    def validate(self) -> None:
        integers = (self.minimum, self.maximum, self.diagnosis_budget, self.contract_minority,
                    self.preferred_per_status, self.parent_count, self.retained_count,
                    self.prospective_count, *self.removal_counts)
        if (any(type(v) is not int or v < 0 for v in integers)
                or not 1 <= self.minimum <= self.maximum or self.contract_minority < 1
                or self.preferred_per_status < self.contract_minority
                or len(self.cells) != len(set(self.cells)) or not self.cells
                or any(c not in base._CELLS for c in self.cells)
                or not any(task == "diagnosis" for _, task in self.cells)
                or not self.primitives or len(self.primitives) != len(set(self.primitives))
                or not set(self.primitives) <= {"choice", "noul", "score"}
                or self.parent_count != self.retained_count + sum(self.removal_counts)):
            _fail("invalid_policy")


def sparse_diagnosis_policy() -> Policy:
    """Explicit production preset: two rows/cell and one row/status/contract.

    Changes ONLY these two minima. Full pinned parent retention, all 144 cells,
    the 150 cap, 80% majority bound and source/hash validation remain unchanged.
    Sparse diagnosis coverage is not a robust benchmark; never select this mode
    automatically after default-mode infeasibility.
    """
    return replace(Policy(), minimum=2, contract_minority=1)


class DiscriminativeFailure(base.ResearchFailure):
    """Safe constant failure code plus aggregate-only diagnostics."""

    def __init__(self, code: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}


def _fail(code: str, diagnostics: dict[str, Any] | None = None) -> None:
    raise DiscriminativeFailure(code, diagnostics)


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_json_key")
        result[key] = value
    return result


def _json(content: bytes) -> Any:
    return json.loads(content, object_pairs_hook=_object,
                      parse_constant=lambda _: _fail("nonfinite_json"))


def _path(path: str | Path) -> Path:
    path = Path(os.path.abspath(path))
    if any(p.is_symlink() for p in (path, *path.parents)):
        _fail("unsafe_path")
    return path


def _read(path: Path) -> bytes:
    base._file(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


def _hashes(directory: Path, names: Mapping[str, str]) -> dict[str, str]:
    base._directory(_path(directory))
    return {role: base._sha(directory / name) for role, name in names.items()}


def _pins(pins: Mapping[str, str], roles: set[str]) -> None:
    if (not isinstance(pins, Mapping) or set(pins) != roles
            or any(not isinstance(v, str) or not base._HEX.fullmatch(v) for v in pins.values())):
        _fail("explicit_hash_pins_required")


@dataclass
class _Row:
    item: BenchmarkItem
    gold: GoldRecord
    private: PrivateProvenanceRecord
    lines: tuple[bytes, bytes, bytes]

    def triple(self) -> tuple[BenchmarkItem, GoldRecord, PrivateProvenanceRecord]:
        return self.item, self.gold, self.private

    def keys(self) -> tuple[str, str, str]:
        # Intentionally NOT namespaced by source family: that would hide conflation.
        return self.private.source_record_id, self.private.source_cluster_id, self.item.metadata.cluster_id

    def cell(self) -> tuple[str, str]:
        return self.item.organ.value, self.item.task_type.value


def _pair(row: _Row) -> None:
    item, gold, private = row.triple()
    meta = item.metadata
    if (item.item_id != gold.item_id or item.item_id != private.item_id
            or meta.provenance_ref != private.provenance_ref or meta.source_family != private.source_family
            or meta.gold_grade != gold.grade or item.primitive.value != gold.answer.kind
            or not gold.policy_id or not gold.rule_id or not gold.rule_version
            or (gold.policy_id, gold.rule_id, gold.rule_version, gold.rule_output) !=
               (private.policy_id, private.rule_id, private.rule_version, private.rule_output)
            or (gold.answer.kind == "choice" and not
                {gold.answer.option_id, *gold.answer.acceptable_option_ids} <= {o.id for o in item.criteria.options})
            or (gold.answer.kind == "score" and (not math.isfinite(gold.answer.value) or
                gold.answer.value not in {level.value for level in item.criteria.levels}))):
        _fail("triplet_mismatch")


def _rows(directory: Path, names: Mapping[str, str]) -> list[_Row]:
    streams = []
    for role in ("items", "gold", "private"):
        content = _read(directory / names[role])
        if names[role].endswith(".gz"):
            content = gzip.decompress(content)
        streams.append(content.splitlines(keepends=True))
    result: list[_Row] = []
    ids: set[str] = set()
    refs: set[str] = set()
    for lines in zip_longest(*streams):
        if any(not line or not line.strip() or not line.endswith(b"\n") for line in lines):
            _fail("triplet_mismatch")
        row = _Row(BenchmarkItem.model_validate(_json(lines[0])), GoldRecord.model_validate(_json(lines[1])),
                   PrivateProvenanceRecord.model_validate(_json(lines[2])), tuple(lines))
        _pair(row)
        if hashlib.sha256(row.item.item_id.encode()).hexdigest() == base._OLD_PENDING_ITEM_SHA256:
            _fail("previously_quarantined_item")
        if row.item.item_id in ids or row.private.provenance_ref in refs:
            _fail("duplicate_item_or_provenance")
        ids.add(row.item.item_id)
        refs.add(row.private.provenance_ref)
        result.append(row)
    return result


def _unique(rows: list[_Row]) -> dict[str, int]:
    keys = [set(), set(), set()]
    ids: set[str] = set()
    refs: set[str] = set()
    for row in rows:
        if (row.item.item_id in ids or row.private.provenance_ref in refs
                or any(value in keys[j] for j, value in enumerate(row.keys()))):
            _fail("global_identity_collision")
        for j, value in enumerate(row.keys()):
            keys[j].add(value)
        ids.add(row.item.item_id)
        refs.add(row.private.provenance_ref)
    return dict(zip(("unique_source_records", "unique_source_clusters", "unique_public_clusters"), map(len, keys)))


def _outputs(manifest: dict[str, Any], names: Mapping[str, str], hashes: Mapping[str, str]) -> None:
    for role, name in names.items():
        if role == "manifest":
            continue
        entry = manifest.get("outputs", {}).get(role)
        if not isinstance(entry, dict) or entry.get("filename") != name or entry.get("sha256") != hashes[role]:
            _fail("output_hash_mismatch")


def _removal(row: _Row) -> str | None:
    item, gold, private = row.triple()
    if item.task_type.value == "diagnosis":
        return REMOVALS[0]
    if (item.task_type.value == "prognosis_outcome" and private.source_family.value == "pmc_patients"
            and item.primitive.value in ("score", "noul")):
        # Bound the predicate to the known constant group, not all outcome data.
        rule = f"pmc.local.prognosis."
        if (gold.rule_version != "pmc-local-facts-2.6.0" or not gold.rule_id.startswith(rule)
                or (gold.answer.kind == "score" and gold.answer.value != 2.0)
                or (gold.answer.kind == "noul" and
                    (gold.answer.label is not True or gold.answer.probability != 1.0))):
            _fail("unexpected_prognosis_contract")
        return REMOVALS[1 if item.primitive.value == "score" else 2]
    return None


def _read_parent(parent: Path, pin: str, policy: Policy) -> tuple[dict[str, str], list[_Row], list[_Row]]:
    _pins({"manifest": pin}, {"manifest"})
    hashes = _hashes(parent, PARENT_NAMES)
    if hashes["manifest"] != pin:
        _fail("parent_manifest_mismatch")
    manifest = _json(_read(parent / PARENT_NAMES["manifest"]))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0.0"
            or manifest.get("research_polarity_reviewed_derivative_version") != PARENT_MARKER
            or manifest.get("research_only") is not True or manifest.get("release_ready") is not False
            or manifest.get("release_policy") != "restricted"
            or manifest.get("coverage", {}).get("selected_count") != policy.parent_count
            or manifest.get("coverage", {}).get("cell_count") != len(policy.cells)):
        _fail("parent_manifest_mismatch")
    _outputs(manifest, PARENT_NAMES, hashes)
    rows = _rows(parent, PARENT_NAMES)
    _unique(rows)
    if (len(rows) != policy.parent_count or base._ids_digest({r.item.item_id for r in rows}) !=
            manifest.get("selected_item_ids_sha256")):
        _fail("parent_population_mismatch")
    for row in rows:
        item, gold, private = row.triple()
        source = private.source_family.value
        if (row.cell() not in policy.cells
                or (source == "mimic" and (item.metadata.generation_method != "mimic_deterministic_v4_3"
                    or gold.rule_version != "mimic-gold-policy-4.3.0"
                    or (gold.policy_id, gold.rule_id) not in base._MIMIC_POLICIES))
                or (source == "pmc_patients" and (item.metadata.generation_method != "pmc_local_fact_rules_v2_6"
                    or gold.rule_version != "pmc-local-facts-2.6.0"
                    or gold.policy_id != "pmc.local.explicit_assertion.v2.6"
                    or not gold.rule_id.startswith("pmc.local.")))
                or source not in ("mimic", "pmc_patients")):
            _fail("parent_policy_mismatch")
    counts = Counter(_removal(row) for row in rows)
    if tuple(counts[r] for r in REMOVALS) != policy.removal_counts:
        _fail("removal_count_mismatch")
    retained = [row for row in rows if _removal(row) is None]
    prospective = sum(_prospective(*row.triple()) for row in retained)
    if len(retained) != policy.retained_count or prospective != policy.prospective_count:
        _fail("retained_population_mismatch")
    cells = Counter(row.cell() for row in retained)
    if any(not policy.minimum <= cells[c] <= policy.maximum for c in policy.cells if c[1] != "diagnosis"):
        _fail("retained_cell_coverage_failed")
    if _hashes(parent, PARENT_NAMES) != hashes:
        _fail("input_changed")
    return hashes, rows, retained


def _pool_module() -> Any:
    try:
        return importlib.import_module(".pmc.diagnosis_status", package=__package__)
    except ImportError:
        _fail("status_pool_module_unavailable")


def _status(row: _Row) -> str:
    return row.gold.rule_output["normalized_label"]


def _target(row: _Row) -> str:
    return row.gold.rule_output["target_id"]


def _contract(row: _Row) -> str:
    """Exact comparable output/proposition contract; never pool unrelated options."""
    return _digest([row.private.source_family.value, row.item.task_type.value, row.item.primitive.value,
                    row.gold.policy_id, row.gold.rule_version, row.item.question,
                    row.item.criteria.model_dump(mode="json"), row.gold.rule_output.get("target_id")])


def _pool_row(row: _Row, adapter: Any) -> None:
    item, gold, private = row.triple()
    out = gold.rule_output
    status = out.get("normalized_label")
    if (item.metadata.source_family.value != "pmc_patients" or private.source_family.value != "pmc_patients"
            or item.task_type.value != "diagnosis" or gold.rule_version != POOL_RULE_VERSION
            or item.metadata.generation_method != POOL_RULE_VERSION or gold.policy_id != POOL_POLICY_ID
            or gold.rule_id != f"{POOL_POLICY_ID}.{item.primitive.value}"
            or out.get("marker") != POOL_MARKER or out.get("full_context_checked") is not True
            or status not in STATUSES or type(out.get("assertion_positive")) is not bool
            or out["assertion_positive"] != (status == "present")
            or type(out.get("support_strength")) not in (int, float)
            or out["support_strength"] != (2 if status == "present" else 0)
            or not isinstance(out.get("target_id"), str) or not out["target_id"]
            or not isinstance(out.get("target_name"), str) or not out["target_name"]
            or item.state.get("target") != out["target_name"]):
        _fail("pool_policy_mismatch")
    if ((gold.answer.kind == "choice" and (gold.answer.option_id != status or gold.answer.acceptable_option_ids))
            or (gold.answer.kind == "noul" and
                (gold.answer.label is not (status == "present") or gold.answer.probability != float(status == "present")))
            or (gold.answer.kind == "score" and
                (gold.answer.value != (2 if status == "present" else 0) or gold.answer.tolerance != 0))):
        _fail("pool_status_gold_mismatch")
    # No truthy/falsy coercion of a broken adapter contract (e.g. False or None).
    reasons = adapter.candidate_eligibility(item, gold, private)
    if not isinstance(reasons, tuple) or reasons:
        _fail("pool_candidate_ineligible")


def _read_pool(pool: Path, pins: Mapping[str, str], parent: list[_Row], policy: Policy,
               adapter: Any) -> tuple[dict[str, str], dict[str, str], list[_Row]]:
    _pins(pins, set(POOL_NAMES))
    if adapter.MARKER != POOL_MARKER or adapter.RULE_VERSION != POOL_RULE_VERSION or adapter.POLICY_ID != POOL_POLICY_ID:
        _fail("pool_adapter_version_mismatch")
    # Every filename is fixed to the dedicated pool contract; no path supplied
    # by an untrusted row or manifest can redirect reads outside this bundle.
    base._directory(pool)
    manifest_bytes = _read(pool / "manifest.json")
    if hashlib.sha256(manifest_bytes).hexdigest() != pins["manifest"]:
        _fail("pool_manifest_mismatch")
    manifest = _json(manifest_bytes)
    if (not isinstance(manifest, dict) or manifest.get("marker") != POOL_MARKER
            or manifest.get("rule_version") != POOL_RULE_VERSION or manifest.get("schema_version") != "1.0.0"
            or manifest.get("research_only") is not True or manifest.get("release_ready") is not False
            or manifest.get("release_policy") != "restricted"):
        _fail("pool_manifest_mismatch")
    names = dict(POOL_NAMES)
    source_name = manifest.get("outputs", {}).get("sources", {}).get("filename")
    if source_name != POOL_NAMES["sources"]:
        _fail("unsafe_pool_filename")
    hashes = _hashes(pool, names)
    if hashes != dict(pins):
        _fail("pool_hash_mismatch")
    _outputs(manifest, names, hashes)
    inventory_file = _json(_read(pool / names["exclusions"]))
    inventory = manifest.get("blocked_inventory", {})
    union_keys = ("records", "source_clusters", "public_clusters")
    if not isinstance(inventory_file, dict) or any(key not in inventory_file for key in union_keys):
        _fail("invalid_blocked_inventory")
    blocked = {key: inventory_file[key] for key in union_keys}
    for values in blocked.values():
        if (not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values)
                or values != sorted(set(values))):
            _fail("invalid_blocked_inventory")
    if (inventory.get("union_sha256") != _digest(blocked)
            or inventory.get("record_count") != len(blocked["records"])
            or inventory.get("source_cluster_count") != len(blocked["source_clusters"])
            or inventory.get("public_cluster_count") != len(blocked["public_clusters"])
            or not isinstance(inventory.get("bindings"), list) or not inventory["bindings"]
            or any(inventory_file.get(key) != value for key, value in inventory.items())):
        _fail("blocked_inventory_mismatch")
    blocked_sets = [set(blocked[key]) for key in union_keys]
    # Pool inventory is the historical PMC union, not the MIMIC population.
    # Check all baseline identities independently as well, including removed rows.
    if any(any(value not in blocked_sets[k] for k, value in enumerate(row.keys()))
           for row in parent if row.private.source_family.value == "pmc_patients"):
        _fail("baseline_missing_from_blocked_inventory")
    for row in parent:
        for k, value in enumerate(row.keys()):
            blocked_sets[k].add(value)
    try:
        loaded = adapter.load_status_pool(pool)
    except Exception as exc:
        if isinstance(exc, getattr(adapter, "DiagnosisStatusError", ())) and str(exc).startswith("diagnosis_status."):
            _fail(str(exc))
        _fail("pool_loader_validation_failed")
    if not isinstance(loaded, list):
        _fail("pool_loader_contract_mismatch")
    rows = _rows(pool, names)
    if len(rows) != len(loaded):
        _fail("pool_loader_contract_mismatch")
    templates: dict[tuple[str, str], str] = {}
    target_names: dict[str, str] = {}
    records: dict[str, tuple[str, str, str]] = {}
    for row, triple in zip(rows, loaded):
        if (not isinstance(triple, tuple) or len(triple) != 3
                or any(type(left) is not type(right) or left.model_dump(mode="json") != right.model_dump(mode="json")
                       for left, right in zip(row.triple(), triple))):
            _fail("pool_loader_contract_mismatch")
        _pool_row(row, adapter)
        if row.cell() not in policy.cells or row.item.primitive.value not in policy.primitives:
            _fail("pool_taxonomy_mismatch")
        if any(value in blocked_sets[k] for k, value in enumerate(row.keys())):
            _fail("pool_blocked_source")
        key = (_target(row), row.item.primitive.value)
        contract = _contract(row)
        if key in templates and templates[key] != contract:
            _fail("status_dependent_template")
        templates[key] = contract
        target_name = row.gold.rule_output["target_name"]
        if _target(row) in target_names and target_names[_target(row)] != target_name:
            _fail("target_conflation")
        target_names[_target(row)] = target_name
        identity = (row.private.source_cluster_id, row.item.metadata.cluster_id, row.private.content_sha256)
        if row.private.source_record_id in records and records[row.private.source_record_id] != identity:
            _fail("source_conflation")
        records[row.private.source_record_id] = identity
    if _hashes(pool, names) != hashes:
        _fail("input_changed")
    return hashes, names, rows


def _availability(rows: list[_Row], policy: Policy) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in rows:
        groups[(row.item.organ.value, row.item.primitive.value, _target(row), _contract(row))][_status(row)].add(row.private.source_record_id)
    return [{"organ": key[0], "primitive": key[1], "target_id": key[2], "contract_sha256": key[3],
             "independent_records_by_status": {s: len(values[s]) for s in STATUSES},
             "locally_supported": all(len(values[s]) >= policy.contract_minority for s in STATUSES)}
            for key, values in sorted(groups.items())]


def _select(rows: list[_Row], retained: list[_Row], policy: Policy, seed: str) -> tuple[list[_Row] | None, dict[str, Any]]:
    try:
        import numpy as np
        import scipy
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        _fail("integer_solver_unavailable")
    availability = _availability(rows, policy)
    supported = {(a["organ"], a["primitive"], a["contract_sha256"]) for a in availability if a["locally_supported"]}
    ordered = sorted((r for r in rows if (r.item.organ.value, r.item.primitive.value, _contract(r)) in supported), key=lambda r: (
        hashlib.sha256((seed + ":" + r.item.item_id).encode()).digest(), r.item.item_id))
    diagnosis_cells = sorted(c for c in policy.cells if c[1] == "diagnosis")
    budget = min(policy.diagnosis_budget, 10 * policy.prospective_count - len(retained))
    diagnostics: dict[str, Any] = {"pool_count": len(rows), "locally_supported_candidates": len(ordered),
                                  "diagnosis_budget": budget, "contracts": availability,
                                  "solver": "scipy-highs-milp", "scipy_version": scipy.__version__}
    diagnostics["cells"] = [{"organ": organ, "task_type": task, "minimum": policy.minimum,
                              "maximum": policy.maximum,
                              "supported_independent_records": len({r.private.source_record_id for r in ordered if r.cell() == (organ, task)}),
                              "supported_private_clusters": len({r.private.source_cluster_id for r in ordered if r.cell() == (organ, task)}),
                              "supported_public_clusters": len({r.item.metadata.cluster_id for r in ordered if r.cell() == (organ, task)})}
                             for organ, task in diagnosis_cells]
    diagnostics["availability_note"] = "Per-contract counts are necessary, not sufficient: records and both cluster keys compete globally across targets, organs and primitive variants."
    if not ordered or budget < policy.minimum * len(diagnosis_cells):
        return None, diagnostics
    n = len(ordered)
    lower_bounds = [0] * n
    upper_bounds = [1] * n
    rr: list[int] = []
    cc: list[int] = []
    vv: list[int] = []
    lower: list[float] = []
    upper: list[float] = []

    def variable(cap: int = 1) -> int:
        index = len(upper_bounds)
        lower_bounds.append(0)
        upper_bounds.append(cap)
        return index

    def constraint(terms: Mapping[int, int], lo: float = -math.inf, hi: float = math.inf) -> None:
        row = len(lower)
        for j, value in sorted(terms.items()):
            if value:
                rr.append(row)
                cc.append(j)
                vv.append(value)
        lower.append(lo)
        upper.append(hi)

    def ones(indices: list[int]) -> dict[int, int]:
        return {j: 1 for j in indices}

    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    contracts: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    unique: dict[tuple[int, str], list[int]] = defaultdict(list)
    for j, row in enumerate(ordered):
        cells[row.cell()].append(j)
        groups[(row.item.organ.value, row.item.primitive.value)].append(j)
        contracts[(row.item.organ.value, row.item.primitive.value, _contract(row))].append(j)
        for k, value in enumerate(row.keys()):
            unique[(k, value)].append(j)
    for cell in diagnosis_cells:
        constraint(ones(cells[cell]), policy.minimum, policy.maximum)
    constraint(ones(list(range(n))), hi=budget)
    # Identical record/private/public conflict sets need just one constraint.
    for indices in sorted({tuple(js) for js in unique.values() if len(js) > 1}):
        constraint(ones(list(indices)), hi=1)
    active_contracts: list[int] = []
    for _, indices in sorted(contracts.items()):
        active = variable()
        active_contracts.append(active)
        constraint({**ones(indices), active: -policy.maximum}, hi=0)
        for status in STATUSES:
            members = [j for j in indices if _status(ordered[j]) == status]
            constraint({**ones(members), active: -policy.contract_minority}, lo=0)
            # Integer 5*n_status <= 4*n_total: no floating ratio tolerance.
            constraint({j: (1 if _status(ordered[j]) == status else -4) for j in indices}, hi=0)
    active_primitives: list[int] = []
    minority_support: list[int] = []
    for _, indices in sorted(groups.items()):
        active = variable()
        active_primitives.append(active)
        constraint({**ones(indices), active: -policy.maximum}, hi=0)
        constraint({**ones(indices), active: -1}, lo=0)
        for status in STATUSES:
            count = variable(policy.preferred_per_status)
            minority_support.append(count)
            constraint({**ones([j for j in indices if _status(ordered[j]) == status]), count: -1}, lo=0)
    # Lexicographic objectives, each frozen with an exact integer equality.
    # Coverage and useful minority support precede breadth, then sample count.
    objectives = [("organ_primitive_coverage", {j: 1 for j in active_primitives}),
                  ("preferred_status_support", {j: 1 for j in minority_support}),
                  ("two_status_contract_coverage", {j: 1 for j in active_contracts}),
                  ("selected_diagnosis_count", {j: 1 for j in range(n)}),
                  ("seeded_tie_break", {j: -(j + 1) for j in range(n)})]
    optimum: dict[str, int] = {}
    solution = None
    for name, objective in objectives:
        c = np.zeros(len(upper_bounds))
        for j, weight in objective.items():
            c[j] = -weight
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), len(upper_bounds))).tocsc()
        result = milp(c, integrality=np.ones(len(upper_bounds)),
                      bounds=Bounds(lower_bounds, upper_bounds),
                      constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0.0})
        if result.status == 2 and not optimum:
            return None, diagnostics
        if result.status != 0 or result.x is None or result.mip_gap is None or result.mip_gap > 1e-9:
            _fail("integer_solver_unconfirmed", diagnostics)
        solution = np.rint(result.x).astype(int)
        if np.max(np.abs(result.x - solution)) > 1e-5:
            _fail("integer_solver_unconfirmed")
        actual = matrix @ solution
        if (any(v < lo or v > hi for v, lo, hi in zip(actual, lower, upper))
                or any(v < lo or v > hi for v, lo, hi in zip(solution, lower_bounds, upper_bounds))):
            _fail("integer_solver_unconfirmed")
        value = sum(weight * int(solution[j]) for j, weight in objective.items())
        if abs(float(result.fun) + value) > 1e-5:
            _fail("integer_solver_unconfirmed")
        optimum[name] = value
        constraint(objective, value, value)
    diagnostics["lexicographic_objectives"] = optimum
    selected = sorted((ordered[j] for j in range(n) if solution[j] == 1), key=lambda r: r.item.item_id)
    return selected, diagnostics


def _label(row: _Row) -> str:
    value = base._label(row.gold)
    return "noul:unlabeled" if value is None else value


def _baselines(rows: list[_Row]) -> dict[str, Any]:
    """Empirical constant baselines on identical contracts, not model scores."""
    contracts: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    cells: dict[tuple[str, str, str, str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        key = (row.item.task_type.value, row.item.primitive.value, row.private.source_family.value, _contract(row))
        contracts[key][_label(row)] += 1
        cells[(row.item.organ.value, *key)][_label(row)] += 1
    details = [{"task_type": k[0], "primitive": k[1], "source_family": k[2], "contract_sha256": k[3],
                "count": sum(c.values()), "label_counts": dict(sorted(c.items())),
                "constant_correct": max(c.values()), "constant_accuracy": max(c.values()) / sum(c.values()),
                "one_class": len(c) == 1} for k, c in sorted(contracts.items())]
    summary: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for detail in details:
        summary[(detail["task_type"], detail["primitive"])].append(detail)
    strata = [{"organ": k[0], "task_type": k[1], "primitive": k[2], "source_family": k[3],
               "contract_sha256": k[4], "count": sum(c.values()), "label_counts": dict(sorted(c.items())),
               "one_class": len(c) == 1, "tiny": sum(c.values()) < 10}
              for k, c in sorted(cells.items())]
    return {"interpretation": "Empirical majority oracle per identical question/criteria/policy/target contract; no pooled incompatible option accuracy and no clinical balance claim.",
            "by_task_primitive": [{"task_type": k[0], "primitive": k[1], "count": sum(d["count"] for d in ds),
                                   "contract_count": len(ds), "one_class_contract_count": sum(d["one_class"] for d in ds),
                                   "contract_weighted_constant_accuracy": sum(d["constant_correct"] for d in ds) / sum(d["count"] for d in ds),
                                   "contract_macro_constant_accuracy": sum(d["constant_accuracy"] for d in ds) / len(ds)}
                                  for k, ds in sorted(summary.items())],
            "contracts": details, "organ_contract_strata": strata,
            "one_class_organ_strata": sum(s["one_class"] for s in strata),
            "tiny_one_class_organ_strata": sum(s["one_class"] and s["tiny"] for s in strata)}


def _diagnosis_report(rows: list[_Row], policy: Policy, availability: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    contracts: dict[tuple[str, str, str, str], Counter[str]] = defaultdict(Counter)
    primitive: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        groups[(row.item.organ.value, row.item.primitive.value)][_status(row)] += 1
        contracts[(row.item.organ.value, row.item.primitive.value, _target(row), _contract(row))][_status(row)] += 1
        primitive[row.item.primitive.value][_status(row)] += 1
    group_details = []
    for organ, task in sorted(policy.cells):
        if task != "diagnosis":
            continue
        for kind in policy.primitives:
            c = groups[(organ, kind)]
            group_details.append({"organ": organ, "primitive": kind, "count": sum(c.values()),
                                  "status_counts": {s: c[s] for s in STATUSES}, "omitted": not bool(c),
                                  "preferred_per_status_deficit": {s: max(0, policy.preferred_per_status - c[s]) for s in STATUSES}})
    selected_keys = set(contracts)
    return {"selected_count": len(rows),
            "by_primitive": [{"primitive": kind, "status_counts": {s: primitive[kind][s] for s in STATUSES}} for kind in policy.primitives],
            "by_organ_primitive": group_details,
            "target_contracts": [{"organ": k[0], "primitive": k[1], "target_id": k[2], "contract_sha256": k[3],
                                  "count": sum(c.values()), "status_counts": {s: c[s] for s in STATUSES},
                                  "constant_accuracy": max(c.values()) / sum(c.values())}
                                 for k, c in sorted(contracts.items())],
            "omitted_target_contracts": [{**a, "reason": "insufficient_two_status_support" if not a["locally_supported"] else "global_constraints_or_usefulness_priority"}
                                         for a in availability if (a["organ"], a["primitive"], a["target_id"], a["contract_sha256"]) not in selected_keys],
            "omitted_organ_primitives": sum(g["omitted"] for g in group_details),
            "minority_goal_deficit_groups": sum(any(g["preferred_per_status_deficit"].values()) for g in group_details)}


def _coverage(retained: list[_Row], selected: list[_Row], policy: Policy) -> dict[str, Any]:
    combined = retained + selected
    identities = _unique(combined)
    cells = Counter(row.cell() for row in combined)
    prospective = sum(_prospective(*row.triple()) for row in combined)
    if (set(cells) != set(policy.cells) or any(not policy.minimum <= cells[c] <= policy.maximum for c in policy.cells)
            or prospective != policy.prospective_count or 10 * prospective < len(combined)
            or len(selected) > policy.diagnosis_budget or any(row.cell()[1] == "diagnosis" for row in retained)):
        _fail("selected_coverage_failed")
    contracts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in selected:
        contracts[(row.item.organ.value, row.item.primitive.value, _contract(row))][_status(row)] += 1
    if any(set(c) != set(STATUSES) or min(c.values()) < policy.contract_minority
           or 5 * max(c.values()) > 4 * sum(c.values()) for c in contracts.values()):
        _fail("selected_status_balance_failed")
    cell_details = [{"organ": c[0], "task_type": c[1], "count": cells[c]} for c in sorted(cells)]
    selected_primitives = {(r.item.organ.value, r.item.primitive.value) for r in selected}
    omitted = [{"organ": organ, "task_type": "diagnosis", "primitive": primitive}
               for organ, task in sorted(policy.cells) if task == "diagnosis"
               for primitive in policy.primitives if (organ, primitive) not in selected_primitives]
    return {"selected_count": len(combined), "retained_parent_count": len(retained), "new_diagnosis_count": len(selected),
            "cell_count": len(cells), "prospective_mimic_in_hospital_death_noul_count": prospective,
            "prospective_fraction_minimum": "1/10", **identities,
            "cells": cell_details, "cells_below_10": [c for c in cell_details if c["count"] < 10],
            "omitted_diagnosis_primitives": omitted,
            "sparse_diagnosis": policy.minimum < 10,
            "limitations": [SPARSE_NOTE] if policy.minimum < 10 else []}


@dataclass
class _Prepared:
    report: dict[str, Any]
    rows: list[_Row]
    parent: Path
    pool: Path
    parent_hashes: dict[str, str]
    pool_hashes: dict[str, str]
    pool_names: dict[str, str]

    def unchanged(self) -> None:
        if (_hashes(self.parent, PARENT_NAMES) != self.parent_hashes
                or _hashes(self.pool, self.pool_names) != self.pool_hashes):
            _fail("input_changed")


def _prepare(parent_dir: str | Path, pool_dir: str | Path, *, expected_pool_hashes: Mapping[str, str],
             expected_parent_manifest_sha256: str, seed: str, policy: Policy, pool_adapter: Any) -> _Prepared:
    policy.validate()
    if not isinstance(seed, str) or not seed or len(seed) > 200:
        _fail("invalid_seed")
    parent, pool = _path(parent_dir), _path(pool_dir)
    if parent == pool:
        _fail("input_source_conflation")
    parent_hashes, original, retained = _read_parent(parent, expected_parent_manifest_sha256, policy)
    pool_hashes, pool_names, pool_rows = _read_pool(pool, expected_pool_hashes, original, policy,
                                                  _pool_module() if pool_adapter is None else pool_adapter)
    seed_sha = hashlib.sha256(seed.encode()).hexdigest()
    selected, diagnostics = _select(pool_rows, retained, policy, seed_sha)
    report: dict[str, Any] = {"research_discriminative_version": MARKER, "schema_version": "1.0.0",
                              "research_only": True, "release_ready": False, "release_policy": "restricted",
                              "parent_hashes": parent_hashes, "pool_hashes": pool_hashes,
                              "selection_seed_sha256": seed_sha, "policy": asdict(policy),
                              "limitations": [SPARSE_NOTE] if policy.minimum < 10 else [],
                              "removal_counts": dict(zip(REMOVALS, policy.removal_counts)),
                              "removal_interpretation": "Nondiscriminative groups, not findings of proven wrong gold. Retained rows and all mortality rows are unchanged; no medication/follow-up downsampling.",
                              "selection_diagnostics": diagnostics, "feasible": selected is not None}
    if selected is None:
        report["reason"] = "diagnosis_selection_infeasible"
        rows: list[_Row] = []
    else:
        rows = retained + selected
        report["coverage"] = _coverage(retained, selected, policy)
        report["diagnosis"] = _diagnosis_report(selected, policy, diagnostics["contracts"])
        report["constant_baselines"] = {"parent": _baselines(original), "retained_parent": _baselines(retained), "final": _baselines(rows)}
        report["selected_item_ids_sha256"] = base._ids_digest({r.item.item_id for r in rows})
        report["selected_exact_rows_sha256"] = _digest([[hashlib.sha256(line).hexdigest() for line in r.lines] for r in rows])
    report["plan_sha256"] = _digest(report)
    prepared = _Prepared(report, rows, parent, pool, parent_hashes, pool_hashes, pool_names)
    prepared.unchanged()
    return prepared


def plan_research_discriminative(parent_dir: str | Path, pool_dir: str | Path, *,
                                 expected_pool_hashes: Mapping[str, str], seed: str = "research-discriminative-v1",
                                 expected_parent_manifest_sha256: str = PARENT_SHA256,
                                 policy: Policy = Policy(), pool_adapter: Any = None) -> dict[str, Any]:
    """Verify pins and solve without creating any directory or writing any file.

    Returns feasibility diagnostics (including unsupported targets/primitive groups),
    comparable constant baselines, and a deterministic plan_sha256. A structurally
    invalid pool fails closed; an honestly scarce pool returns feasible=False.
    Production accepts Policy() or sparse_diagnosis_policy(); sparse mode must
    be chosen explicitly. Other policy overrides, pool_adapter, and parent pin
    overrides are for synthetic tests only.
    """
    try:
        return _prepare(parent_dir, pool_dir, expected_pool_hashes=expected_pool_hashes, seed=seed,
                        expected_parent_manifest_sha256=expected_parent_manifest_sha256,
                        policy=policy, pool_adapter=pool_adapter).report
    except DiscriminativeFailure:
        raise
    except base.ResearchFailure as exc:
        _fail(str(exc))
    except Exception:
        _fail("invalid_or_unsafe_input")


def build_research_discriminative(parent_dir: str | Path, pool_dir: str | Path, output_dir: str | Path, *,
                                  expected_pool_hashes: Mapping[str, str], expected_plan_sha256: str,
                                  seed: str = "research-discriminative-v1",
                                  expected_parent_manifest_sha256: str = PARENT_SHA256,
                                  policy: Policy = Policy(), pool_adapter: Any = None) -> dict[str, Any]:
    """Write a NEW 0700 staging sibling after re-verification, with only 0600 files.

    The caller supplies pins after verifying the pool; the plan digest is an
    automatic stale-plan guard, not a user approval or release attestation.
    Production policy choices are Policy() and sparse_diagnosis_policy(); neither
    relaxes the pinned parent population or source/hash verification.
    """
    try:
        parent, output = _path(parent_dir), _path(output_dir)
        _pins({"plan": expected_plan_sha256}, {"plan"})
        if (parent.parent != output.parent or output.parent.name != "staging"
                or not output.name.startswith("research-discriminative-") or not base._NAME.fullmatch(output.name)
                or output.exists() or output == _path(pool_dir)):
            _fail("unsafe_output")
        base._directory(output.parent)
        prepared = _prepare(parent, pool_dir, expected_pool_hashes=expected_pool_hashes, seed=seed,
                            expected_parent_manifest_sha256=expected_parent_manifest_sha256,
                            policy=policy, pool_adapter=pool_adapter)
        report = prepared.report
        if not report["feasible"]:
            _fail("diagnosis_selection_infeasible", report["selection_diagnostics"])
        if report["plan_sha256"] != expected_plan_sha256:
            _fail("plan_hash_mismatch")
        prepared.unchanged()
        stage = Path(tempfile.mkdtemp(prefix=".research-discriminative-", dir=output.parent))
        try:
            os.chmod(stage, 0o700)
            produced = {}
            for position, (role, name) in enumerate(base._NAMES.items()):
                path = stage / name
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as archive:
                        for row in prepared.rows:
                            archive.write(row.lines[position])
                    stream.flush()
                    os.fsync(stream.fileno())
                produced[role] = {"filename": name, "sha256": base._sha(path)}
            base._write(stage / "coverage.json", _canonical(report) + b"\n")
            produced["coverage"] = {"filename": "coverage.json", "sha256": base._sha(stage / "coverage.json")}
            manifest = {key: report[key] for key in ("research_discriminative_version", "schema_version", "research_only",
                        "release_ready", "release_policy", "selection_seed_sha256", "plan_sha256", "removal_counts",
                        "removal_interpretation", "selected_item_ids_sha256", "selected_exact_rows_sha256", "coverage", "policy", "limitations")}
            manifest.update(parent={role + "_sha256": digest for role, digest in prepared.parent_hashes.items()},
                            pool={role + "_sha256": digest for role, digest in prepared.pool_hashes.items()}, outputs=produced)
            base._write(stage / base._MANIFEST, _canonical(manifest) + b"\n")
            prepared.unchanged()
            output.mkdir(mode=0o700)
            try:
                os.chmod(output, 0o700)
                for name in (*base._NAMES.values(), "coverage.json", base._MANIFEST):
                    os.rename(stage / name, output / name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {"research_discriminative_version": MARKER, "manifest_sha256": base._sha(output / base._MANIFEST),
                    "plan_sha256": report["plan_sha256"], **report["coverage"]}
        finally:
            shutil.rmtree(stage)
    except DiscriminativeFailure:
        raise
    except base.ResearchFailure as exc:
        _fail(str(exc))
    except Exception:
        _fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline pinned discriminative research assembly; default is no-write planning")
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--pool-pins-json", required=True, type=Path, help="0600 JSON mapping manifest/items/gold/private/coverage/sources/exclusions to verified SHA-256")
    parser.add_argument("--seed", default="research-discriminative-v1")
    parser.add_argument("--allow-sparse-diagnosis", action="store_true",
                        help="Explicit production preset: minimum 2/cell, 1/status/contract; sparse coverage is not a robust benchmark")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    try:
        pins = _json(_read(_path(args.pool_pins_json)))
        policy = sparse_diagnosis_policy() if args.allow_sparse_diagnosis else Policy()
        if args.output is None:
            result = plan_research_discriminative(args.parent, args.pool, expected_pool_hashes=pins, seed=args.seed, policy=policy)
        else:
            result = build_research_discriminative(args.parent, args.pool, args.output, expected_pool_hashes=pins,
                                                   expected_plan_sha256=args.expected_plan_sha256, seed=args.seed, policy=policy)
        print(json.dumps(result, sort_keys=True))
        return 0 if result.get("feasible", True) else 2
    except base.ResearchFailure as exc:
        print(json.dumps({"error": str(exc), "diagnostics": getattr(exc, "diagnostics", {})}), file=sys.stderr)
        return 2
    except Exception:
        print(json.dumps({"error": "invalid_or_unsafe_input"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
