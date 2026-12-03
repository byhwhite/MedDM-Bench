"""Pin-bound, offline final research selection and anonymous Choice presentation.

This is NOT a formal G3 acceptance path. Production requires the independent
aligned child of the original screened pool; model-assisted G3 stays unreviewed,
research-only and restricted. No model/API is called here. Planning is read-only;
building requires the caller's pool pins and the exact plan hash. Screened-only
input is available solely through an explicit Python-only synthetic-test override.
Only a fresh staging sibling can be written. Noul/Score triplet lines are copied
verbatim. Choice IDs/gold are presentation-remapped, never clinically relabelled;
original option meanings and exact byte bindings live in a private audit file.

SciPy/HiGHS is required. No greedy selection or silent relaxation of the 50-cell
floor, 150-cell cap, source uniqueness, or prospective population is permitted.
Policy overrides and pool_adapter exist only for small synthetic offline tests.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unicodedata
from typing import Any, Mapping

from . import research_candidate as base
from . import research_discriminative as rd
from .research_expanded import _prospective
from .schemas import BenchmarkItem, GoldRecord

MARKER = "research-surplus-assembly-restricted-v3-presentation-eligibility"
PRESENTATION_ELIGIBILITY_VERSION = "choice-order-safety-v2-taxonomic-prefix"
ALIGNED_POOL_MARKER = "research-surplus-g3-aligned-v1"
ALIGNED_POOL_POLICY_ID = "research.surplus.independent_alignment"
ALIGNED_POOL_RULE_VERSION = "1"
ALIGNED_SELECTION = "original_screen_and_alignment_passed_not_quarantined"
PRESENTATION_VERSION = "anonymous-choice-cell-task-balanced-v1"
PARENT_SHA256 = "66158bf13e0fdaf3a058a0c20198e8513ae880e1932d307a68406cc8bcf34904"
PARENT_MARKER = "research-discriminative-restricted-v1"
PARENT_NAMES = {"manifest": "assembly_manifest.json", **base._NAMES, "coverage": "coverage.json"}
POOL_MARKER = "research-surplus-g3-screened-v1"
POOL_RULE_VERSION = "1"
POOL_POLICY_ID = "research.surplus.g3"
POOL_RULE_ID = "cited_generation_screen"
POOL_GENERATION_METHOD = "model_assisted"
POOL_SOURCE_VERSION = "research-surplus-source-reservoir-v1"
POOL_MODEL = "gpt-5.4-0305-global"
SCREEN_STATUS = "passed"
SCREEN_VERDICT = "无误"
POOL_NAMES = {"manifest": "manifest.json", "items": "items.jsonl", "gold": "gold.jsonl",
              "private": "private_provenance.jsonl", "screening": "screening.jsonl",
              "receipts": "receipts.jsonl", "source_cards": "source_cards.jsonl"}
OUTPUT_PREFIX = "research-surplus-assembled-"
LETTERS = "ABCDEFGHIJKLMNOPQRST"
Row = rd._Row
_canonical = rd._canonical
_digest = rd._digest
# These are parser contracts for the OLD finite-status rules, not a dictionary
# of clinical diagnoses/treatments for new concrete-answer Choice questions.
OLD_BINARY_TASKS = {"diagnosis", "differential_diagnosis", "treatment_procedure", "adverse_event_complication"}
ORDER_REFERENCE = re.compile(
    r"\b(?:options?|choices?|answers?)\s+(?:[A-T]|o\d+|\d+)\b|"
    r"\b(?:either|both)\s+[A-T]\s+(?:and|or)\s+[A-T]\b|"
    r"\b(?:all|none|both|either)\s+of\s+(?:the\s+)?(?:above|below)\b|"
    r"\b(?:first|second|third|fourth|last|previous|following)\s+(?:option|choice)\b", re.I)
OPTION_PREFIX = re.compile(r"(?:^|\n)\s*[A-T][.)]\s+", re.I)
# Case-sensitive, complete binomials only: an abbreviated genus is not an
# enumerated answer. Never exempt arbitrary "A. lowercase" or named references.
TAXON_PREFIX = re.compile(
    r"(?:H\. pylori|C\. difficile|E\. coli|S\. aureus|M\. tuberculosis|"
    r"S\. pneumoniae|H\. influenzae)\b")


class SurplusAssemblyFailure(base.ResearchFailure):
    def __init__(self, code: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}


def _fail(code: str, diagnostics: dict[str, Any] | None = None) -> None:
    raise SurplusAssemblyFailure(code, diagnostics)


@dataclass(frozen=True)
class Policy:
    cells: tuple[tuple[str, str], ...] = base._CELLS
    minimum: int = 50
    maximum: int = 150
    parent_count: int = 10035
    prospective_count: int = 1174
    prospective_positive: int = 314
    baseline_cell_deficit: int = 1086
    balance_minimum: int = 5
    useful_per_primitive: int = 3

    def validate(self) -> None:
        values = (self.minimum, self.maximum, self.parent_count, self.prospective_count,
                  self.prospective_positive, self.baseline_cell_deficit, self.balance_minimum,
                  self.useful_per_primitive)
        if (any(type(v) is not int or v < 0 for v in values)
                or not 1 <= self.minimum <= self.maximum or self.balance_minimum < 5
                or self.useful_per_primitive < 1 or self.parent_count < self.prospective_count
                or not 0 <= self.prospective_positive <= self.prospective_count
                or not self.cells or len(self.cells) != len(set(self.cells))
                or any(c not in base._CELLS for c in self.cells)):
            _fail("invalid_policy")


def _rank(seed: str, *values: str) -> bytes:
    return hashlib.sha256(_canonical([seed, *values])).digest()


def _normal(value: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", value).casefold().replace("_", " ")).split())


def _future(row: Row) -> bool:
    return _prospective(*row.triple())


def _read_parent(path: Path, pin: str, policy: Policy) -> tuple[dict[str, str], list[Row]]:
    rd._pins({"manifest": pin}, {"manifest"})
    hashes = rd._hashes(path, PARENT_NAMES)
    if hashes["manifest"] != pin:
        _fail("parent_manifest_mismatch")
    manifest = rd._json(rd._read(path / PARENT_NAMES["manifest"]))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0.0"
            or manifest.get("research_discriminative_version") != PARENT_MARKER
            or manifest.get("research_only") is not True or manifest.get("release_ready") is not False
            or manifest.get("release_policy") != "restricted"):
        _fail("parent_manifest_mismatch")
    rd._outputs(manifest, PARENT_NAMES, hashes)
    rows = rd._rows(path, PARENT_NAMES)
    rd._unique(rows)
    counts = Counter(r.cell() for r in rows)
    future = [r for r in rows if _future(r)]
    if (len(rows) != policy.parent_count or set(counts) != set(policy.cells)
            or any(c > policy.maximum for c in counts.values())
            or sum(max(0, policy.minimum - counts[c]) for c in policy.cells) != policy.baseline_cell_deficit
            or len(future) != policy.prospective_count
            or sum(r.gold.answer.label is True for r in future) != policy.prospective_positive
            or any(type(r.gold.answer.label) is not bool for r in future)
            or manifest.get("selected_item_ids_sha256") != base._ids_digest({r.item.item_id for r in rows})
            or manifest.get("coverage", {}).get("selected_count") != len(rows)
            or manifest.get("coverage", {}).get("cell_count") != len(policy.cells)):
        _fail("parent_population_mismatch")
    return hashes, rows


def _pool_module() -> Any:
    return importlib.import_module(".research_surplus", package=__package__)


def _read_pool(path: Path, pins: Mapping[str, str], parent: list[Row], policy: Policy,
               adapter: Any) -> tuple[dict[str, str], list[Row], dict[str, dict[str, Any]]]:
    rd._pins(pins, set(POOL_NAMES))
    hashes = rd._hashes(path, POOL_NAMES)
    if hashes != dict(pins):
        _fail("pool_hash_mismatch")
    manifest = rd._json(rd._read(path / POOL_NAMES["manifest"]))
    if (not isinstance(manifest, dict) or manifest.get("pool_marker", manifest.get("marker")) != POOL_MARKER
            or manifest.get("schema_version") != "1.0.0" or manifest.get("research_only") is not True
            or manifest.get("release_ready") is not False or manifest.get("release_policy") != "restricted"
            or manifest.get("selection_eligibility") != "screened_passed_only"
            or manifest.get("source_version") != POOL_SOURCE_VERSION
            or manifest.get("policy_id") != POOL_POLICY_ID or manifest.get("rule_version") != POOL_RULE_VERSION
            or manifest.get("configuration", {}).get("model") != POOL_MODEL
            or any(not isinstance(manifest.get(k), str) or not base._HEX.fullmatch(manifest[k])
                   for k in ("source_pool_sha256", "source_manifest_sha256"))):
        _fail("pool_manifest_mismatch")
    rd._outputs(manifest, POOL_NAMES, hashes)
    if (adapter.MARKER != POOL_MARKER or adapter.RULE_VERSION != POOL_RULE_VERSION
            or dict(adapter.POOL_NAMES) != POOL_NAMES):
        _fail("pool_adapter_version_mismatch")
    # The dedicated loader owns cited-source and source-card freshness checks;
    # formal G3 validators and review ledgers are deliberately never called.
    loaded = adapter.load_screened_pool(path, expected_manifest_sha256=pins["manifest"])
    rows = rd._rows(path, POOL_NAMES)
    if not isinstance(loaded, list) or len(loaded) != len(rows):
        _fail("pool_loader_contract_mismatch")
    screens: dict[str, dict[str, Any]] = {}
    all_screen_ids: set[str] = set()
    candidate_ids = {r.item.item_id for r in rows}
    for role, name in POOL_NAMES.items():
        if role != "manifest":
            if manifest["outputs"][role].get("count") != len(rd._read(path / name).splitlines()):
                _fail("pool_population_mismatch")
    for line in rd._read(path / POOL_NAMES["screening"]).splitlines():
        screen = rd._json(line)
        if not isinstance(screen, dict) or not isinstance(screen.get("item_id"), str):
            _fail("invalid_screen_binding")
        if screen["item_id"] in all_screen_ids:
            _fail("duplicate_screen_binding")
        all_screen_ids.add(screen["item_id"])
        if screen["item_id"] not in candidate_ids:
            # The producer loader replays ALL receipts/statuses. Pending/excluded
            # records may be present in that audit, but are not candidate rows.
            if screen.get("status") == SCREEN_STATUS or screen.get("excluded") is not True:
                _fail("screen_population_mismatch")
            continue
        if (screen.get("status") != SCREEN_STATUS or screen.get("excluded") is not False
                or screen.get("verdict") != SCREEN_VERDICT
                or any(screen.get(k) != manifest[k] for k in
                       ("source_pool_sha256", "source_manifest_sha256", "source_version"))
                or not isinstance(screen.get("card_id"), str) or not screen["card_id"]
                or any(not isinstance(screen.get(k), str) or not base._HEX.fullmatch(screen[k])
                       for k in ("generation_request_digest", "screen_request_digest"))
                or type(screen.get("error_probability")) not in (int, float)
                or not math.isfinite(screen["error_probability"])
                or not 0 <= screen["error_probability"] <= 1):
            _fail("screen_not_passed_or_unbound")
        # Probability is evidence to retain, NEVER a >=.8 / <=.8 acceptance rule.
        screens[screen["item_id"]] = screen
    if set(screens) != candidate_ids:
        _fail("screen_population_mismatch")
    if (manifest.get("count") != len(rows)
            or any(manifest["outputs"][role].get("count") != len(rows) for role in ("items", "gold", "private"))):
        _fail("pool_population_mismatch")
    _validate_pool_rows(rows, loaded, parent, policy, screens)
    return hashes, rows, screens


def _validate_pool_rows(rows: list[Row], loaded: Any, parent: list[Row], policy: Policy,
                        screens: Mapping[str, Mapping[str, Any]]) -> None:
    """Assembly's identity/typed-gold checks, independent of producer audit replay."""
    if not isinstance(loaded, list) or len(loaded) != len(rows):
        _fail("pool_loader_contract_mismatch")
    blocked = [set(r.keys()[k] for r in parent) for k in range(3)]
    old_ids = {r.item.item_id for r in parent}
    old_refs = {r.private.provenance_ref for r in parent}
    source_records: dict[str, tuple[str, str, str]] = {}
    for row, triple in zip(rows, loaded):
        if (not isinstance(triple, tuple) or len(triple) != 3 or any(
                type(a) is not type(b) or a.model_dump(mode="json") != b.model_dump(mode="json")
                for a, b in zip(row.triple(), triple))):
            _fail("pool_loader_contract_mismatch")
        item, gold, private = row.triple()
        if (item.metadata.gold_grade.value != "G3" or gold.grade.value != "G3"
                or item.metadata.reviewed is not False or item.metadata.generation_method != POOL_GENERATION_METHOD
                or item.metadata.source_family.value != "pmc_patients"
                or gold.policy_id != POOL_POLICY_ID or gold.rule_id != POOL_RULE_ID
                or gold.rule_version != POOL_RULE_VERSION or gold.reviewer is not None
                or row.cell() not in policy.cells or _future(row)):
            _fail("pool_model_contract_mismatch")
        if (any(value in blocked[k] for k, value in enumerate(row.keys()))
                or item.item_id in old_ids or private.provenance_ref in old_refs):
            _fail("pool_baseline_identity_collision")
        identity = (private.source_cluster_id, item.metadata.cluster_id, private.content_sha256)
        if private.source_record_id in source_records and source_records[private.source_record_id] != identity:
            _fail("pool_source_conflation")
        source_records[private.source_record_id] = identity
        screen = screens[item.item_id]
        binding_keys = ("card_id", "status", "excluded", "verdict", "error_probability",
                        "generation_request_digest", "screen_request_digest", "source_pool_sha256",
                        "source_manifest_sha256", "source_version")
        if (any(private.locator.get(k) != screen[k] for k in binding_keys)
                or not isinstance(private.locator.get("source_locator"), dict)):
            _fail("screen_private_binding_mismatch")
        if gold.answer.kind == "noul" and type(gold.answer.label) is not bool:
            _fail("observed_noul_label_required")
        if gold.answer.kind == "score" and gold.answer.value not in (0, 1, 2):
            _fail("observed_score_level_required")
        # Presentation eligibility is a selection filter, not a pool-integrity
        # failure. All identities and producer bindings are checked first.


@dataclass
class _PoolInput:
    hashes: dict[str, str]
    names: dict[str, str]
    rows: list[Row]
    bindings: dict[str, dict[str, Any]]
    marker: str
    parent_dir: Path | None = None
    parent_hashes: dict[str, str] | None = None


def _read_aligned_pool(path: Path, pins: Mapping[str, str], parent: list[Row], policy: Policy) -> _PoolInput:
    """Use the dedicated replay/subset/quarantine verifier, never replace it.

    The six child roles are pinned explicitly. The original seven parent roles
    are transitively pinned by the child's pinned parent manifest, independently
    hashed here before/after verification, then rechecked through final writing.
    No model probability threshold or receipt interpretation is added here.
    """
    adapter = importlib.import_module(".research_surplus_alignment", package=__package__)
    if (adapter.MARKER != ALIGNED_POOL_MARKER or adapter.POLICY_ID != ALIGNED_POOL_POLICY_ID
            or adapter.RULE_VERSION != ALIGNED_POOL_RULE_VERSION or adapter.MODEL != POOL_MODEL):
        _fail("alignment_adapter_version_mismatch")
    names = dict(adapter.POOL_NAMES)
    if (set(names) != {"manifest", "items", "gold", "private", "alignment", "receipts"}
            or any(not isinstance(name, str) or Path(name).name != name or name in ("", ".", "..")
                   for name in names.values()) or len(set(names.values())) != len(names)):
        _fail("alignment_adapter_files_mismatch")
    rd._pins(pins, set(names))
    hashes = rd._hashes(path, names)
    if hashes != dict(pins):
        _fail("pool_hash_mismatch")
    manifest = rd._json(rd._read(path / names["manifest"]))
    if (not isinstance(manifest, dict) or manifest.get("pool_marker") != ALIGNED_POOL_MARKER
            or manifest.get("schema_version") != "1.0.0" or manifest.get("research_only") is not True
            or manifest.get("release_ready") is not False or manifest.get("release_policy") != "restricted"
            or manifest.get("selection_eligibility") != ALIGNED_SELECTION
            or manifest.get("policy_id") != ALIGNED_POOL_POLICY_ID
            or manifest.get("rule_version") != ALIGNED_POOL_RULE_VERSION
            or manifest.get("source_version") != POOL_SOURCE_VERSION
            or any(not isinstance(manifest.get(k), str) or not base._HEX.fullmatch(manifest[k])
                   for k in ("source_pool_sha256", "source_manifest_sha256", "parent_manifest_sha256"))
            or not isinstance(manifest.get("parent_base_pool_dir"), str)
            or not Path(manifest["parent_base_pool_dir"]).is_absolute()):
        _fail("aligned_pool_manifest_mismatch")
    rd._outputs(manifest, names, hashes)
    parent_dir = rd._path(manifest["parent_base_pool_dir"])
    if parent_dir == path:
        _fail("input_source_conflation")
    parent_hashes = rd._hashes(parent_dir, POOL_NAMES)
    if parent_hashes["manifest"] != manifest["parent_manifest_sha256"]:
        _fail("aligned_parent_manifest_mismatch")
    parent_manifest = rd._json(rd._read(parent_dir / POOL_NAMES["manifest"]))
    rd._outputs(parent_manifest, POOL_NAMES, parent_hashes)
    if any(manifest[k] != parent_manifest.get(k) for k in
           ("source_pool_sha256", "source_manifest_sha256", "source_version")):
        _fail("aligned_source_binding_mismatch")
    try:
        loaded = adapter.load_aligned_pool(path, expected_manifest_sha256=pins["manifest"])
    except adapter.base.SurplusFailure as exc:
        # Producer exceptions are constant safe codes, never raw provider text.
        _fail(str(exc))
    rows = rd._rows(path, names)
    # The dedicated loader already proved exact parent bytes, all three true
    # judgment axes, excluded=false, immutable original screen and quarantine.
    # Extract private join metadata only; do not independently reparse trust.
    screens = {row.item.item_id: dict(row.private.locator) for row in rows}
    _validate_pool_rows(rows, loaded, parent, policy, screens)
    source_keys = ("source_pool_sha256", "source_manifest_sha256", "source_version")
    if any(any(row.private.locator.get(k) != manifest[k] for k in source_keys) for row in rows):
        _fail("aligned_source_binding_mismatch")
    audit = {entry["item_id"]: entry for entry in
             (rd._json(line) for line in rd._read(path / names["alignment"]).splitlines())}
    bindings = {row.item.item_id: screens[row.item.item_id] | {"alignment": audit[row.item.item_id]} for row in rows}
    if (rd._hashes(path, names) != hashes or rd._hashes(parent_dir, POOL_NAMES) != parent_hashes):
        _fail("input_changed")
    return _PoolInput(hashes, names, rows, bindings, ALIGNED_POOL_MARKER, parent_dir, parent_hashes)


def _read_pool_input(path: Path, pins: Mapping[str, str], parent: list[Row], policy: Policy,
                     pool_adapter: Any, test_only_allow_screened_pool: bool) -> _PoolInput:
    if type(test_only_allow_screened_pool) is not bool:
        _fail("invalid_selection_argument")
    if not isinstance(pins, Mapping) or not isinstance(pins.get("manifest"), str):
        _fail("explicit_hash_pins_required")
    rd._pins({"manifest": pins["manifest"]}, {"manifest"})
    raw = rd._read(path / "manifest.json")
    if hashlib.sha256(raw).hexdigest() != pins["manifest"]:
        _fail("pool_hash_mismatch")
    manifest = rd._json(raw)
    marker = manifest.get("pool_marker", manifest.get("marker")) if isinstance(manifest, dict) else None
    if marker == ALIGNED_POOL_MARKER:
        if pool_adapter is not None or test_only_allow_screened_pool:
            _fail("aligned_pool_requires_dedicated_loader")
        return _read_aligned_pool(path, pins, parent, policy)
    if marker != POOL_MARKER or not test_only_allow_screened_pool:
        _fail("aligned_pool_required")
    # This override is intentionally absent from the CLI and forbidden under the
    # full production policy/pin, even if an application accidentally passes it.
    if policy == Policy() or pool_adapter is None:
        _fail("screened_fixture_override_requires_synthetic_policy_and_adapter")
    hashes, rows, screens = _read_pool(path, pins, parent, policy, pool_adapter)
    return _PoolInput(hashes, dict(POOL_NAMES), rows, screens, POOL_MARKER)


def _choice_safe(row: Row) -> None:
    if row.item.primitive.value != "choice":
        return
    text = [row.item.question, row.item.criteria.instructions]
    text.extend(v for o in row.item.criteria.options for v in (o.label, o.description or ""))

    # Source narrative is unchanged evidence, not option instructions. A source
    # saying "all of the above" about its own prior clinical observations is not
    # a presentation anchor in the question/options and must not be rewritten.
    if any(ORDER_REFERENCE.search(v) for v in text):
        _fail("choice_order_reference")
    for value in text:
        for match in OPTION_PREFIX.finditer(value):
            if not TAXON_PREFIX.match(value[match.start():].lstrip()):
                _fail("choice_order_reference")
    # Explicit references to an old stable semantic identifier cannot survive an
    # anonymous remap either. Ordinary clinical labels remain untouched.
    for option in row.item.criteria.options:
        if re.fullmatch(r"[A-Ta-t]|o\d+|\d+", option.id):
            continue
        anchor = re.compile(r"\b(?:option|choice|answer)(?:\s+id)?\s+[\"'`]?" + re.escape(option.id) + r"\b", re.I)
        if any(anchor.search(v) for v in text):
            _fail("choice_order_reference")


def _presentation_eligible(rows: list[Row], origin: str) -> tuple[list[Row], list[dict[str, str]]]:
    eligible, excluded = [], []
    for row in rows:
        try:
            _choice_safe(row)
        except SurplusAssemblyFailure as exc:
            if str(exc) != "choice_order_reference":
                raise
            excluded.append({"item_id": row.item.item_id, "origin": origin,
                             "reason": "presentation_ineligible", "detail": str(exc)})
        else:
            eligible.append(row)
    return eligible, sorted(excluded, key=lambda entry: entry["item_id"])


def _label(row: Row) -> str:
    answer = row.gold.answer
    if answer.kind == "noul":
        if type(answer.label) is not bool:
            _fail("observed_noul_label_required")
        return "true" if answer.label else "false"
    if answer.kind == "score":
        if answer.value not in (0, 1, 2):
            _fail("observed_score_level_required")
        return str(int(answer.value))
    option = next(o for o in row.item.criteria.options if o.id == answer.option_id)
    # Local o1 or A is a presentation key, NOT a clinical answer class.
    return _normal(option.label)


def _target(row: Row) -> str:
    output = row.gold.rule_output
    target = output.get("semantic_target", output.get("target_id"))
    return _normal(target) if isinstance(target, str) and target.strip() else ""


def _binary_choice(row: Row) -> bool:
    if row.gold.answer.kind != "choice" or len(row.item.criteria.options) != 2:
        return False
    output = row.gold.rule_output
    old = (row.gold.policy_id in ("pmc.local.explicit_assertion.v2.6", "pmc.research.target_diagnosis_status")
           and row.item.task_type.value in OLD_BINARY_TASKS)
    # A generated concrete two-diagnosis question may also mention a positive
    # assertion; that does not turn its clinical options into present/absent.
    return type(output.get("assertion_positive")) is bool and old


def semantic_contract(row: Row) -> tuple[str, ...]:
    """Order/version/question invariant; concrete clinical choices are not singletons."""
    return (row.item.organ.value, row.item.task_type.value, row.private.source_family.value,
            row.item.primitive.value, _target(row))


@dataclass
class _Group:
    key: tuple[str, ...]
    labels: dict[int, str]
    hard: bool
    numerator: int  # preferred majority numerator, denominator always 10


def _groups(rows: list[Row]) -> list[_Group]:
    groups: dict[tuple[str, ...], _Group] = {}

    def add(key: tuple[str, ...], j: int, label: str, hard: bool, preferred: int) -> None:
        if key not in groups:
            groups[key] = _Group(key, {}, hard, preferred)
        groups[key].labels[j] = label

    for j, row in enumerate(rows):
        if _future(row):
            continue
        organ, task, source, primitive, target = semantic_contract(row)
        key = (organ, task, source, primitive)
        label = _label(row)
        if primitive in ("noul", "score"):
            preferred = 7 if primitive == "noul" else 8
            add((*key, "all_targets"), j, label, True, preferred)
            if target:
                add((*key, "target", target), j, label, True, preferred)
        elif _binary_choice(row):
            polarity = "true" if row.gold.rule_output["assertion_positive"] else "false"
            add((*key, "binary_status"), j, polarity, True, 7)
            if target:
                add((*key, "target", target), j, polarity, True, 7)
        else:
            add((*key, "clinical_answer"), j, label, False, 8)
        # A separate positive-proposition diagnostic prevents a skewed status
        # cell being hidden by primitive splitting (notably pancreas 147/3).
        polarity = None
        if primitive == "noul":
            polarity = label
        elif primitive == "score" and label in ("0", "2"):
            polarity = "true" if label == "2" else "false"
        elif _binary_choice(row):
            polarity = "true" if row.gold.rule_output["assertion_positive"] else "false"
        if polarity is not None:
            # Diagnosis target-status questions must not mix different diseases.
            suffix = target if task == "diagnosis" and target else "positive_proposition"
            add((organ, task, source, "binary_proposition", suffix), j, polarity,
                task == "treatment_procedure", 7 if task == "treatment_procedure" else 8)
    return [groups[k] for k in sorted(groups)]


def _group_report(rows: list[Row], policy: Policy) -> list[dict[str, Any]]:
    reports = []
    for group in _groups(rows):
        counts = Counter(group.labels.values())
        n = sum(counts.values())
        reports.append({"organ": group.key[0], "task_type": group.key[1], "source_family": group.key[2],
                        "primitive": group.key[3], "contract": list(group.key[4:]),
                        "contract_sha256": _digest(group.key), "count": n, "label_counts": dict(sorted(counts.items())),
                        "constant_accuracy": max(counts.values()) / n,
                        "hard_comparable_contract": group.hard,
                        "tiny": n < policy.balance_minimum,
                        "exceeds_80_percent": n >= policy.balance_minimum and 5 * max(counts.values()) > 4 * n,
                        "exceeds_preferred": n >= policy.balance_minimum and 10 * max(counts.values()) > group.numerator * n})
    return reports


def _requests(parent: list[Row], pool: list[Row], selected: list[Row] | None, policy: Policy) -> list[dict[str, Any]]:
    reference = parent if selected is None else selected
    old = Counter(r.cell() for r in reference)
    available: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in pool:
        available[r.cell()].add(r.private.source_record_id)
    requests = []
    for cell in sorted(policy.cells):
        deficit = max(0, policy.minimum - old[cell])
        if deficit:
            requests.append({"organ": cell[0], "task_type": cell[1], "primitive": "any",
                             "requested_label": "source_supported_diverse_answers", "reason": "cell_minimum",
                             "needed": deficit, "available_pool_independent_records": len(available[cell]),
                             "additional_lower_bound": max(0, deficit - len(available[cell])) if selected is None else deficit})
    for group in _group_report(reference, policy):
        if not group["exceeds_80_percent"]:
            continue
        counts = group["label_counts"]
        majority = max(counts, key=lambda value: (counts[value], value))
        primitive = group["primitive"]
        if primitive in ("noul", "binary_proposition") or group["contract"] == ["binary_status"]:
            labels = [v for v in ("false", "true") if v != majority]
        elif primitive == "score":
            labels = [v for v in ("0", "1", "2") if v != majority]
        elif primitive == "choice" and majority in ("false", "true"):
            labels = [v for v in ("false", "true") if v != majority]
        else:
            labels = ["different_source_supported_clinical_answer"]
        needed = max(0, math.ceil(5 * counts[majority] / 4) - group["count"])
        at_cap = old[(group["organ"], group["task_type"])] >= policy.maximum
        replacements = max(0, math.ceil((5 * counts[majority] - 4 * group["count"]) / 5))
        requests.append({k: group[k] for k in ("organ", "task_type", "source_family", "primitive", "contract")}
                        | {"requested_labels": labels, "reason": "semantic_minority", "needed": needed,
                           "majority_label": majority, "majority_count": counts[majority],
                           "hard_comparable_contract": group["hard_comparable_contract"],
                           "replacement_at_cell_cap": at_cap,
                           "replacement_lower_bound": replacements if at_cap else 0,
                           "note": "Lower bound without competing source keys/cell caps; use fresh cited evidence, never change gold. Binary status repair requires that same proposition, not an unrelated clinical answer."})
    return requests


def _select(parent: list[Row], pool: list[Row], policy: Policy, seed: str, *,
            relax_balance: bool = False) -> tuple[list[Row] | None, dict[str, Any]]:
    try:
        import numpy as np
        import scipy
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        _fail("integer_solver_unavailable")
    rows = sorted(parent + pool, key=lambda r: (_rank(seed, r.item.item_id), r.item.item_id))
    old_ids = {r.item.item_id for r in parent}
    n = len(rows)
    diagnostics: dict[str, Any] = {"solver": "scipy-highs-milp", "scipy_version": scipy.__version__,
                                 "pool_count": len(pool), "total_cap": 10 * policy.prospective_count,
                                 "baseline_minimum_deficit": policy.baseline_cell_deficit,
                                 "relaxed_balance": relax_balance}
    lb = [int(_future(r)) for r in rows]
    eligible, _ = _presentation_eligible(rows, "selection")
    eligible_ids = {r.item.item_id for r in eligible}
    ub = [int(r.item.item_id in eligible_ids) for r in rows]
    rr: list[int] = []
    cc: list[int] = []
    vv: list[int] = []
    lower: list[float] = []
    upper: list[float] = []

    def variable(cap: int) -> int:
        j = len(ub)
        lb.append(0)
        ub.append(cap)
        return j

    def constraint(terms: Mapping[int, int], lo: float = -math.inf, hi: float = math.inf) -> None:
        index = len(lower)
        for j, weight in terms.items():
            if weight:
                rr.append(index)
                cc.append(j)
                vv.append(weight)
        lower.append(lo)
        upper.append(hi)

    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    identities: dict[tuple[int, str], list[int]] = defaultdict(list)
    primitives: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for j, row in enumerate(rows):
        cells[row.cell()].append(j)
        primitives[(*row.cell(), row.item.primitive.value)].append(j)
        for k, value in enumerate(row.keys()):
            identities[(k, value)].append(j)
    for cell in policy.cells:
        constraint({j: 1 for j in cells[cell]}, policy.minimum, policy.maximum)
    constraint({j: 1 for j in range(n)}, hi=10 * policy.prospective_count)
    for indices in sorted({tuple(js) for js in identities.values() if len(js) > 1}):
        constraint({j: 1 for j in indices}, hi=1)
    hard_slack: dict[int, int] = {}
    preferred_slack: dict[int, int] = {}
    for group in _groups(rows):
        js = list(group.labels)
        if len(js) < policy.balance_minimum:
            continue
        cap = min(len(js), policy.maximum)
        active = variable(1)
        # active iff selected population >= 5. Tiny original contracts remain
        # reported. A populated hard contract may retire WHOLE (0) or remain
        # useful (>=5), never shrink to 1..4 just to evade its majority bound.
        constraint({**{j: 1 for j in js}, active: -cap}, hi=policy.balance_minimum - 1)
        constraint({**{j: 1 for j in js}, active: -policy.balance_minimum}, lo=0)
        if group.hard and sum(rows[j].item.item_id in old_ids for j in js) >= policy.balance_minimum:
            constraint({**{j: 1 for j in js}, active: -cap}, hi=0)
        for label in sorted(set(group.labels.values())):
            if group.hard:
                terms = {j: 1 if group.labels[j] == label else -4 for j in js}
                terms[active] = 5 * cap
                if relax_balance:
                    slack = variable(5 * cap)
                    hard_slack[slack] = -1
                    terms[slack] = -1
                constraint(terms, hi=5 * cap)
            slack = variable(10 * cap)
            preferred_slack[slack] = -1
            terms = {j: 10 - group.numerator if group.labels[j] == label else -group.numerator for j in js}
            terms.update({active: 10 * cap, slack: -1})
            constraint(terms, hi=10 * cap)
    useful: dict[int, int] = {}
    for js in primitives.values():
        count = variable(policy.useful_per_primitive)
        constraint({**{j: 1 for j in js}, count: -1}, lo=0)
        useful[count] = 1
    objectives: list[tuple[str, dict[int, int]]] = []
    if relax_balance:
        objectives.append(("minimum_hard_balance_excess", hard_slack))
    objectives.extend([
        ("maximum_retained_parent", {j: 1 for j, r in enumerate(rows) if r.item.item_id in old_ids}),
        ("minimum_preferred_majority_excess", preferred_slack),
        ("useful_primitive_diversity", useful),
        ("minimum_fresh_additions", {j: -1 for j, r in enumerate(rows) if r.item.item_id not in old_ids}),
        ("seeded_tie_break", {j: -(j + 1) for j in range(n)}),
    ])
    optimum: dict[str, int] = {}
    solution = None
    for name, objective in objectives:
        if not objective:
            continue
        c = np.zeros(len(ub))
        for j, weight in objective.items():
            c[j] = -weight
        matrix = coo_matrix((vv, (rr, cc)), shape=(len(lower), len(ub))).tocsc()
        result = milp(c, integrality=np.ones(len(ub)), bounds=Bounds(lb, ub),
                      constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap": 0.0})
        if result.status == 2 and not optimum:
            diagnostics["proven_infeasible"] = True
            return None, diagnostics
        if result.status != 0 or result.x is None or result.mip_gap is None or result.mip_gap > 1e-9:
            _fail("integer_solver_unconfirmed", diagnostics)
        solution = np.rint(result.x).astype(int)
        actual = matrix @ solution
        if (np.max(np.abs(result.x - solution)) > 1e-5
                or any(x < a or x > b for x, a, b in zip(actual, lower, upper))
                or any(x < a or x > b for x, a, b in zip(solution, lb, ub))):
            _fail("integer_solver_unconfirmed")
        value = sum(weight * int(solution[j]) for j, weight in objective.items())
        if abs(float(result.fun) + value) > 1e-5:
            _fail("integer_solver_unconfirmed")
        optimum[name] = value
        constraint(objective, value, value)
    diagnostics["lexicographic_objectives"] = optimum
    return sorted((rows[j] for j in range(n) if solution[j]), key=lambda r: r.item.item_id), diagnostics


def balance_choice_presentation(rows: list[Row], seed: str) -> tuple[list[Row], list[dict[str, Any]], list[dict[str, Any]]]:
    """Both cell and task/cardinality primary-gold position spreads are <= 1.

    Every cell contributes the same floor to each letter. Its remainder goes to
    currently least-used global letters; thus both invariants hold inductively.
    Gold is consulted OFFLINE only, once; every evaluated model sees identical
    frozen bytes. Other options are independently hash-shuffled.
    """
    groups: dict[tuple[str, int], dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.item.primitive.value == "choice":
            _choice_safe(row)
            groups[(row.item.task_type.value, len(row.item.criteria.options))][row.item.organ.value].append(row)
    transformed: dict[str, Row] = {}
    audits: dict[str, dict[str, Any]] = {}
    reports = []
    for (task, cardinality), cells in sorted(groups.items()):
        global_counts = [0] * cardinality
        for organ in sorted(cells, key=lambda o: (_rank(seed, task, str(cardinality), o), o)):
            members = sorted(cells[organ], key=lambda r: (_rank(seed, "placement", r.item.item_id), r.item.item_id))
            floor, remainder = divmod(len(members), cardinality)
            counts = [floor] * cardinality
            letters = sorted(range(cardinality), key=lambda p: (
                global_counts[p], _rank(seed, "remainder", task, organ, LETTERS[p]), p))
            for p in letters[:remainder]:
                counts[p] += 1
            slots = [(p, k) for p, count in enumerate(counts) for k in range(count)]
            slots.sort(key=lambda s: (_rank(seed, "slots", task, organ, str(cardinality), str(s)), s))
            for row, (position, _) in zip(members, slots):
                original_item = rd._json(row.lines[0])
                original_gold = rd._json(row.lines[1])
                options = original_item["criteria"]["options"]
                answer = original_gold["answer"]
                correct = next(o for o in options if o["id"] == answer["option_id"])
                others = sorted((o for o in options if o["id"] != correct["id"]), key=lambda o: (
                    _rank(seed, "distractor", row.item.item_id, o["id"]), o["id"]))
                reordered = others[:position] + [correct] + others[position:]
                mapping = {o["id"]: LETTERS[p] for p, o in enumerate(reordered)}
                shown_item = {**original_item, "criteria": {**original_item["criteria"],
                              "options": [{**o, "id": LETTERS[p]} for p, o in enumerate(reordered)]}}
                shown_gold = {**original_gold, "answer": {**answer, "option_id": mapping[answer["option_id"]],
                              "acceptable_option_ids": [mapping[o] for o in answer.get("acceptable_option_ids", [])]}}
                displayed = Row(BenchmarkItem.model_validate(shown_item), GoldRecord.model_validate(shown_gold),
                                row.private, (_canonical(shown_item) + b"\n", _canonical(shown_gold) + b"\n", row.lines[2]))
                audit = {"item_id": row.item.item_id, "provenance_ref": row.private.provenance_ref,
                         "presentation_version": PRESENTATION_VERSION, "original_options": options,
                         "original_answer": answer, "semantic_id_to_display_letter": mapping,
                         "original_triplet_sha256": [hashlib.sha256(line).hexdigest() for line in row.lines],
                         "displayed_triplet_sha256": [hashlib.sha256(line).hexdigest() for line in displayed.lines],
                         "correct_position": position, "correct_letter": LETTERS[position]}
                validate_presentation(row, displayed, audit)
                transformed[row.item.item_id] = displayed
                audits[row.item.item_id] = audit
            global_counts = [a + b for a, b in zip(global_counts, counts)]
            reports.append({"organ": organ, "task_type": task, "number_choices": cardinality,
                            "position_counts": dict(zip(LETTERS[:cardinality], counts)), "spread": max(counts) - min(counts)})
        reports.append({"organ": None, "task_type": task, "number_choices": cardinality,
                        "position_counts": dict(zip(LETTERS[:cardinality], global_counts)),
                        "spread": max(global_counts) - min(global_counts)})
    if any(r["spread"] > 1 for r in reports):
        _fail("position_balance_failed")
    return ([transformed.get(r.item.item_id, r) for r in rows],
            [audits[k] for k in sorted(audits)], reports)


def validate_presentation(original: Row, displayed: Row, audit: Mapping[str, Any]) -> None:
    """Independent inverse check; old rule_output remains in original semantics."""
    before_i, before_g = [rd._json(line) for line in original.lines[:2]]
    after_i, after_g = [rd._json(line) for line in displayed.lines[:2]]
    mapping = audit.get("semantic_id_to_display_letter", {})
    old_options = before_i["criteria"]["options"]
    new_options = after_i["criteria"]["options"]
    if (set(mapping) != {o["id"] for o in old_options}
            or set(mapping.values()) != set(LETTERS[:len(old_options)])
            or [o["id"] for o in new_options] != list(LETTERS[:len(old_options)])
            or audit.get("original_options") != old_options or audit.get("original_answer") != before_g["answer"]
            or audit.get("item_id") != original.item.item_id
            or audit.get("provenance_ref") != original.private.provenance_ref
            or audit.get("presentation_version") != PRESENTATION_VERSION
            or displayed.lines[2] != original.lines[2]):
        _fail("presentation_mapping_mismatch")
    expected = {mapping[o["id"]]: {**o, "id": mapping[o["id"]]} for o in old_options}
    if {o["id"]: o for o in new_options} != expected:
        _fail("presentation_meaning_changed")
    reconstructed = {**after_i, "criteria": {**after_i["criteria"], "options": old_options}}
    new_answer = {**before_g["answer"], "option_id": mapping[before_g["answer"]["option_id"]],
                  "acceptable_option_ids": [mapping[o] for o in before_g["answer"].get("acceptable_option_ids", [])]}
    if (reconstructed != before_i or after_g != {**before_g, "answer": new_answer}
            or audit.get("correct_letter") != new_answer["option_id"]
            or audit.get("correct_position") != LETTERS.index(new_answer["option_id"])
            or audit.get("original_triplet_sha256") != [hashlib.sha256(v).hexdigest() for v in original.lines]
            or audit.get("displayed_triplet_sha256") != [hashlib.sha256(v).hexdigest() for v in displayed.lines]):
        _fail("presentation_meaning_changed")
    rd._pair(displayed)


def _coverage(parent: list[Row], selected: list[Row], policy: Policy, relaxed: bool) -> dict[str, Any]:
    identities = rd._unique(selected)
    counts = Counter(r.cell() for r in selected)
    parent_ids = {r.item.item_id for r in parent}
    future = [r for r in selected if _future(r)]
    if (set(counts) != set(policy.cells) or any(not policy.minimum <= counts[c] <= policy.maximum for c in policy.cells)
            or {r.item.item_id for r in future} != {r.item.item_id for r in parent if _future(r)}
            or len(future) != policy.prospective_count or len(selected) > 10 * policy.prospective_count):
        _fail("selected_coverage_failed")
    balances = _group_report(selected, policy)
    remaining = {g["contract_sha256"]: g["count"] for g in balances}
    retired = []
    for group in _group_report(parent, policy):
        if not group["hard_comparable_contract"] or group["count"] < policy.balance_minimum:
            continue
        count = remaining.get(group["contract_sha256"], 0)
        if 0 < count < policy.balance_minimum:
            _fail("populated_contract_tiny_evasion")
        if count == 0:
            retired.append({k: group[k] for k in ("organ", "task_type", "source_family", "primitive", "contract", "count", "label_counts")}
                           | {"reason": "Whole comparable contract retired for balanced selection/usefulness; not a finding that original gold was wrong."})
    exceptions = [g for g in balances if g["hard_comparable_contract"] and g["exceeds_80_percent"]]
    if exceptions and not relaxed:
        _fail("selected_semantic_balance_failed")
    future_groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in future:
        future_groups[row.item.organ.value][_label(row)] += 1
    return {"selected_count": len(selected), "retained_parent_count": sum(r.item.item_id in parent_ids for r in selected),
            "new_count": sum(r.item.item_id not in parent_ids for r in selected), "cell_count": len(counts),
            "prospective_count": len(future), "prospective_fraction_minimum": "1/10",
            "total_cap": 10 * policy.prospective_count, **identities,
            "cells": [{"organ": c[0], "task_type": c[1], "count": counts[c]} for c in sorted(counts)],
            "future_label_counts": dict(sorted(Counter(_label(r) for r in future).items())),
            "future_exceptions": [{"organ": o, "label_counts": dict(sorted(c.items())),
                                   "exceeds_70_percent": 10 * max(c.values()) > 7 * sum(c.values()),
                                   "reason": "All natural source-bound prospective rows retained; not balanced by organ."}
                                  for o, c in sorted(future_groups.items())],
            "semantic_balance": balances, "balance_exceptions": exceptions, "retired_contracts": retired}


@dataclass
class _Prepared:
    report: dict[str, Any]
    rows: list[Row]
    audits: list[dict[str, Any]]
    selected_candidates: list[dict[str, Any]]
    parent: Path
    pool: Path
    parent_hashes: dict[str, str]
    pool_hashes: dict[str, str]
    pool_names: dict[str, str]
    screened_parent: Path | None
    screened_parent_hashes: dict[str, str] | None
    additional_inputs: list[tuple[Path, _PoolInput]]

    def unchanged(self) -> None:
        if (rd._hashes(self.parent, PARENT_NAMES) != self.parent_hashes
                or rd._hashes(self.pool, self.pool_names) != self.pool_hashes
                or (self.screened_parent is not None and
                    rd._hashes(self.screened_parent, POOL_NAMES) != self.screened_parent_hashes)):
            _fail("input_changed")
        for path, pool in self.additional_inputs:
            if (rd._hashes(path, pool.names) != pool.hashes or
                    (pool.parent_dir is not None and rd._hashes(pool.parent_dir, POOL_NAMES) != pool.parent_hashes)):
                _fail("input_changed")


def _additional_pool_specs(value: Any, parent: Path, primary: Path) -> list[tuple[Path, Mapping[str, str]]]:
    """Exact API/CLI shape; no manifest synthesis or inferred pins."""
    if value is None:
        return []
    if type(value) is not list:
        _fail("invalid_additional_pools")
    seen = {parent, primary}
    specs = []
    for entry in value:
        if (not isinstance(entry, Mapping) or set(entry) != {"path", "hashes"}
                or not isinstance(entry["path"], (str, Path))
                or not Path(entry["path"]).is_absolute() or not isinstance(entry["hashes"], Mapping)):
            _fail("invalid_additional_pools")
        path = rd._path(entry["path"])
        if path in seen:
            _fail("duplicate_pool_path")
        seen.add(path)
        specs.append((path, entry["hashes"]))
    return sorted(specs, key=lambda spec: str(spec[0]))


def _join_pool_rows(pools: list[_PoolInput]) -> tuple[list[Row], dict[str, dict[str, Any]]]:
    """Reject cross-pool reuse on ANY identity, including identical duplicates.

    Within-pool variants retain the existing MILP uniqueness behavior. Across
    independently generated waves, reuse is an input error, never a silent skip.
    """
    seen: list[set[str]] = [set() for _ in range(5)]
    rows: list[Row] = []
    bindings: dict[str, dict[str, Any]] = {}
    for pool in pools:
        local: list[set[str]] = [set() for _ in range(5)]
        for row in pool.rows:
            values = (row.item.item_id, row.private.provenance_ref, *row.keys())
            if any(value in seen[k] for k, value in enumerate(values)):
                _fail("cross_pool_identity_collision")
            for k, value in enumerate(values):
                local[k].add(value)
            rows.append(row)
            bindings[row.item.item_id] = pool.bindings[row.item.item_id] | {
                "input_pool_manifest_sha256": pool.hashes["manifest"]}
        for k in range(5):
            seen[k].update(local[k])
    return rows, bindings


def _prepare(parent_dir: str | Path, pool_dir: str | Path, *, expected_pool_hashes: Mapping[str, str],
             expected_parent_manifest_sha256: str, seed: str, policy: Policy,
             allow_balance_exceptions: bool, pool_adapter: Any,
             test_only_allow_screened_pool: bool,
             additional_pools: list[Mapping[str, Any]] | None) -> _Prepared:
    policy.validate()
    if not isinstance(seed, str) or not seed or len(seed) > 200 or type(allow_balance_exceptions) is not bool:
        _fail("invalid_selection_argument")
    parent, pool = rd._path(parent_dir), rd._path(pool_dir)
    if parent == pool:
        _fail("input_source_conflation")
    parent_hashes, baseline = _read_parent(parent, expected_parent_manifest_sha256, policy)
    if test_only_allow_screened_pool and expected_parent_manifest_sha256 == PARENT_SHA256:
        _fail("screened_fixture_override_forbidden_for_production_parent")
    pool_input = _read_pool_input(pool, expected_pool_hashes, baseline, policy, pool_adapter,
                                  test_only_allow_screened_pool)
    additional_specs = _additional_pool_specs(additional_pools, parent, pool)
    if additional_specs and pool_input.marker != ALIGNED_POOL_MARKER:
        _fail("additional_pools_require_aligned_primary")
    additional_inputs = [(path, _read_pool_input(path, hashes, baseline, policy, None, False))
                         for path, hashes in additional_specs]
    pool_hashes = pool_input.hashes
    candidates, screens = _join_pool_rows([pool_input, *(entry for _, entry in additional_inputs)])
    additional_bindings = [{"path": str(path), "hashes": entry.hashes, "pool_marker": entry.marker,
                            "screened_parent_dir": str(entry.parent_dir),
                            "screened_parent_hashes": entry.parent_hashes, "candidate_count": len(entry.rows)}
                           for path, entry in additional_inputs]
    eligible_baseline, baseline_excluded = _presentation_eligible(baseline, "parent")
    raw_candidate_count = len(candidates)
    candidates, candidate_excluded = _presentation_eligible(candidates, "pool")
    exclusions = baseline_excluded + candidate_excluded
    eligibility = {"version": PRESENTATION_ELIGIBILITY_VERSION,
                   "input_parent_count": len(baseline), "eligible_parent_count": len(eligible_baseline),
                   "input_pool_count": raw_candidate_count, "eligible_pool_count": len(candidates),
                   "excluded_count": len(exclusions),
                   "excluded_counts_by_origin": dict(sorted(Counter(e["origin"] for e in exclusions).items())),
                   "excluded_item_ids_sha256": base._ids_digest({e["item_id"] for e in exclusions}),
                   "interpretation": "Presentation-ineligible only; source question and clinical gold are never rewritten."}
    seed_sha = hashlib.sha256(seed.encode()).hexdigest()
    selected, diagnostics = _select(baseline, candidates, policy, seed_sha)
    relaxed = False
    if selected is None and allow_balance_exceptions:
        strict_diagnostics = diagnostics
        selected, diagnostics = _select(baseline, candidates, policy, seed_sha, relax_balance=True)
        diagnostics["strict_attempt"] = strict_diagnostics
        relaxed = selected is not None
    report: dict[str, Any] = {"research_surplus_assembly_version": MARKER, "schema_version": "1.0.0",
                              "research_only": True, "release_ready": False, "release_policy": "restricted",
                              "parent_hashes": parent_hashes, "pool_hashes": pool_hashes,
                              "pool_marker": pool_input.marker,
                              "aligned_input_verified": pool_input.marker == ALIGNED_POOL_MARKER,
                              "screened_parent_hashes": pool_input.parent_hashes,
                              "additional_pools": additional_bindings,
                              "input_pool_count": 1 + len(additional_inputs),
                              "cross_pool_duplicate_policy": "Reject item/provenance/record/private-cluster/public-cluster reuse; identical rows are not silently skipped.",
                              "test_only_screened_fixture": test_only_allow_screened_pool,
                              "selection_seed_sha256": seed_sha, "policy": asdict(policy),
                              "feasible": selected is not None, "allow_balance_exceptions": allow_balance_exceptions,
                              "balance_fallback_used": relaxed,
                              "strict_policy_met": selected is not None and not relaxed,
                              "limitations": (["STRICT SEMANTIC POLICY UNMET: explicitly requested lower-usefulness fallback; residual majority violations are reported, not repaired labels."] if relaxed else []),
                              "selection_diagnostics": diagnostics,
                              "baseline_minimum_deficit": policy.baseline_cell_deficit,
                              "candidate_requests": _requests(eligible_baseline, candidates, selected, policy),
                              "presentation_eligibility": eligibility,
                              "private_presentation_exclusions": exclusions,
                              "available_semantic_balance": _group_report(eligible_baseline + candidates, policy),
                              "future_label_counts": dict(sorted(Counter(_label(r) for r in baseline if _future(r)).items())),
                              "screening_contract": ("Original passed + 无误 + excluded=false, then independent aligned/positive_direction/answer_supported all true and not quarantined; dedicated loader verifies exact original subset and receipts; probabilities never override judgments; no human G3 acceptance" if pool_input.marker == ALIGNED_POOL_MARKER else "TEST-ONLY original screened fixture; alignment NOT verified; not eligible for production assembly"),
                              "presentation": {"version": PRESENTATION_VERSION, "anonymous_ids": True,
                                               "uses_gold_offline_only": True, "frozen_identically_for_all_models": True,
                                               "nonchoice_triplet_bytes_unchanged": True,
                                               "choice_bytes_unchanged": False,
                                               "semantic_gold_unchanged": True}}
    rows, audits, selected_candidates = [], [], []
    if selected is None:
        report["reason"] = "selection_infeasible_no_hard_coverage_relaxation"
        report["baseline_semantic_balance"] = _group_report(baseline, policy)
    else:
        report["coverage"] = _coverage(baseline, selected, policy, relaxed)
        report["selected_item_ids_sha256"] = base._ids_digest({r.item.item_id for r in selected})
        selected_ids = {r.item.item_id for r in selected}
        report["removed_parent_item_ids"] = sorted(r.item.item_id for r in baseline if r.item.item_id not in selected_ids)
        report["removal_interpretation"] = "Minimum required loss under hard balance/cap/source constraints, not an assertion that original gold was incorrect."
        rows, audits, positions = balance_choice_presentation(selected, seed_sha)
        report["presentation"]["position_counts"] = positions
        report["selected_exact_rows_sha256"] = _digest([[hashlib.sha256(v).hexdigest() for v in r.lines] for r in rows])
        report["presentation_audit_sha256"] = _digest(audits)
        candidate_by_id = {r.item.item_id: r for r in candidates}
        selected_candidates = [screens[k] | {
            "organ": candidate_by_id[k].item.organ.value,
            "task_type": candidate_by_id[k].item.task_type.value,
            "primitive": candidate_by_id[k].item.primitive.value,
            "semantic_target": _target(candidate_by_id[k]),
            "observed_semantic_label": _label(candidate_by_id[k]),
            "original_triplet_sha256": [hashlib.sha256(v).hexdigest() for v in candidate_by_id[k].lines]}
            for k in sorted(selected_ids & set(screens))]
        report["selected_candidate_item_ids"] = [s["item_id"] for s in selected_candidates]
    report["plan_sha256"] = _digest(report)
    prepared = _Prepared(report, rows, audits, selected_candidates, parent, pool, parent_hashes, pool_hashes,
                         pool_input.names, pool_input.parent_dir, pool_input.parent_hashes, additional_inputs)
    prepared.unchanged()
    return prepared


def plan_research_surplus(parent_dir: str | Path, pool_dir: str | Path, *, expected_pool_hashes: Mapping[str, str],
                          expected_parent_manifest_sha256: str = PARENT_SHA256, seed: str = "research-surplus-v1",
                          allow_balance_exceptions: bool = False, policy: Policy = Policy(),
                          pool_adapter: Any = None, test_only_allow_screened_pool: bool = False,
                          additional_pools: list[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Read-only plan, including source-supported shortage requests even if infeasible.

    additional_pools is an optional list of {"path": absolute aligned-child path,
    "hashes": complete child pins}. Each is independently replay-verified along
    with its original screened parent; no combined source manifest is invented.
    All cross-pool identity reuse is rejected, including byte-identical duplicates.

    Explicit fallback is attempted only after HiGHS proves the 80% version
    infeasible. Its minimal residual majority violations are reported, never
    hidden. It NEVER relaxes cell minima, caps, future retention or uniqueness.
    """
    try:
        return _prepare(parent_dir, pool_dir, expected_pool_hashes=expected_pool_hashes,
                        expected_parent_manifest_sha256=expected_parent_manifest_sha256, seed=seed,
                        allow_balance_exceptions=allow_balance_exceptions, policy=policy, pool_adapter=pool_adapter,
                        test_only_allow_screened_pool=test_only_allow_screened_pool,
                        additional_pools=additional_pools).report
    except SurplusAssemblyFailure:
        raise
    except base.ResearchFailure as exc:
        _fail(str(exc))
    except Exception:
        _fail("invalid_or_unsafe_input")


def build_research_surplus(parent_dir: str | Path, pool_dir: str | Path, output_dir: str | Path, *,
                           expected_pool_hashes: Mapping[str, str], expected_plan_sha256: str,
                           expected_parent_manifest_sha256: str = PARENT_SHA256, seed: str = "research-surplus-v1",
                           allow_balance_exceptions: bool = False, policy: Policy = Policy(),
                           pool_adapter: Any = None, test_only_allow_screened_pool: bool = False,
                           additional_pools: list[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Create only a new owner-only staging sibling; pins come from the caller.

    Supply the same independently pinned additional_pools used to produce the
    expected plan. Every child and original screened parent is rechecked.
    """
    try:
        parent, pool, output = rd._path(parent_dir), rd._path(pool_dir), rd._path(output_dir)
        rd._pins({"plan": expected_plan_sha256}, {"plan"})
        if (output.parent != parent.parent or output.parent.name != "staging" or output == pool
                or not output.name.startswith(OUTPUT_PREFIX) or not base._NAME.fullmatch(output.name)
                or output.exists()):
            _fail("unsafe_output")
        base._directory(output.parent)
        prepared = _prepare(parent, pool, expected_pool_hashes=expected_pool_hashes,
                            expected_parent_manifest_sha256=expected_parent_manifest_sha256, seed=seed,
                            allow_balance_exceptions=allow_balance_exceptions, policy=policy, pool_adapter=pool_adapter,
                            test_only_allow_screened_pool=test_only_allow_screened_pool,
                            additional_pools=additional_pools)
        report = prepared.report
        if not report["feasible"]:
            _fail("selection_infeasible", {"candidate_requests": report["candidate_requests"],
                                          "selection_diagnostics": report["selection_diagnostics"]})
        if report["plan_sha256"] != expected_plan_sha256:
            _fail("plan_hash_mismatch")
        prepared.unchanged()
        stage = Path(tempfile.mkdtemp(prefix=".research-surplus-assembly-", dir=output.parent))
        try:
            os.chmod(stage, 0o700)
            produced = {}
            for index, (role, name) in enumerate(base._NAMES.items()):
                path = stage / name
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    with gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as archive:
                        for row in prepared.rows:
                            archive.write(row.lines[index])
                    stream.flush()
                    os.fsync(stream.fileno())
                produced[role] = {"filename": name, "sha256": base._sha(path), "count": len(prepared.rows)}
            for role, name, values in (
                    ("presentation_audit", "private_choice_presentation_audit.jsonl", prepared.audits),
                    ("selected_candidates", "private_selected_candidates.jsonl", prepared.selected_candidates),
                    ("presentation_exclusions", "private_presentation_exclusions.jsonl", report["private_presentation_exclusions"]),
                    ("candidate_requests", "additional_candidate_requests.jsonl", report["candidate_requests"])):
                base._write(stage / name, b"".join(_canonical(v) + b"\n" for v in values))
                produced[role] = {"filename": name, "sha256": base._sha(stage / name), "count": len(values)}
            base._write(stage / "coverage.json", _canonical(report) + b"\n")
            produced["coverage"] = {"filename": "coverage.json", "sha256": base._sha(stage / "coverage.json")}
            manifest = {k: report[k] for k in (
                "research_surplus_assembly_version", "schema_version", "research_only", "release_ready", "release_policy",
                "parent_hashes", "pool_hashes", "pool_marker", "aligned_input_verified", "screened_parent_hashes",
                "additional_pools", "input_pool_count", "cross_pool_duplicate_policy", "test_only_screened_fixture", "selection_seed_sha256", "policy", "plan_sha256", "presentation",
                "screening_contract", "balance_fallback_used", "strict_policy_met", "limitations", "presentation_eligibility",
                "selected_item_ids_sha256", "selected_exact_rows_sha256")}
            manifest["outputs"] = produced
            manifest["coverage"] = {k: v for k, v in report["coverage"].items() if k != "semantic_balance"}
            manifest["identity_note"] = "Stable item/provenance IDs; changed Choice bytes are explicitly version-bound selection/presentation derivatives, not original candidates."
            base._write(stage / "assembly_manifest.json", _canonical(manifest) + b"\n")
            prepared.unchanged()
            output.mkdir(mode=0o700)
            try:
                os.chmod(output, 0o700)
                for path in sorted(stage.iterdir()):
                    os.rename(path, output / path.name)
            except Exception:
                shutil.rmtree(output)
                raise
            return {"research_surplus_assembly_version": MARKER, "manifest_sha256": base._sha(output / "assembly_manifest.json"),
                    "plan_sha256": report["plan_sha256"], "selected_count": len(prepared.rows),
                    "retained_parent_count": report["coverage"]["retained_parent_count"],
                    "new_count": report["coverage"]["new_count"], "balance_fallback_used": report["balance_fallback_used"],
                    "strict_policy_met": report["strict_policy_met"], "limitations": report["limitations"]}
        finally:
            shutil.rmtree(stage)
    except SurplusAssemblyFailure:
        raise
    except base.ResearchFailure as exc:
        _fail(str(exc))
    except Exception:
        _fail("invalid_or_unsafe_input")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline pinned surplus assembly; default read-only planning")
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path,
                        help="Required research-surplus-g3-aligned-v1 child; screened-only pools are rejected")
    parser.add_argument("--pool-pins-json", required=True, type=Path,
                        help="0600 JSON pins for every aligned-child role from research_surplus_alignment.POOL_NAMES")
    parser.add_argument("--additional-pools-json", type=Path,
                        help='Optional 0600 JSON list of {"path": absolute aligned-child directory, "hashes": all role pins}')
    parser.add_argument("--seed", default="research-surplus-v1")
    parser.add_argument("--allow-balance-exceptions", action="store_true",
                        help="Only after strict infeasibility; report residual semantic skew, never lower 50/cell")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    try:
        pins = rd._json(rd._read(rd._path(args.pool_pins_json)))
        kwargs = dict(expected_pool_hashes=pins, seed=args.seed, allow_balance_exceptions=args.allow_balance_exceptions)
        if args.additional_pools_json is not None:
            kwargs["additional_pools"] = rd._json(rd._read(rd._path(args.additional_pools_json)))
        result = (plan_research_surplus(args.parent, args.pool, **kwargs) if args.output is None else
                  build_research_surplus(args.parent, args.pool, args.output,
                                         expected_plan_sha256=args.expected_plan_sha256, **kwargs))
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))
        return 0 if result.get("feasible", True) else 2
    except base.ResearchFailure as exc:
        print(json.dumps({"error": str(exc), "diagnostics": getattr(exc, "diagnostics", {})}), file=sys.stderr)
        return 2
    except Exception:
        print(json.dumps({"error": "invalid_or_unsafe_input"}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
