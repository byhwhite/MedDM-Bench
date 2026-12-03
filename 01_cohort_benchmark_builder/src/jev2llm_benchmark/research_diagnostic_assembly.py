"""Offline diagnostic assembly scaffold, isolated from formal validators.

Production ingestion replays the pinned report-attributed producer contract offline.
The injected adapter and nondefault policy are for synthetic tests only. The adapter
owns passed/report-link verification; assembly never invents clinical sufficiency
criteria. Counts are WHOLE items, never per-option Noul calls. Existing source files
are read-only; a build writes only a fresh restricted staging sibling.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import sys
from dataclasses import asdict, dataclass
import gzip
import hashlib
from itertools import zip_longest
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping

from . import composite
from . import quality_exclusions as qe
from . import research_surplus_assembly as sa
from .schemas import PrivateProvenanceRecord

base, rd = sa.base, sa.rd
MARKER = "research-diagnostic-assembly-restricted-v1"
PARENT_SHA256 = "b88dd4daddb7305b7ae5cc4198e2bf8ac193c372d0a3c7312fd367e1bfb77bf4"
PARENT_STAGE = "research-surplus-assembled-balanced-20260926"
OUTPUT_PREFIX = "research-diagnostic-assembled-"
OUTPUT_NAMES = {"items": "items.jsonl.gz", "gold": "gold.jsonl.gz", "private": "private.jsonl.gz"}
POOL_MARKER = "research-diagnostic-generation-v1"
POOL_POLICY_ID = "research.report_attributed.g3"
POOL_RULE_ID = "report_linked_diagnostic_generation"
POOL_RULE_VERSION = "1"
POOL_V2_MARKER = "research-diagnostic-generation-v2"
# Explicit version contracts, not an inferred latest-version fallback.
PRODUCER_CONTRACTS = {
    POOL_MARKER: (POOL_POLICY_ID, POOL_RULE_ID, POOL_RULE_VERSION),
    POOL_V2_MARKER: ("research.report_attributed.g3.v2", "report_linked_diagnostic_generation", "2"),
}
POOL_NAMES = {name: name + ".jsonl" for name in (
    "items", "gold", "private_provenance", "screening", "attempts", "receipts", "source_cards")}
POOL_NAMES["manifest"] = "manifest.json"
Row = rd._Row


class DiagnosticAssemblyFailure(base.ResearchFailure):
    def __init__(self, code: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}


def _fail(code: str, diagnostics: dict[str, Any] | None = None) -> None:
    raise DiagnosticAssemblyFailure(code, diagnostics)


@dataclass(frozen=True)
class Policy:
    cells: tuple[tuple[str, str], ...] = base._CELLS
    minimum: int = 50
    maximum: int = 150
    diagnostic_maximum: int = 300
    multi_minimum: int = 10
    parent_count: int = 10768
    prospective_count: int = 1174
    prospective_positive: int = 314
    total_cap: int = 11740
    preferred_diagnostic_count: int = 3600
    preferred_diagnostic_noul: int = 1440
    balance_minimum: int = 5

    def validate(self) -> None:
        integers = [v for k, v in asdict(self).items() if k != "cells"]
        if (any(type(v) is not int or v < 0 for v in integers)
                or not 1 <= self.minimum <= self.maximum <= self.diagnostic_maximum
                or not 1 <= self.multi_minimum <= self.minimum or self.balance_minimum < 5
                or not 0 <= self.prospective_positive <= self.prospective_count <= self.parent_count
                or not self.prospective_count <= self.total_cap <= 10 * self.prospective_count
                or not self.cells or len(set(self.cells)) != len(self.cells)
                or any(c not in base._CELLS for c in self.cells)
                or not any(c[1] == "diagnosis" for c in self.cells)):
            _fail("invalid_policy")


def _kind(row: Row) -> str:
    return row.gold.answer.kind


def _future(row: Row) -> bool:
    return _kind(row) == "noul" and sa._future(row)


def _diagnostic(row: Row) -> bool:
    return row.cell()[1] == "diagnosis" and row.private.rule_output.get("report_linked_diagnostic") is True


def _legacy_pair_view(row: Row) -> Row:
    """Producer keeps full proof private, while legacy gold has only the quota flag.

    A transient validation view reconciles that deliberate asymmetry for the old
    helper. Original private bytes/models are never changed or exported from it.
    Loader replay independently binds the complete proof to the producer receipt.
    """
    contract = next((c for c in PRODUCER_CONTRACTS.values() if row.private.policy_id == c[0]), None)
    if contract is None:
        return row
    if ((row.gold.policy_id, row.gold.rule_id, row.gold.rule_version) != contract
            or (row.private.policy_id, row.private.rule_id, row.private.rule_version) != contract
            or row.gold.rule_output != {"report_linked_diagnostic": row.cell()[1] == "diagnosis"}
            or row.private.rule_output.get("report_linked_diagnostic") is not (row.cell()[1] == "diagnosis")):
        _fail("triplet_mismatch")
    return Row(row.item, row.gold, row.private.model_copy(update={"rule_output": row.gold.rule_output}), row.lines)


def _pair(row: Row) -> None:
    if _kind(row) != "multiselect":
        rd._pair(_legacy_pair_view(row))
        return
    composite.validate_composite_bundle(row.item, row.gold,
        row.private if isinstance(row.private, composite.CompositePrivate) else None)
    if (row.item.item_id != row.private.item_id
            or row.item.metadata.provenance_ref != row.private.provenance_ref
            or row.item.metadata.source_family != row.private.source_family):
        _fail("triplet_mismatch")


def _rows(directory: Path, names: Mapping[str, str]) -> list[Row]:
    streams = []
    for role in ("items", "gold", "private"):
        name = names["private_provenance"] if role == "private" and "private_provenance" in names else names[role]
        raw = rd._read(directory / name)
        streams.append((gzip.decompress(raw) if name.endswith(".gz") else raw).splitlines(keepends=True))
    rows, ids, refs = [], set(), set()
    for lines in zip_longest(*streams):
        if any(not line or not line.strip() or not line.endswith(b"\n") for line in lines):
            _fail("triplet_mismatch")
        private = rd._json(lines[2])
        cls = (composite.CompositePrivate if private.get("schema_version") == composite.COMPOSITE_VERSION
               else PrivateProvenanceRecord)
        row = Row(composite.parse_research_item(rd._json(lines[0])),
                  composite.parse_research_gold(rd._json(lines[1])), cls.model_validate(private), tuple(lines))
        _pair(row)
        if row.item.item_id in ids or row.private.provenance_ref in refs:
            _fail("duplicate_item_or_provenance")
        if hashlib.sha256(row.item.item_id.encode()).hexdigest() == base._OLD_PENDING_ITEM_SHA256:
            _fail("previously_quarantined_item")
        ids.add(row.item.item_id)
        refs.add(row.private.provenance_ref)
        rows.append(row)
    return rows


def _names(names: Mapping[str, str]) -> dict[str, str]:
    if (not isinstance(names, Mapping) or not {"manifest", "items", "gold"} <= set(names)
            or len({"private", "private_provenance"} & set(names)) != 1
            or any(not isinstance(n, str) or Path(n).name != n or n in ("", ".", "..") for n in names.values())
            or len(set(names.values())) != len(names)):
        _fail("invalid_input_files")
    return dict(names)


def _parent(path: Path, pin: str, policy: Policy) -> tuple[list[Row], dict[str, str], dict[str, str]]:
    rd._pins({"manifest": pin}, {"manifest"})
    raw = rd._read(path / "assembly_manifest.json")
    if hashlib.sha256(raw).hexdigest() != pin:
        _fail("parent_manifest_mismatch")
    manifest = rd._json(raw)
    if (manifest.get("research_only") is not True or manifest.get("release_ready") is not False
            or manifest.get("release_policy") != "restricted"
            or not isinstance(manifest.get("research_surplus_assembly_version"), str)
            or not manifest["research_surplus_assembly_version"].startswith("research-surplus-assembly-restricted-v")):
        _fail("parent_manifest_mismatch")
    names = _names({"manifest": "assembly_manifest.json", **{
        k: v["filename"] for k, v in manifest["outputs"].items()}})
    if any(names.get(k) != v for k, v in base._NAMES.items()):
        _fail("parent_files_mismatch")
    hashes = rd._hashes(path, names)
    if hashes["manifest"] != pin:
        _fail("input_changed")
    rd._outputs(manifest, names, hashes)
    rows = _rows(path, names)
    rd._unique(rows)
    future = [r for r in rows if _future(r)]
    if (len(rows) != policy.parent_count or len(future) != policy.prospective_count
            or any(type(r.gold.answer.label) is not bool for r in future)
            or sum(r.gold.answer.label is True for r in future) != policy.prospective_positive
            or set(r.cell() for r in rows) != set(policy.cells)
            or manifest.get("selected_item_ids_sha256") != base._ids_digest({r.item.item_id for r in rows})):
        _fail("parent_population_mismatch")
    return rows, names, hashes


def _producer(marker: str = POOL_MARKER) -> Any:
    if marker == POOL_MARKER:
        from . import research_diagnostic_generation as producer
    elif marker == POOL_V2_MARKER:
        from . import research_diagnostic_generation_v2 as producer
    else:
        _fail("unsupported_producer_marker")
    if (producer.MARKER != marker
            or (producer.POLICY_ID, producer.RULE_ID, producer.RULE_VERSION) != PRODUCER_CONTRACTS[marker]
            or dict(producer.POOL_NAMES) != POOL_NAMES):
        _fail("producer_contract_mismatch")
    return producer


def _pinned_producer(path: Path, pins: Mapping[str, str]) -> Any:
    # A marker cannot select executable replay logic before its manifest is pinned.
    rd._pins(pins, set(POOL_NAMES))
    raw = rd._read(path / POOL_NAMES["manifest"])
    if hashlib.sha256(raw).hexdigest() != pins["manifest"]:
        _fail("pool_hash_mismatch")
    manifest = rd._json(raw)
    marker = manifest.get("marker") if isinstance(manifest, dict) else None
    if not isinstance(marker, str) or marker not in PRODUCER_CONTRACTS:
        _fail("unsupported_producer_marker")
    return _producer(marker)


def _pool(path: Path, pins: Mapping[str, str], parent: list[Row], policy: Policy,
          adapter: Any) -> tuple[list[Row], dict[str, str], dict[str, str]]:
    names = _names(adapter.POOL_NAMES)
    rd._pins(pins, set(names))
    hashes = rd._hashes(path, names)
    if hashes != dict(pins):
        _fail("pool_hash_mismatch")
    manifest = rd._json(rd._read(path / names["manifest"]))
    native = adapter.MARKER in PRODUCER_CONTRACTS
    if native:
        if adapter is not _pinned_producer(path, pins) or names != POOL_NAMES:
            _fail("producer_contract_mismatch")
        if (manifest.get("marker") != adapter.MARKER or manifest.get("schema_version") != "1.0.0"
                or manifest.get("clinical_review") is not False or manifest.get("model_assisted_screen_only") is not True
                or manifest.get("files") != {name: hashes[role] for role, name in names.items() if role != "manifest"}):
            _fail("pool_manifest_mismatch")
        try:
            loaded = adapter.load_screened_pool(path, expected_manifest_sha256=pins["manifest"])
        except adapter.DiagnosticFailure as exc:
            _fail(str(exc))
    else:
        if (manifest.get("pool_marker") != adapter.MARKER or manifest.get("research_only") is not True
                or manifest.get("release_ready") is not False or manifest.get("release_policy") != "restricted"):
            _fail("pool_manifest_mismatch")
        rd._outputs(manifest, names, hashes)
        loaded = adapter.load_pool(path, expected_manifest_sha256=pins["manifest"])
    rows = _rows(path, names)
    if not isinstance(loaded, list) or len(loaded) != len(rows):
        _fail("pool_loader_contract_mismatch")
    blocked = [set(r.keys()[k] for r in parent) for k in range(3)]
    ids = {r.item.item_id for r in parent}
    refs = {r.private.provenance_ref for r in parent}
    if native:
        rd._pins({k: manifest.get(k) for k in ("source_manifest_sha256", "source_snapshot_sha256")},
                 {"source_manifest_sha256", "source_snapshot_sha256"})
        # The new raw-source reservoir must exclude the WHOLE old baseline, not
        # only its selected rows or the producer's currently passed candidates.
        for line in rd._read(path / names["source_cards"]).splitlines():
            card = rd._json(line)
            if any(card[field] in blocked[k] for k, field in enumerate(
                    ("source_key", "source_cluster_id", "public_cluster_id"))):
                _fail("pool_baseline_identity_collision")
    for row, triple in zip(rows, loaded):
        if (not isinstance(triple, tuple) or len(triple) != 3 or any(
                type(a) is not type(b) or a.model_dump(mode="json") != b.model_dump(mode="json")
                for a, b in zip(row.triple(), triple))):
            _fail("pool_loader_contract_mismatch")
        if (row.cell() not in policy.cells or _future(row) or row.item.metadata.reviewed is not False
                or str(getattr(row.gold.grade, "value", row.gold.grade)) != "G3"
                or _kind(row) not in ("choice", "noul", "multiselect")):
            _fail("pool_model_contract_mismatch")
        if (row.item.item_id in ids or row.private.provenance_ref in refs
                or any(key in blocked[k] for k, key in enumerate(row.keys()))):
            _fail("pool_baseline_identity_collision")
        if _kind(row) == "noul" and type(row.gold.answer.label) is not bool:
            _fail("observed_noul_label_required")
        if native:
            if ((row.private.policy_id, row.private.rule_id, row.private.rule_version) !=
                    PRODUCER_CONTRACTS[adapter.MARKER]
                    or row.private.locator.get("status") != "passed"
                    or row.private.rule_output.get("report_linked_diagnostic") is not (row.cell()[1] == "diagnosis")
                    or row.item.metadata.source_family.value != "pmc_patients"):
                _fail("pool_model_contract_mismatch")
    if rd._hashes(path, names) != hashes:
        _fail("input_changed")
    return rows, names, hashes


QUARANTINE_SCHEMA = "research-diagnostic-v2-pilot-quarantine-v1"
QUARANTINE_CONFIGURATION_KEYS = {
    "marker", "model", "prior_attempt_count", "prior_exclusions", "prior_ledger_sha256",
    "prior_source_count", "prompt_sha256", "prompt_version", "source_manifest_sha256",
    "source_snapshot_sha256", "source_version",
}


def _quarantine(path: Path, parent: list[Row], pool: list[Row], adapter: Any,
                quarantine_json: str | Path | None, quarantine_sha256: str | None
                ) -> tuple[list[Row], dict[str, Any] | None, list[dict[str, Any]], list[Any]]:
    """Replay immutable artifact bindings; exclusion only, never clinical adjudication.

    Ordinals are consistency checks, not identity selectors. Read exported source,
    attempt and receipt tables only; the recorded database path is never opened.
    """
    if quarantine_json is None and quarantine_sha256 is None:
        return pool, None, [], []
    if quarantine_json is None or quarantine_sha256 is None:
        _fail("quarantine_path_and_pin_required")
    if adapter is not _producer(POOL_V2_MARKER):
        _fail("quarantine_requires_v2_pool")
    rd._pins({"quarantine": quarantine_sha256}, {"quarantine"})
    qpath = rd._path(quarantine_json)
    raw = rd._read(qpath)
    if hashlib.sha256(raw).hexdigest() != quarantine_sha256:
        _fail("quarantine_hash_mismatch")
    doc = rd._json(raw)
    manifest = rd._json(rd._read(path / POOL_NAMES["manifest"]))
    if (not isinstance(doc, dict) or doc.get("schema_version") != QUARANTINE_SCHEMA
            or doc.get("private") is not True or not isinstance(doc.get("entries"), list)
            or type(doc.get("record_count")) is not int or doc["record_count"] != len(doc["entries"])
            or not doc["entries"]):
        _fail("quarantine_schema_mismatch")
    config = doc.get("configuration_pin")
    if (not isinstance(config, dict) or set(config) != QUARANTINE_CONFIGURATION_KEYS
            or any(manifest.get(k) != v for k, v in config.items())
            or doc.get("source_manifest_pin") != {
                "sha256": manifest.get("source_manifest_sha256"),
                "source_snapshot_sha256": manifest.get("source_snapshot_sha256"),
                "source_version": manifest.get("source_version")}):
        _fail("quarantine_configuration_mismatch")
    tables = {}
    for role in ("source_cards", "attempts", "receipts", "screening"):
        values = [rd._json(line) for line in rd._read(path / POOL_NAMES[role]).splitlines() if line.strip()]
        key = (lambda r: (r["card_id"], r["stage"])) if role in ("attempts", "receipts") else (lambda r: r["card_id"])
        indexed = {key(v): v for v in values}
        if len(indexed) != len(values):
            _fail("quarantine_duplicate_pool_binding")
        tables[role] = indexed
    cards = tables["source_cards"]
    ordinals = {cid: j for j, cid in enumerate(cards)}
    blocked = [set(r.keys()[j] for r in parent) for j in range(3)]
    held = [set(), set(), set()]
    seen = set()
    audit = []
    source_fields = ("source_key", "source_cluster_id", "public_cluster_id")
    for entry in doc["entries"]:
        if not isinstance(entry, dict):
            _fail("quarantine_schema_mismatch")
        cid = entry.get("card_id")
        if not isinstance(cid, str) or cid not in cards:
            _fail("quarantine_unknown_source")
        card = cards[cid]
        if cid in seen or any(card[field] in held[j] for j, field in enumerate(source_fields)):
            _fail("quarantine_duplicate_source")
        seen.add(cid)
        if any(card[field] in blocked[j] for j, field in enumerate(source_fields)):
            _fail("quarantine_baseline_identity_collision")
        expected_source = {field: card[field] for field in source_fields}
        expected_source.update(source_content_sha256=card["content_sha256"], source_index=card["source_index"],
            source_ordinal=ordinals[cid], source_ordinal_basis="zero_based_SQL_sources.ordinal",
            source_card_canonical_sha256=rd._digest(card), source_card_json_utf8_sha256=rd._digest(card),
            source_manifest_sha256=manifest["source_manifest_sha256"],
            source_snapshot_sha256=manifest["source_snapshot_sha256"], source_version=manifest["source_version"],
            assignment={k: card[k] for k in ("organ", "task_type", "primitive")})
        if (any(entry.get(k) != v for k, v in expected_source.items())
                or type(entry.get("source_ordinal")) is not int
                or entry.get("decision") != "quarantine" or entry.get("acceptance_allowed") is not False
                or entry.get("assembler_check_result") != "failed"):
            _fail("quarantine_source_binding_mismatch")
        stage_pins = entry.get("immutable_stage_pins")
        if not isinstance(stage_pins, dict) or set(stage_pins) != {"generate", "screen"}:
            _fail("quarantine_stage_binding_mismatch")
        proposal = None
        screen = None
        parent_receipt = None
        generated_digest = None
        for stage in ("generate", "screen"):
            attempt = tables["attempts"].get((cid, stage))
            receipt_row = tables["receipts"].get((cid, stage))
            if attempt is None or receipt_row is None:
                _fail("quarantine_missing_stage")
            receipt = rd._json(receipt_row["receipt_json"])
            binding = rd._json(attempt["binding_json"])
            try:
                payload = adapter.generation_payload(card) if stage == "generate" else adapter.screening_payload(card, proposal)
                expected_binding = adapter._binding(card, manifest, stage, payload, parent_receipt,
                                                     proposal if stage == "screen" else None)
            except (ValueError, adapter.DiagnosticFailure):
                _fail("quarantine_stage_binding_mismatch")
            if (binding != expected_binding or attempt["request_digest"] != rd._digest(binding)
                    or receipt_row["receipt_sha256"] != rd._digest(receipt)
                    or receipt.get("error") is not None or not isinstance(receipt.get("content"), str)
                    or receipt.get("content_sha256") != hashlib.sha256(receipt["content"].encode()).hexdigest()):
                _fail("quarantine_stage_binding_mismatch")
            expected_pins = {
                "bound_proposal_sha256": binding["proposal_sha256"],
                "receipt_canonical_sha256": rd._digest(receipt),
                "receipt_content_sha256": receipt["content_sha256"],
                "receipt_created_at": receipt_row["created_at"],
                "receipt_json_utf8_sha256": hashlib.sha256(receipt_row["receipt_json"].encode()).hexdigest(),
                "receipt_sha256": receipt_row["receipt_sha256"], "request_binding": binding,
                "request_binding_canonical_sha256": rd._digest(binding),
                "request_created_at": attempt["created_at"], "request_digest": attempt["request_digest"],
                "request_payload_sha256": binding["payload_sha256"],
            }
            if stage_pins[stage] != expected_pins:
                _fail("quarantine_stage_pin_mismatch")
            try:
                if stage == "generate":
                    generated_digest = rd._digest(rd._json(receipt["content"]))
                    proposal = adapter.validate_proposal(receipt["content"], card)
                    if proposal is None:
                        _fail("quarantine_proposal_mismatch")
                    parent_receipt = receipt_row["receipt_sha256"]
                else:
                    screen = adapter.validate_screen(receipt["content"])
            except adapter.DiagnosticFailure:
                _fail("quarantine_proposal_mismatch")
        status = "passed" if screen["verdict"] == "无误" else "excluded"
        state = {"status": status, "reason": None, "proposal": proposal, "screen": screen,
                 "parser_version": adapter.PARSER_VERSION, "inability_reason": None}
        actual_screening = tables["screening"].get(cid)
        expected_screening = {
            "item_id": "diagnostic-" + rd._digest([adapter.MARKER, manifest["source_snapshot_sha256"], cid]),
            "card_id": cid, "status": status, "reason": None, "inability_reason": None, "screen": screen,
            "source_manifest_sha256": manifest["source_manifest_sha256"],
            "source_snapshot_sha256": manifest["source_snapshot_sha256"], "source_content_sha256": card["content_sha256"],
            "generation_request_digest": tables["attempts"][cid, "generate"]["request_digest"],
            "screen_request_digest": tables["attempts"][cid, "screen"]["request_digest"],
            "generation_receipt_sha256": tables["receipts"][cid, "generate"]["receipt_sha256"],
            "screen_receipt_sha256": tables["receipts"][cid, "screen"]["receipt_sha256"],
            "proposal_sha256": rd._digest(proposal),
        }
        if (entry.get("generated_proposal_canonical_sha256") != generated_digest
                or entry.get("normalized_proposal_canonical_sha256") != rd._digest(proposal)
                or entry.get("state_canonical_sha256") != rd._digest(state)
                or entry.get("observed_state_status") != status
                or actual_screening != expected_screening):
            _fail("quarantine_proposal_mismatch")
        for j, field in enumerate(source_fields):
            held[j].add(card[field])
        audit.append({"card_id": cid, **expected_source, "observed_status": status,
                      "reason_code": entry.get("reason_code"), "hold_scope": entry.get("hold_scope"),
                      "quarantine_sha256": quarantine_sha256})
    removed = [r for r in pool if any(key in held[j] for j, key in enumerate(r.keys()))]
    kept = [r for r in pool if not any(key in held[j] for j, key in enumerate(r.keys()))]
    summary = {"sha256": quarantine_sha256, "schema_version": QUARANTINE_SCHEMA,
               "record_count": len(audit), "removed_candidate_count": len(removed),
               "noncandidate_record_count": len(audit) - len(removed),
               "source_identity_dimensions": 3, "restored_count": 0,
               "interpretation": "Pinned local artifact exclusions only; no clinical sufficiency gate or gold relabeling."}
    return kept, summary, audit, [(qpath.parent, {"quarantine": qpath.name}, {"quarantine": quarantine_sha256})]


def _presentation_safe(row: Row) -> None:
    if _kind(row) == "choice":
        sa._choice_safe(row)
    elif _kind(row) == "multiselect":
        texts = [row.item.question, row.item.criteria.instructions, *(o.label for o in row.item.criteria.options)]
        for text in texts:
            if sa.ORDER_REFERENCE.search(text):
                _fail("choice_order_reference")
            if any(not sa.TAXON_PREFIX.match(text[m.start():].lstrip()) for m in sa.OPTION_PREFIX.finditer(text)):
                _fail("choice_order_reference")
            for o in row.item.criteria.options:
                if re.search(r"\b(?:option|choice|answer)(?:\s+id)?\s+[\"'`]?" + re.escape(o.id) + r"\b", text, re.I):
                    _fail("choice_order_reference")


def _eligible(parent: list[Row], pool: list[Row]) -> tuple[list[Row], list[Row], list[dict[str, str]]]:
    selected = [[], []]
    exclusions = []
    for origin, rows in enumerate((parent, pool)):
        for row in rows:
            reason = None
            if row.cell()[1] == "diagnosis" and (origin == 0 or not _diagnostic(row)):
                reason = "old_diagnosis_replaced" if origin == 0 else "not_report_linked_diagnostic"
            elif _kind(row) == "multiselect" and (not 4 <= len(row.item.criteria.options) <= 6
                    or len(row.gold.answer.correct_option_ids) not in (2, 3)):
                reason = "multi_selection_cardinality"
            else:
                try:
                    _presentation_safe(row)
                except (DiagnosticAssemblyFailure, sa.SurplusAssemblyFailure) as exc:
                    if str(exc) != "choice_order_reference":
                        raise
                    reason = "presentation_ineligible"
            if reason:
                exclusions.append({"item_id": row.item.item_id, "origin": "parent" if origin == 0 else "pool", "reason": reason})
            else:
                selected[origin].append(row)
    return selected[0], selected[1], sorted(exclusions, key=lambda x: x["item_id"])


def _noul_groups(rows: list[Row]) -> dict[tuple[str, ...], dict[int, bool]]:
    groups: dict[tuple[str, ...], dict[int, bool]] = defaultdict(dict)
    for j, row in enumerate(rows):
        if _kind(row) != "noul" or _future(row):
            continue
        label = row.gold.answer.label
        if type(label) is not bool:
            _fail("observed_noul_label_required")
        key = (*row.cell(), "noul")
        groups[key][j] = label
        target = sa._target(row)
        if target:
            groups[(*key, target)][j] = label
    return groups


def _source_upper(rows: list[Row]) -> int:
    # Necessary upper bound, not a claim that all three matchings coexist.
    return min((len({r.keys()[k] for r in rows}) for k in range(3)), default=0)


def _availability(parent: list[Row], pool: list[Row], policy: Policy) -> dict[str, Any]:
    cells = []
    for cell in sorted(policy.cells):
        members = [r for r in parent + pool if r.cell() == cell]
        multi = [r for r in pool if r.cell() == cell and _kind(r) == "multiselect"]
        cells.append({"organ": cell[0], "task_type": cell[1], "source_upper_bound": _source_upper(members),
                      "multi_source_upper_bound": _source_upper(multi),
                      "additional_multi_lower_bound": max(0, policy.multi_minimum - _source_upper(multi)),
                      "additional_cell_lower_bound": max(0, policy.minimum - _source_upper(members)),
                      "multi_cardinality_available": dict(sorted(Counter(len(r.gold.answer.correct_option_ids) for r in multi).items()))})
    future = Counter(r.cell() for r in parent if _future(r))
    population_lower_bound = sum(max(policy.minimum, future[c] + policy.multi_minimum) for c in policy.cells)
    diagnostic_lower_bound = max(
        sum(policy.minimum for c in policy.cells if c[1] == "diagnosis"), 3 * population_lower_bound // 10 + 1)
    diagnostic_upper = _source_upper([r for r in pool if _diagnostic(r)])
    return {"cells": cells, "diagnostic_source_upper_bound": diagnostic_upper,
            "population_lower_bound": population_lower_bound,
            "diagnostic_necessary_lower_bound": diagnostic_lower_bound,
            "additional_diagnostic_lower_bound": max(0, diagnostic_lower_bound - diagnostic_upper),
            "preferred_diagnostic_shortfall_not_hard_gate": max(0, policy.preferred_diagnostic_count - diagnostic_upper),
            "required_multi_whole_items": len(policy.cells) * policy.multi_minimum,
            "note": "Source counts are upper bounds; shared keys across cells can further reduce feasibility. No component inflation."}


def _select(parent: list[Row], pool: list[Row], policy: Policy, seed: str) -> tuple[list[Row] | None, dict[str, Any]]:
    """Same sparse integer/lexicographic HiGHS pattern as surplus assembly."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
    except ImportError:
        _fail("integer_solver_unavailable")
    rows = sorted(parent + pool, key=lambda r: (sa._rank(seed, r.item.item_id), r.item.item_id))
    old_ids = {r.item.item_id for r in parent}
    n = len(rows)
    lb, ub = [int(_future(r)) for r in rows], [1] * n
    rr, cc, vv, lower, upper = [], [], [], [], []

    def variable(cap: int) -> int:
        j = len(ub)
        lb.append(0)
        ub.append(cap)
        return j

    def constraint(terms: Mapping[int, int], lo: float = -math.inf, hi: float = math.inf) -> None:
        for j, value in terms.items():
            if value:
                rr.append(len(lower)); cc.append(j); vv.append(value)
        lower.append(lo); upper.append(hi)

    def deviation(terms: Mapping[int, int], target: int, cap: int) -> int:
        slack = variable(cap)
        constraint({**terms, slack: -1}, hi=target)
        constraint({**terms, slack: 1}, lo=target)
        return slack

    cells, identities = defaultdict(list), defaultdict(list)
    for j, row in enumerate(rows):
        cells[row.cell()].append(j)
        for k, value in enumerate(row.keys()):
            identities[k, value].append(j)
    diag = {j: 1 for j, r in enumerate(rows) if r.item.item_id not in old_ids and _diagnostic(r)}
    multis = {j: 1 for j, r in enumerate(rows) if _kind(r) == "multiselect" and r.item.item_id not in old_ids}
    cell_balance, cardinality_balance = {}, {}
    diag_cells = sum(c[1] == "diagnosis" for c in policy.cells)
    for cell in policy.cells:
        js = cells[cell]
        cap = policy.diagnostic_maximum if cell[1] == "diagnosis" else policy.maximum
        constraint({j: 1 for j in js}, policy.minimum, cap)
        mj = [j for j in js if j in multis]
        constraint({j: 1 for j in mj}, lo=policy.multi_minimum)
        terms = {j: (1 if len(rows[j].gold.answer.correct_option_ids) == 2 else -1) for j in mj}
        cardinality_balance[deviation(terms, 0, cap)] = -1
        if cell[1] == "diagnosis":
            cell_balance[deviation({j: 1 for j in js if j in diag},
                policy.preferred_diagnostic_count // diag_cells, cap + policy.preferred_diagnostic_count)] = -1
    constraint({j: 1 for j in range(n)}, hi=policy.total_cap)
    constraint({j: (7 if j in diag else -3) for j in range(n)}, lo=1)
    for js in {tuple(js) for js in identities.values() if len(js) > 1}:
        constraint({j: 1 for j in js}, hi=1)
    for labels in _noul_groups(rows).values():
        js = list(labels)
        if len(js) < policy.balance_minimum:
            continue
        cap = len(js)
        active = variable(1)
        constraint({**{j: 1 for j in js}, active: -cap}, hi=policy.balance_minimum - 1)
        constraint({**{j: 1 for j in js}, active: -policy.balance_minimum}, lo=0)
        # A formerly meaningful old contract may retire, not shrink below n=5.
        if sum(rows[j].item.item_id in old_ids for j in js) >= policy.balance_minimum:
            constraint({**{j: 1 for j in js}, active: -cap}, hi=0)
        for label in set(labels.values()):
            constraint({**{j: 1 if labels[j] == label else -4 for j in js}, active: cap}, hi=cap)
    diag_slack = deviation(diag, policy.preferred_diagnostic_count, n + policy.preferred_diagnostic_count)
    noul = {j: 1 for j in diag if _kind(rows[j]) == "noul"}
    noul_slack = deviation(noul, policy.preferred_diagnostic_noul, n + policy.preferred_diagnostic_noul)
    objectives = [
        ("preferred_diagnostic_count_distance", {diag_slack: -1}),
        ("minimum_multi_whole_items", {j: -1 for j in multis}),
        ("diagnostic_cell_balance", cell_balance),
        ("maximum_retained_old_nondiagnostic", {j: 1 for j, r in enumerate(rows) if r.item.item_id in old_ids}),
        ("multi_cardinality_balance", cardinality_balance),
        ("preferred_diagnostic_noul_distance", {noul_slack: -1}),
        ("minimum_new_records", {j: -1 for j, r in enumerate(rows) if r.item.item_id not in old_ids}),
        ("seeded_tie_break", {j: -(j + 1) for j in range(n)}),
    ]
    optimum, solution = {}, None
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
            return None, {"solver": "scipy-highs-milp", "proven_infeasible": True}
        if result.status != 0 or result.x is None or result.mip_gap is None or result.mip_gap > 1e-9:
            _fail("integer_solver_unconfirmed")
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
    return sorted((rows[j] for j in range(n) if solution[j]), key=lambda r: r.item.item_id), {
        "solver": "scipy-highs-milp", "lexicographic_objectives": optimum, "proven_infeasible": False}


def _presentation(rows: list[Row], seed: str) -> tuple[list[Row], list[dict[str, Any]], list[dict[str, Any]]]:
    # Reuse the proven single-Choice per-cell/options-count balancing and inverse.
    originals = {r.item.item_id: r for r in rows}
    legacy, audits, reports = sa.balance_choice_presentation(
        [_legacy_pair_view(r) for r in rows if _kind(r) != "multiselect"], seed)
    legacy = [Row(r.item, r.gold, originals[r.item.item_id].private, r.lines) for r in legacy]
    for r in legacy:
        _pair(r)
    for audit in audits:
        audit["display_letter_to_semantic_id"] = {v: k for k, v in audit["semantic_id_to_display_letter"].items()}
    result = {r.item.item_id: r for r in legacy}
    groups: dict[tuple[str, str, int, int], list[Row]] = defaultdict(list)
    for row in rows:
        if _kind(row) == "multiselect":
            _presentation_safe(row)
            groups[(*row.cell(), len(row.item.criteria.options), len(row.gold.answer.correct_option_ids))].append(row)
    for (organ, task, count, correct_count), members in sorted(groups.items()):
        appearances = [0] * count
        for row in sorted(members, key=lambda r: (sa._rank(seed, r.item.item_id), r.item.item_id)):
            positions = sorted(range(count), key=lambda p: (appearances[p], sa._rank(seed, row.item.item_id, str(p)), p))[:correct_count]
            good = sorted(row.gold.answer.correct_option_ids, key=lambda s: (sa._rank(seed, row.item.item_id, s), s))
            bad = sorted((o.id for o in row.item.criteria.options if o.id not in good),
                         key=lambda s: (sa._rank(seed, row.item.item_id, s), s))
            a, b = iter(good), iter(bad)
            order = [next(a) if p in positions else next(b) for p in range(count)]
            mapping = {old: sa.LETTERS[p] for p, old in enumerate(order)}
            public, gold = [rd._json(v) for v in row.lines[:2]]
            options = {o["id"]: o for o in public["criteria"]["options"]}
            public["criteria"]["options"] = [{**options[old], "id": mapping[old]} for old in order]
            gold["answer"]["correct_option_ids"] = sorted(mapping[old] for old in good)
            private, private_line = row.private, row.lines[2]
            if isinstance(private, composite.CompositePrivate):
                value = rd._json(private_line)
                value["option_support"] = {mapping[old]: value["option_support"][old] for old in order}
                private = composite.CompositePrivate.model_validate(value)
                private_line = rd._canonical(value) + b"\n"
            shown = Row(composite.parse_research_item(public), composite.parse_research_gold(gold), private,
                        (rd._canonical(public) + b"\n", rd._canonical(gold) + b"\n", private_line))
            _pair(shown)
            audit = {"item_id": row.item.item_id, "presentation_version": MARKER,
                     "semantic_id_to_display_letter": mapping,
                     "display_letter_to_semantic_id": {v: k for k, v in mapping.items()},
                     "original_options": list(options.values()), "original_answer": rd._json(row.lines[1])["answer"],
                     "original_triplet_sha256": [hashlib.sha256(v).hexdigest() for v in row.lines],
                     "displayed_triplet_sha256": [hashlib.sha256(v).hexdigest() for v in shown.lines]}
            _validate_multi_presentation(row, shown, audit)
            audits.append(audit)
            result[row.item.item_id] = shown
            for p in positions:
                appearances[p] += 1
        reports.append({"organ": organ, "task_type": task, "number_choices": count,
                        "private_correct_cardinality": correct_count, "position_counts": dict(zip(sa.LETTERS, appearances)),
                        "spread": max(appearances) - min(appearances), "primitive": "multiselect"})
    return [result[r.item.item_id] for r in rows], sorted(audits, key=lambda a: a["item_id"]), reports


def _validate_multi_presentation(original: Row, shown: Row, audit: Mapping[str, Any]) -> None:
    before_i, before_g, before_p = [rd._json(v) for v in original.lines]
    after_i, after_g, after_p = [rd._json(v) for v in shown.lines]
    mapping = audit["semantic_id_to_display_letter"]
    inverse = {v: k for k, v in mapping.items()}
    options = before_i["criteria"]["options"]
    if (set(mapping) != {o["id"] for o in options} or set(inverse) != set(sa.LETTERS[:len(options)])
            or len(inverse) != len(options) or audit["display_letter_to_semantic_id"] != inverse
            or audit["original_options"] != options or audit["original_answer"] != before_g["answer"]):
        _fail("presentation_mapping_mismatch")
    expected_options = sorted(({**o, "id": mapping[o["id"]]} for o in options), key=lambda o: o["id"])
    expected_i = {**before_i, "criteria": {**before_i["criteria"], "options": expected_options}}
    expected_g = {**before_g, "answer": {**before_g["answer"], "correct_option_ids": sorted(
        mapping[k] for k in before_g["answer"]["correct_option_ids"])}}
    if isinstance(original.private, composite.CompositePrivate):
        before_p["option_support"] = {mapping[k]: v for k, v in before_p["option_support"].items()}
    if (after_i != expected_i or after_g != expected_g or after_p != before_p
            or audit["original_triplet_sha256"] != [hashlib.sha256(v).hexdigest() for v in original.lines]
            or audit["displayed_triplet_sha256"] != [hashlib.sha256(v).hexdigest() for v in shown.lines]):
        _fail("presentation_meaning_changed")


def _coverage(parent: list[Row], pool: list[Row], selected: list[Row], policy: Policy) -> dict[str, Any]:
    identity = rd._unique(selected)
    old_ids = {r.item.item_id for r in parent}
    pool_ids = {r.item.item_id for r in pool}
    counts = Counter(r.cell() for r in selected)
    multis = Counter(r.cell() for r in selected if _kind(r) == "multiselect" and r.item.item_id in pool_ids)
    d = sum(r.item.item_id in pool_ids and _diagnostic(r) for r in selected)
    future = {r.item.item_id: r.lines for r in selected if _future(r)}
    expected = {r.item.item_id: r.lines for r in parent if _future(r)}
    if (set(counts) != set(policy.cells) or future != expected or len(future) != policy.prospective_count
            or len(selected) > policy.total_cap or 10 * len(future) < len(selected) or 10 * d <= 3 * len(selected)
            or any(not policy.minimum <= counts[c] <= (policy.diagnostic_maximum if c[1] == "diagnosis" else policy.maximum)
                   or multis[c] < policy.multi_minimum for c in policy.cells)
            or any(r.cell()[1] == "diagnosis" and (r.item.item_id in old_ids or not _diagnostic(r)) for r in selected)):
        _fail("selected_coverage_failed")
    balances = []
    for key, labels in sorted(_noul_groups(selected).items()):
        c = Counter(labels.values())
        majority = max(c.values())
        if len(labels) >= policy.balance_minimum and 5 * majority > 4 * len(labels):
            _fail("selected_semantic_balance_failed")
        balances.append({"contract": list(key), "count": len(labels), "true": c[True], "false": c[False]})
    cardinalities: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    for r in selected:
        if _kind(r) == "multiselect":
            cardinalities[r.cell()][len(r.gold.answer.correct_option_ids)] += 1
    return {"selected_count": len(selected), "report_linked_diagnostic_count": d,
            "diagnostic_required_minimum": 3 * len(selected) // 10 + 1,
            "strict_diagnostic_margin": 10 * d - 3 * len(selected),
            "retained_old_nondiagnostic_count": sum(r.item.item_id in old_ids for r in selected),
            "new_count": sum(r.item.item_id in pool_ids for r in selected), "prospective_count": len(future),
            "future_label_counts": dict(sorted(Counter(sa._label(r) for r in selected if _future(r)).items())),
            "future_balance_exception": "Natural source-bound prospective rows are unchanged, including organ-level label skew.",
            "multi_whole_items": sum(multis.values()), "semantic_balance": balances, **identity,
            "cells": [{"organ": c[0], "task_type": c[1], "count": counts[c], "multi_count": multis[c],
                       "multi_correct_cardinalities": dict(sorted(cardinalities[c].items()))} for c in sorted(policy.cells)]}


@dataclass
class _Prepared:
    report: dict[str, Any]
    rows: list[Row]
    audits: list[dict[str, Any]]
    inputs: list[tuple[Path, dict[str, str], dict[str, str]]]

    def unchanged(self) -> None:
        if any(rd._hashes(path, names) != pins for path, names, pins in self.inputs):
            _fail("input_changed")


def _join_pools(pools: list[list[Row]]) -> list[Row]:
    """Reject cross-pool reuse before filtering, including identical records."""
    seen = [set() for _ in range(5)]
    result = []
    for rows in pools:
        local = [set() for _ in range(5)]
        for row in rows:
            values = (row.item.item_id, row.private.provenance_ref, *row.keys())
            if any(value in seen[j] for j, value in enumerate(values)):
                _fail("cross_pool_identity_collision")
            for j, value in enumerate(values):
                local[j].add(value)
            result.append(row)
        for j in range(5):
            seen[j].update(local[j])
    return result


def _prepare(parent_dir: str | Path, pool_dir: str | Path, *, expected_pool_hashes: Mapping[str, str],
             expected_parent_manifest_sha256: str, seed: str, policy: Policy,
             test_only_pool_adapter: Any, quarantine_json: str | Path | None = None,
             quarantine_sha256: str | None = None,
             additional_pools: list[Mapping[str, Any]] | None = None,
             quality_exclusions_json: str | Path | None = None,
             quality_exclusions_sha256: str | None = None) -> _Prepared:
    if (quality_exclusions_json is None) != (quality_exclusions_sha256 is None):
        _fail("quality_exclusions_path_and_pin_required")
    policy.validate()
    if not isinstance(seed, str) or not seed or len(seed) > 200:
        _fail("invalid_selection_argument")
    if test_only_pool_adapter is not None:
        if policy == Policy() or expected_parent_manifest_sha256 == PARENT_SHA256:
            _fail("synthetic_override_forbidden_for_production")
        adapter = test_only_pool_adapter
    else:
        if policy != Policy() or expected_parent_manifest_sha256 != PARENT_SHA256:
            _fail("production_policy_and_baseline_required")
        adapter = _pinned_producer(rd._path(pool_dir), expected_pool_hashes)
    parent_path, pool_path = rd._path(parent_dir), rd._path(pool_dir)
    if parent_path == pool_path:
        _fail("input_source_conflation")
    parent, parent_names, parent_hashes = _parent(parent_path, expected_parent_manifest_sha256, policy)
    pool, pool_names, pool_hashes = _pool(pool_path, expected_pool_hashes, parent, policy, adapter)
    allowed_pool, quarantine, quarantine_audit, quarantine_inputs = _quarantine(
        pool_path, parent, pool, adapter, quarantine_json, quarantine_sha256)
    # Reuse exact path/hash shape and duplicate-path checks from surplus assembly.
    specs = sa._additional_pool_specs(additional_pools, parent_path, pool_path)
    additional_inputs, additional_bindings, candidate_pools = [], [], [pool]
    if specs and adapter.MARKER not in PRODUCER_CONTRACTS:
        _fail("additional_pools_require_native_primary")
    for path, pins in specs:
        producer = _pinned_producer(path, pins)
        candidates, names, hashes = _pool(path, pins, parent, policy, producer)
        additional_inputs.append((path, names, hashes))
        additional_bindings.append({"path": str(path), "hashes": hashes,
                                    "pool_marker": producer.MARKER, "candidate_count": len(candidates)})
        candidate_pools.append(candidates)
    pool = _join_pools(candidate_pools)
    if quarantine is not None:
        held = [{e[field] for e in quarantine_audit}
                for field in ("source_key", "source_cluster_id", "public_cluster_id")]
        allowed_pool = [r for r in pool if not any(key in held[j] for j, key in enumerate(r.keys()))]
        quarantine["primary_removed_candidate_count"] = quarantine["removed_candidate_count"]
        quarantine["removed_candidate_count"] = len(pool) - len(allowed_pool)
        quarantine["additional_removed_candidate_count"] = (quarantine["removed_candidate_count"]
                                                             - quarantine["primary_removed_candidate_count"])
    else:
        allowed_pool = pool
    # Bind the FULL verified population, not the pilot-kept or eligible subset.
    # Keep the original parent for both final coverage checks (especially future).
    quality, quality_audit, quality_inputs = None, [], []
    quality_parent = parent
    pilot_ids = {r.item.item_id for r in allowed_pool}
    prior_exclusions = [{"item_id": r.item.item_id, "origin": "pool", "reason": "pinned_source_quarantine"}
                        for r in pool if r.item.item_id not in pilot_ids]
    quality_removed = []
    if quality_exclusions_json is not None:
        qpath = rd._path(quality_exclusions_json)
        verified_pool_pins = {str(pool_path): pool_hashes,
                              **{str(path): hashes for path, _, hashes in additional_inputs}}
        prior_pins = {} if quarantine is None else {"quarantine": quarantine["sha256"]}
        try:
            binding = qe.make_population_binding(parent, pool, parent_hashes=parent_hashes,
                pool_hashes=verified_pool_pins, protected_future_item_sha256=[
                    hashlib.sha256(r.item.item_id.encode()).hexdigest() for r in parent if _future(r)])
            quality_parent, quality_pool, quality, quality_audit = qe.apply_quality_holds(
                parent, pool, qpath, quality_exclusions_sha256, binding, prior_pins)
        except qe.ProtectedFutureConflict:
            _fail("protected_future_quality_hold_conflict")
        except qe.QualityHoldError as exc:
            _fail(str(exc))
        quality_ids = {r.item.item_id for r in quality_parent + quality_pool}
        # Intersection is mandatory: auxiliary holds can never restore pilot rows.
        allowed_pool = [r for r in allowed_pool if r.item.item_id in quality_ids]
        quality_removed = [{"item_id": r.item.item_id, "origin": origin,
                            "reason": "pinned_quality_exclusion"}
                           for origin, rows in (("parent", parent), ("pool", pool))
                           for r in rows if r.item.item_id not in quality_ids]
        quality_inputs = [(qpath.parent, {"quality_exclusions": qpath.name},
                           {"quality_exclusions": quality_exclusions_sha256})]
    eligible_parent, eligible_pool, exclusions = _eligible(quality_parent, allowed_pool)
    exclusions += prior_exclusions + quality_removed
    selected, diagnostics = _select(eligible_parent, eligible_pool, policy, seed)
    report = {"research_diagnostic_assembly_version": MARKER, "research_only": True, "release_ready": False,
              "release_policy": "restricted", "parent_hashes": parent_hashes, "pool_hashes": pool_hashes,
              "pool_marker": adapter.MARKER, "policy": asdict(policy), "selection_seed_sha256": hashlib.sha256(seed.encode()).hexdigest(),
              "test_only_synthetic": test_only_pool_adapter is not None, "feasible": selected is not None,
              "availability": _availability(eligible_parent, eligible_pool, policy), "selection_diagnostics": diagnostics,
              "private_exclusions": exclusions, "old_diagnosis_counted_in_quota": 0,
              "source_exclusion": "Every new candidate excludes all three keys of the entire baseline, including removed rows.",
              "counting_unit": "whole_items_not_noul_components", "production_ingestion_pinned": test_only_pool_adapter is None}
    pool_bindings = sorted([{"path": str(pool_path), "hashes": pool_hashes, "pool_marker": adapter.MARKER},
        *[{k: b[k] for k in ("path", "hashes", "pool_marker")} for b in additional_bindings]], key=lambda b: b["path"])
    report.update(additional_pools=additional_bindings, input_pool_count=len(candidate_pools),
                  input_pools_sha256=rd._digest(pool_bindings))
    if quarantine is not None:
        report["quarantine"] = quarantine
        report["private_quarantine_audit"] = quarantine_audit
    if quality is not None:
        report["quality_exclusions"] = quality
        report["private_quality_exclusions_audit"] = quality_audit
        report["quality_exclusions_artifact"] = {"sha256": quality_exclusions_sha256,
                                                  "version": qe.VERSION}
    shown, audits = [], []
    if selected is not None:
        report["coverage"] = _coverage(parent, pool, selected, policy)
        shown, audits, positions = _presentation(selected, seed)
        _coverage(parent, pool, shown, policy)
        # Opaque internal grouping metadata, never an item field or model input.
        # Eligibility and coverage above require new, passed, private-linked rows.
        linked_ids = sorted(r.item.item_id for r in shown if _diagnostic(r))
        if len(linked_ids) != report["coverage"]["report_linked_diagnostic_count"]:
            _fail("selected_coverage_failed")
        report["report_linked_diagnostic_item_ids"] = linked_ids
        report["private_position_balance"] = positions
        report["selected_item_ids_sha256"] = base._ids_digest({r.item.item_id for r in shown})
        report["selected_exact_rows_sha256"] = rd._digest([[hashlib.sha256(v).hexdigest() for v in r.lines] for r in shown])
        report["private_presentation_audit_sha256"] = rd._digest(audits)
    else:
        report["reason"] = "selection_infeasible_no_quota_or_source_relaxation"
    report["plan_sha256"] = rd._digest(report)
    result = _Prepared(report, shown, audits, [(parent_path, parent_names, parent_hashes),
        (pool_path, pool_names, pool_hashes), *additional_inputs, *quarantine_inputs, *quality_inputs])
    result.unchanged()
    return result


def plan_research_diagnostic(parent_dir: str | Path, pool_dir: str | Path, *,
        expected_pool_hashes: Mapping[str, str], expected_parent_manifest_sha256: str = PARENT_SHA256,
        seed: str = "research-diagnostic-v1", policy: Policy = Policy(), test_only_pool_adapter: Any = None,
        quarantine_json: str | Path | None = None, quarantine_sha256: str | None = None,
        additional_pools: list[Mapping[str, Any]] | None = None,
        quality_exclusions_json: str | Path | None = None,
        quality_exclusions_sha256: str | None = None) -> dict[str, Any]:
    """Read-only plan; pins use the producer's exact POOL_NAMES role keys.

    additional_pools is a list of {"path": absolute directory, "hashes": all eight
    role pins}. Every producer export is replayed independently. Quarantine proof
    belongs to the primary pool; its three-key exclusions apply to the whole union.
    Optional quality holds bind that full union before eligibility and intersect
    pilot-kept rows. Their owner-only artifact and base64 evidence bytes are
    verified, not clinical adjudication, reviewer identity or receipt authenticity.
    """
    return _prepare(parent_dir, pool_dir, expected_pool_hashes=expected_pool_hashes,
        expected_parent_manifest_sha256=expected_parent_manifest_sha256, seed=seed, policy=policy,
        test_only_pool_adapter=test_only_pool_adapter, quarantine_json=quarantine_json,
        quarantine_sha256=quarantine_sha256, additional_pools=additional_pools,
        quality_exclusions_json=quality_exclusions_json, quality_exclusions_sha256=quality_exclusions_sha256).report


def build_research_diagnostic(parent_dir: str | Path, pool_dir: str | Path, output_dir: str | Path, *,
        expected_pool_hashes: Mapping[str, str], expected_plan_sha256: str,
        expected_parent_manifest_sha256: str = PARENT_SHA256, seed: str = "research-diagnostic-v1",
        policy: Policy = Policy(), test_only_pool_adapter: Any = None,
        quarantine_json: str | Path | None = None, quarantine_sha256: str | None = None,
        additional_pools: list[Mapping[str, Any]] | None = None,
        quality_exclusions_json: str | Path | None = None,
        quality_exclusions_sha256: str | None = None) -> dict[str, Any]:
    """Explicit build to a new restricted sibling only; never edits the baseline."""
    parent, output = rd._path(parent_dir), rd._path(output_dir)
    rd._pins({"plan": expected_plan_sha256}, {"plan"})
    if (output.parent != parent.parent or output.parent.name != "staging" or output.exists()
            or not output.name.startswith(OUTPUT_PREFIX) or not base._NAME.fullmatch(output.name)):
        _fail("unsafe_output")
    prepared = _prepare(parent_dir, pool_dir, expected_pool_hashes=expected_pool_hashes,
        expected_parent_manifest_sha256=expected_parent_manifest_sha256, seed=seed, policy=policy,
        test_only_pool_adapter=test_only_pool_adapter, quarantine_json=quarantine_json,
        quarantine_sha256=quarantine_sha256, additional_pools=additional_pools,
        quality_exclusions_json=quality_exclusions_json, quality_exclusions_sha256=quality_exclusions_sha256)
    if not prepared.report["feasible"]:
        _fail("selection_infeasible", prepared.report["availability"])
    if prepared.report["plan_sha256"] != expected_plan_sha256:
        _fail("plan_hash_mismatch")
    prepared.unchanged()
    stage = Path(tempfile.mkdtemp(prefix=".research-diagnostic-assembly-", dir=output.parent))
    try:
        os.chmod(stage, 0o700)
        produced = {}
        for index, (role, name) in enumerate(OUTPUT_NAMES.items()):
            base._write(stage / name, gzip.compress(b"".join(r.lines[index] for r in prepared.rows), mtime=0))
            produced[role] = {"filename": name, "sha256": base._sha(stage / name), "count": len(prepared.rows)}
        for role, name, raw in (
                ("presentation_audit", "private_presentation_audit.jsonl", b"".join(rd._canonical(a) + b"\n" for a in prepared.audits)),
                ("coverage", "coverage.json", rd._canonical(prepared.report) + b"\n")):
            base._write(stage / name, raw)
            produced[role] = {"filename": name, "sha256": base._sha(stage / name)}
        if "quarantine" in prepared.report:
            name = "private_quarantine_audit.jsonl"
            values = prepared.report["private_quarantine_audit"]
            base._write(stage / name, b"".join(rd._canonical(v) + b"\n" for v in values))
            produced["quarantine_audit"] = {"filename": name, "sha256": base._sha(stage / name), "count": len(values)}
        if "quality_exclusions" in prepared.report:
            name = "private_quality_exclusions_audit.jsonl"
            values = prepared.report["private_quality_exclusions_audit"]
            base._write(stage / name, b"".join(rd._canonical(v) + b"\n" for v in values))
            produced["quality_exclusions_audit"] = {
                "filename": name, "sha256": base._sha(stage / name), "count": len(values)}
        manifest = {k: v for k, v in prepared.report.items() if not k.startswith("private_")}
        manifest["outputs"] = produced
        base._write(stage / "assembly_manifest.json", rd._canonical(manifest) + b"\n")
        prepared.unchanged()
        output.mkdir(mode=0o700)
        try:
            for path in sorted(stage.iterdir()):
                os.rename(path, output / path.name)
            prepared.unchanged()
        except Exception:
            shutil.rmtree(output)
            raise
        return {"manifest_sha256": base._sha(output / "assembly_manifest.json"),
                "plan_sha256": prepared.report["plan_sha256"], **prepared.report["coverage"]}
    finally:
        shutil.rmtree(stage)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline pinned diagnostic assembly; read-only plan by default")
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--pool-pins-json", required=True, type=Path,
                        help="Owner-only JSON of all eight producer role hashes, including private_provenance")
    parser.add_argument("--seed", default="research-diagnostic-v1")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--quarantine-json", type=Path)
    parser.add_argument("--quarantine-sha256")
    parser.add_argument("--quality-exclusions-json", type=Path,
                        help="Owner-only pinned auxiliary holds; evidence bytes verified, not clinical adjudication")
    parser.add_argument("--quality-exclusions-sha256")
    parser.add_argument("--additional-pools-json", type=Path,
                        help='Owner-only JSON list of {"path": absolute pool directory, "hashes": all eight producer pins}')
    args = parser.parse_args(argv)
    if bool(args.output) != bool(args.expected_plan_sha256):
        parser.error("--output and --expected-plan-sha256 must be supplied together")
    if bool(args.quarantine_json) != bool(args.quarantine_sha256):
        parser.error("--quarantine-json and --quarantine-sha256 must be supplied together")
    if (args.quality_exclusions_json is None) != (args.quality_exclusions_sha256 is None):
        parser.error("--quality-exclusions-json and --quality-exclusions-sha256 must be supplied together")
    try:
        pins = rd._json(rd._read(rd._path(args.pool_pins_json)))
        kwargs = {"expected_pool_hashes": pins, "seed": args.seed}
        if args.additional_pools_json is not None:
            kwargs["additional_pools"] = rd._json(rd._read(rd._path(args.additional_pools_json)))
        if args.quarantine_json is not None:
            kwargs.update(quarantine_json=args.quarantine_json, quarantine_sha256=args.quarantine_sha256)
        if args.quality_exclusions_json is not None:
            kwargs.update(quality_exclusions_json=args.quality_exclusions_json,
                          quality_exclusions_sha256=args.quality_exclusions_sha256)
        result = (plan_research_diagnostic(args.parent, args.pool, **kwargs) if args.output is None else
                  build_research_diagnostic(args.parent, args.pool, args.output,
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
