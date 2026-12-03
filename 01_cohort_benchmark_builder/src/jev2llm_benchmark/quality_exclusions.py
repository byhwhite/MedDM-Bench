"""Auxiliary offline quality holds; NOT adjudication or a pilot-quarantine verifier.

The caller supplies already validated Row objects and independently trusted pins.
Apply to the full frozen population, then INTERSECT kept rows with existing pilot
quarantine/eligibility. Never replace those checks or change future-count policy.
No source-consistency runner internals, model calls, or source scans are used.

Schema v1 is deliberately closed. Evidence objects contain sha256 + base64 of
exact local bytes (sample, policy, adjudication, receipts). This verifies byte
bindings ONLY, not decision correctness, signatures, source truth, or reviewer
identity. The outer artifact pin is the trust root. IDs and audits are private.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

VERSION = "quality-exclusions-v1"
REASONS = frozenset({"source_mismatch", "answer_unsupported", "source_unavailable",
                     "ambiguous_source", "identity_conflict", "pending_review"})
DECISIONS = frozenset({"hold", "exclude"})
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024


class QualityHoldError(ValueError):
    """Error messages are fixed codes, never row values or source text."""


class ProtectedFutureConflict(QualityHoldError):
    """A hold conflicts with preservation; caller must stop, not restore rows."""


def _fail(code):
    raise QualityHoldError(code)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hex(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _fields(value, fields):
    if type(value) is not dict or set(value) != set(fields):
        _fail("invalid_schema")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate_json_key")
        result[key] = value
    return result


def _json(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                          parse_constant=lambda _: _fail("invalid_json"))
    except (UnicodeError, ValueError, RecursionError):
        _fail("invalid_json")


def _pins(value, nonempty=True):
    if (type(value) is not dict or (nonempty and not value)
            or any(type(k) is not str or not k or not _hex(v) for k, v in value.items())):
        _fail("invalid_hash_pins")


def _snapshot(row):
    try:
        lines = row.lines
        keys = tuple(row.keys())
        item_id = row.item.item_id
        content = row.private.content_sha256
        if (type(lines) is not tuple or len(lines) != 3
                or any(type(x) is not bytes for x in lines) or len(keys) != 3
                or any(type(x) is not str or not x for x in (*keys, item_id))
                or not _hex(content)):
            _fail("invalid_row_snapshot")
        item, gold, private = [_json(x) for x in lines]
        if (item["item_id"] != item_id or gold["item_id"] != item_id
                or private["item_id"] != item_id
                or keys != (private["source_record_id"], private["source_cluster_id"],
                            item["metadata"]["cluster_id"])
                or private["content_sha256"] != content):
            _fail("row_snapshot_mismatch")
        # Stable contract copied from the prospective rule, not runner internals.
        future = (private.get("source_family") == "mimic"
                  and item["metadata"].get("source_family") == "mimic"
                  and item.get("task_type") == "prognosis_outcome"
                  and item.get("primitive") == "noul"
                  and gold.get("answer", {}).get("kind") == "noul"
                  and gold.get("policy_id") == "outcome.in_hospital_death"
                  and gold.get("rule_id") == "mimic.outcome.in_hospital_death"
                  and gold.get("rule_version") == "mimic-gold-policy-4.3.0")
        return {"item_sha256": _sha(item_id.encode("utf-8")),
                "source_key": keys[0], "source_cluster_id": keys[1],
                "public_cluster_id": keys[2], "content_sha256": content,
                # Length-unambiguous ordered digest of exact item/gold/private bytes.
                "triplet_sha256": _sha(_canonical([_sha(x) for x in lines]))}, future
    except (AttributeError, KeyError, TypeError, UnicodeError):
        _fail("invalid_row_snapshot")


def _population(parent_rows, pool_rows):
    populations, futures, seen = {}, set(), set()
    for role, rows in (("parent", parent_rows), ("pool", pool_rows)):
        snapshots = []
        for row in rows:
            snapshot, future = _snapshot(row)
            key = snapshot["item_sha256"]
            if key in seen:
                _fail("duplicate_population_item")
            seen.add(key)
            if future:
                futures.add(key)
            snapshots.append(snapshot)
        populations[role] = sorted(snapshots, key=lambda x: x["item_sha256"])
    return populations, futures


def make_population_binding(parent_rows, pool_rows, *, parent_hashes: Mapping[str, str],
                            pool_hashes: Mapping[str, Mapping[str, str]],
                            protected_future_item_sha256=()) -> dict[str, Any]:
    """Build private canonical binding from frozen rows + verified file role maps.

    pool_hashes is {stable_pool_name: {exact_role: sha256}}; no role is stripped.
    Caller must verify these file pins via producer contracts and _Prepared input
    snapshots. This module cannot reconstruct gzip/manifests from row bytes.
    Additional protected future hashes may extend, never shrink, known protection.
    """
    _pins(parent_hashes)
    if type(pool_hashes) is not dict or not pool_hashes:
        _fail("invalid_pool_bindings")
    for name, pins in pool_hashes.items():
        if type(name) is not str or not name:
            _fail("invalid_pool_bindings")
        _pins(pins)
    population, futures = _population(parent_rows, pool_rows)
    extra = list(protected_future_item_sha256)
    if any(not _hex(x) for x in extra) or len(extra) != len(set(extra)):
        _fail("invalid_protected_future")
    all_ids = {x["item_sha256"] for rows in population.values() for x in rows}
    if not set(extra) <= all_ids:
        _fail("orphan_protected_future")
    # JSON round-trip detaches all caller mutable dictionaries.
    return _json(_canonical({"version": "quality-population-v1", "parent_hashes": parent_hashes,
                  "pool_hashes": pool_hashes, "rows": population,
                  "protected_future_item_sha256": sorted(futures | set(extra))}))


def _read_artifact(path, expected):
    if not _hex(expected):
        _fail("invalid_artifact_pin")
    fd = None
    try:
        path = Path(path)
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid()
                or before.st_mode & 0o077 or before.st_nlink != 1):
            _fail("unsafe_artifact_file")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        current = os.fstat(fd)
        if ((before.st_dev, before.st_ino) != (current.st_dev, current.st_ino)
                or not stat.S_ISREG(current.st_mode) or current.st_uid != os.getuid()
                or current.st_mode & 0o077 or current.st_nlink != 1):
            _fail("unsafe_artifact_file")
        with os.fdopen(fd, "rb") as stream:
            fd = None
            raw = stream.read(MAX_ARTIFACT_BYTES + 1)
        if len(raw) > MAX_ARTIFACT_BYTES:
            _fail("artifact_too_large")
        if _sha(raw) != expected:
            _fail("artifact_hash_mismatch")
        return _json(raw)
    except (OSError, TypeError):
        _fail("artifact_read_failed")
    finally:
        if fd is not None:
            os.close(fd)


def _evidence(value):
    _fields(value, {"sha256", "base64"})
    if not _hex(value["sha256"]) or type(value["base64"]) is not str:
        _fail("invalid_evidence")
    try:
        raw = base64.b64decode(value["base64"], validate=True)
    except (ValueError, UnicodeError):
        _fail("invalid_evidence")
    if not raw or _sha(raw) != value["sha256"]:
        _fail("evidence_hash_mismatch")
    return value["sha256"]


def apply_quality_holds(parent_rows, pool_rows, artifact_path, expected_sha256,
                        population_binding, prior_exclusion_pins):
    """Return (kept_parent, kept_pool, safe_summary, PRIVATE audit).

    No accept/release decisions exist. Every entry must resolve exactly one
    original row with all six identity/byte pins. Source scope removes every row
    sharing ANY corresponding source identity, irrespective of source family.
    Repeated anchors or overlapping removals are rejected, not silently merged.
    The passed population binding and prior pins must be independently trusted.
    Evidence bytes are bound, but their semantics are explicitly NOT verified.
    Retain artifact_path/expected_sha256 in assembler input snapshots and recheck
    before commit; this call snapshots bytes but does not lock later writes.
    """
    parent, pool = list(parent_rows), list(pool_rows)
    _fields(population_binding, {"version", "parent_hashes", "pool_hashes", "rows",
                                 "protected_future_item_sha256"})
    recomputed = make_population_binding(parent, pool,
        parent_hashes=population_binding["parent_hashes"],
        pool_hashes=population_binding["pool_hashes"],
        protected_future_item_sha256=population_binding["protected_future_item_sha256"])
    if recomputed != population_binding:
        _fail("population_binding_mismatch")
    _pins(prior_exclusion_pins, nonempty=False)
    artifact = _read_artifact(artifact_path, expected_sha256)
    _fields(artifact, {"version", "population_binding", "population_sha256",
                       "prior_exclusion_pins", "evidence", "entries"})
    if artifact["version"] != VERSION:
        _fail("unsupported_version")
    if (artifact["population_binding"] != recomputed
            or artifact["population_sha256"] != _sha(_canonical(recomputed))):
        _fail("population_binding_mismatch")
    if artifact["prior_exclusion_pins"] != prior_exclusion_pins:
        _fail("prior_exclusion_pin_mismatch")
    evidence = artifact["evidence"]
    _fields(evidence, {"frozen_sample", "review_policy", "adjudication", "decision_receipts"})
    evidence_pins = {k: _evidence(evidence[k]) for k in
                     ("frozen_sample", "review_policy", "adjudication")}
    if type(evidence["decision_receipts"]) is not list or not evidence["decision_receipts"]:
        _fail("invalid_receipts")
    receipts = [_evidence(x) for x in evidence["decision_receipts"]]
    if len(receipts) != len(set(receipts)):
        _fail("duplicate_receipt")
    snapshots = [(role, row, _snapshot(row)[0]) for role, rows in
                 (("parent", parent), ("pool", pool)) for row in rows]
    by_id = {s["item_sha256"]: s for _, _, s in snapshots}
    if type(artifact["entries"]) is not list:
        _fail("invalid_entries")
    held, anchors, audit = set(), set(), []
    identity_fields = {"item_sha256", "source_key", "source_cluster_id", "public_cluster_id",
                       "content_sha256", "triplet_sha256"}
    for entry in artifact["entries"]:
        _fields(entry, identity_fields | {"scope", "decision", "reason", "receipt_sha256"})
        if (type(entry["scope"]) is not str or entry["scope"] not in {"item", "source"}
                or type(entry["decision"]) is not str or entry["decision"] not in DECISIONS
                or type(entry["reason"]) is not str or entry["reason"] not in REASONS
                or not _hex(entry["receipt_sha256"]) or entry["receipt_sha256"] not in receipts
                or not _hex(entry["item_sha256"])):
            _fail("invalid_hold_entry")
        key = entry["item_sha256"]
        if key in anchors:
            _fail("duplicate_hold_target")
        anchors.add(key)
        if key not in by_id:
            _fail("orphan_hold_target")
        if {k: entry[k] for k in identity_fields} != by_id[key]:
            _fail("hold_target_mismatch")
        targets = [(role, s) for role, _, s in snapshots if s["item_sha256"] == key or
                   (entry["scope"] == "source" and any(s[k] == entry[k] for k in
                    ("source_key", "source_cluster_id", "public_cluster_id")))]
        for role, snapshot in targets:
            target = snapshot["item_sha256"]
            if target in held:
                _fail("duplicate_hold_removal")
            held.add(target)
            audit.append({"origin": role, **snapshot, "anchor_item_sha256": key,
                          "scope": entry["scope"], "decision": entry["decision"],
                          "reason": entry["reason"], "receipt_sha256": entry["receipt_sha256"]})
    if held & set(recomputed["protected_future_item_sha256"]):
        raise ProtectedFutureConflict("protected_future_quality_hold_conflict")
    kept_parent = [r for r in parent if _snapshot(r)[0]["item_sha256"] not in held]
    kept_pool = [r for r in pool if _snapshot(r)[0]["item_sha256"] not in held]
    summary = {"version": VERSION, "artifact_sha256": expected_sha256,
               "population_sha256": artifact["population_sha256"],
               "removed_parent_count": len(parent) - len(kept_parent),
               "removed_pool_count": len(pool) - len(kept_pool),
               "entry_count": len(artifact["entries"]), "evidence_bytes_hash_verified": True,
               "evidence_semantics_proven": False, "receipt_authenticity_verified": False,
               "pilot_quarantine_verified": False, "labels_mutated": False,
               "evidence_sha256": evidence_pins, "decision_receipts_sha256": sorted(receipts)}
    return kept_parent, kept_pool, summary, audit
