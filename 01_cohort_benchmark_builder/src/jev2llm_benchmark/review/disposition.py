"""Offline, non-authoritative v1 disposition; never upgrades a gold label.

Separate from batch.py's API triage ledger. No requests, source IDs, text, gold,
private locators, or unkeyed identifiers are written to this ledger.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import hmac
import os
import re
import sqlite3
import stat
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

from .. import _json_compat as orjson
from pydantic import ValidationError

from ..schemas import BenchmarkItem, GoldRecord, PrivateProvenanceRecord
from .batch import BatchFailure, _manifest

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"(gold|private)-\d{5}\.jsonl\.gz\Z")
# The legacy PMC regex match is NOT a validated patient-level semantic assertion.
# These are the known fragile families, including negation, scope/attribution,
# subject switching, treatment intent, temporality, and outcome confusion.
_PMC_CODES = {
    "screen": "pmc_regex_risk_scope", "diagnosis": "pmc_regex_diagnosis_scope",
    "differential": "pmc_regex_differential_intent",
    "investigation": "pmc_regex_finding_negation",
    "treatment": "pmc_regex_procedure_intent",
    "medication": "pmc_regex_medication_negation",
    "adverse": "pmc_regex_attribution",
    "prognosis": "pmc_regex_outcome_subject",
    "followup": "pmc_regex_recurrence_temporality",
}
_PMC_TASK_PREFIX = {
    "screening_risk": "screen", "diagnosis": "diagnosis",
    "differential_diagnosis": "differential", "investigation_interpretation": "investigation",
    "treatment_procedure": "treatment", "medication": "medication",
    "adverse_event_complication": "adverse", "prognosis_outcome": "prognosis",
    "follow_up_recurrence": "followup",
}
_CATEGORIES = ("structurally_unsafe", "requires_semantic_review", "candidate_keep_pending_review")


def _verified_shards(manifest: dict[str, Any], root: Path, kind: str, expected: int) -> list[Path]:
    entries = manifest["shards"][kind]
    if not isinstance(entries, list) or not entries:
        raise ValueError
    paths = []
    total = 0
    for entry in entries:
        name = entry["path"]
        if (not isinstance(name, str) or not _NAME.fullmatch(name) or not name.startswith(kind + "-")
                or type(entry["records"]) is not int or entry["records"] < 1
                or type(entry["size_bytes"]) is not int or entry["size_bytes"] < 1
                or not isinstance(entry["sha256"], str) or not _HASH.fullmatch(entry["sha256"])):
            raise ValueError
        path = root / kind / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size_bytes"]:
            raise ValueError
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError
        paths.append(path)
        total += entry["records"]
    if total != expected or len(paths) != len(set(paths)):
        raise ValueError
    return paths


def _lines(paths: list[Path], counts: list[int]) -> Iterator[dict[str, Any]]:
    for path, expected in zip(paths, counts):
        observed = 0
        with gzip.open(path, "rb") as fh:
            for line in fh:
                value = orjson.loads(line)
                if not isinstance(value, dict):
                    raise ValueError
                observed += 1
                yield value
        if observed != expected:
            raise ValueError


def _classify(item: BenchmarkItem, gold: GoldRecord, private: PrivateProvenanceRecord) -> tuple[str, str, int]:
    """Static evidence flags only; 'candidate' never means correct or retained."""
    family = item.metadata.source_family.value
    task = item.task_type.value
    if (item.item_id != gold.item_id or item.item_id != private.item_id
            or item.metadata.provenance_ref != private.provenance_ref
            or family != private.source_family.value or gold.policy_id != private.policy_id
            or gold.rule_id != private.rule_id or gold.rule_version != private.rule_version
            or gold.rule_output != private.rule_output):
        return "structurally_unsafe", "triplet_mismatch", 1
    if family == "pmc_patients":
        if item.metadata.generation_method != "pmc_local_fact_rules_v2" or not gold.rule_id or not gold.rule_id.startswith("pmc.local."):
            return "structurally_unsafe", "unsupported_legacy_policy", 1
        prefix = _PMC_TASK_PREFIX[task]
        if not gold.rule_id.startswith("pmc.local." + prefix + "."):
            return "structurally_unsafe", "triplet_mismatch", 1
        # Even an explicit regex match can have wrong subject, negation or scope.
        return "structurally_unsafe", _PMC_CODES[prefix], 1
    if family != "mimic" or item.metadata.generation_method != "mimic_deterministic_v3":
        return "structurally_unsafe", "unsupported_legacy_policy", 1
    state = item.state
    if task == "follow_up_recurrence":
        if gold.rule_id != "mimic.readmission.complete_follow_up" or gold.answer.kind != "noul":
            return "structurally_unsafe", "triplet_mismatch", 1
        if gold.answer.label is not True:
            return "structurally_unsafe", "mimic_readmission_uncaptured_negative", 1
        return "requires_semantic_review", "mimic_readmission_positive_verify", 1
    if task == "treatment_procedure":
        # Date-only ICD rows cannot resolve admission/discharge/window edges;
        # absence of a row cannot prove a negative. Neither polarity is cleared.
        if gold.answer.kind == "noul" and gold.answer.label is False:
            return "structurally_unsafe", "mimic_procedure_absence_unproven", 1
        return "structurally_unsafe", "mimic_procedure_date_boundary", 1
    if task in {"medication", "investigation_interpretation"}:
        key = "early_medications" if task == "medication" else "early_laboratory_results"
        expected = "mimic.medication_family.strict_dictionary" if task == "medication" else "mimic.lab_family.strict_count"
        if gold.rule_id != expected or gold.answer.kind != "choice":
            return "structurally_unsafe", "triplet_mismatch", 1
        timeline = state.get("early_timeline")
        hours = state.get("observation_window_hours")
        if (not isinstance(timeline, list) or type(hours) not in (int, float) or hours <= 0
                or any(not isinstance(e, dict) or type(e.get("hours_from_admission")) not in (int, float)
                       or not 0 <= e["hours_from_admission"] <= hours for e in timeline)):
            return "structurally_unsafe", "mimic_preadmission_window", 1
        entries = state.get(key)
        if not isinstance(entries, list) or not entries:
            return "structurally_unsafe", "mimic_visible_facts_missing", 1
        # v3 capped visible facts and sometimes counted more than visible rows.
        source_count = gold.rule_output.get("source_fact_count")
        if (len(entries) >= 20 or
                type(source_count) is int and source_count > len(entries)):
            # v3 used a 20-row public cap. At the cap, additional source rows
            # cannot be excluded even when the rule output lacks a source count.
            return "structurally_unsafe", "mimic_truncated_visible_facts", 1
        # Below the cap still needs independent source/semantic verification.
        return "requires_semantic_review", "mimic_visible_family_verify", 1
    if task == "prognosis_outcome" and gold.rule_id == "mimic.outcome.in_hospital_death":
        return "candidate_keep_pending_review", "mimic_outcome_pending_review", 0
    return "structurally_unsafe", "unsupported_legacy_policy", 1


def _private_dir(directory: Path) -> None:
    if directory.is_symlink():
        raise ValueError
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError


def _private_file(path: Path) -> int:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o077 or info.st_nlink != 1
            or path.stat(follow_symlinks=False).st_ino != info.st_ino):
        os.close(fd)
        raise ValueError
    return fd


def run_disposition(manifest_path: str | Path, directory: str | Path) -> dict[str, Any]:
    """Verify full v1 triplets, then persist one private row per selected item."""
    manifest_path, directory = Path(manifest_path), Path(directory)
    manifest_hash, item_shards = _manifest(manifest_path)  # batch's trusted item manifest reader
    try:
        raw = orjson.loads(manifest_path.read_bytes())
        selected = sum(count for _, count in item_shards)
        if selected != 16400:
            raise ValueError
        gold_shards = _verified_shards(raw, manifest_path.parent, "gold", selected)
        private_shards = _verified_shards(raw, manifest_path.parent, "private", selected)
        _private_dir(directory)
        fd = _private_file(directory / "disposition.sqlite3")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            conn = sqlite3.connect(str(directory / "disposition.sqlite3"))
            try:
                conn.execute("PRAGMA journal_mode=DELETE")
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
                conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
                    ordinal INTEGER PRIMARY KEY, item_hash TEXT NOT NULL UNIQUE,
                    source_family TEXT NOT NULL, organ TEXT NOT NULL, task_type TEXT NOT NULL,
                    primitive TEXT NOT NULL, category TEXT NOT NULL, reason TEXT NOT NULL,
                    high_risk INTEGER NOT NULL CHECK (high_risk IN (0,1)))""")
                meta = dict(conn.execute("SELECT name,value FROM meta"))
                if meta:
                    if meta.get("manifest_sha256") != manifest_hash or not _HASH.fullmatch(meta.get("hmac_key", "")):
                        raise ValueError
                    key = bytes.fromhex(meta["hmac_key"])
                else:
                    key = os.urandom(32)
                    with conn:
                        conn.executemany("INSERT INTO meta VALUES (?,?)", (("manifest_sha256", manifest_hash), ("hmac_key", key.hex())))
                counts: Counter[str] = Counter()
                cells: Counter[tuple[str, str, str]] = Counter()
                sources: Counter[str] = Counter()
                with conn:
                    for ordinal, (i, g, p) in enumerate(zip(
                        _lines([s for s, _ in item_shards], [n for _, n in item_shards]),
                        _lines(gold_shards, [e["records"] for e in raw["shards"]["gold"]]),
                        _lines(private_shards, [e["records"] for e in raw["shards"]["private"]]),
                        strict=True,
                    ), 1):
                        item = BenchmarkItem.model_validate(i)
                        gold = GoldRecord.model_validate(g)
                        private = PrivateProvenanceRecord.model_validate(p)
                        # Never persist source identifiers, raw items, or unkeyed hashes.
                        opaque = hmac.new(key, item.item_id.encode(), hashlib.sha256).hexdigest()
                        category, reason, risk = _classify(item, gold, private)
                        row = (ordinal, opaque, item.metadata.source_family.value, item.organ.value,
                               item.task_type.value, item.primitive.value, category, reason, risk)
                        existing = conn.execute("SELECT * FROM decisions WHERE ordinal=?", (ordinal,)).fetchone()
                        if existing is not None and existing != row:
                            raise ValueError
                        conn.execute("INSERT OR IGNORE INTO decisions VALUES (?,?,?,?,?,?,?,?,?)", row)
                        counts[category] += 1
                        cells[(item.organ.value, item.task_type.value, category)] += 1
                        sources[item.metadata.source_family.value] += 1
                if sum(counts.values()) != selected or conn.execute("SELECT count(*) FROM decisions").fetchone()[0] != selected:
                    raise ValueError
                # Aggregate manifest contains fixed taxonomy/code fields, never record text/IDs.
                summary = {"schema_version": "disposition-1", "release_manifest_sha256": manifest_hash,
                           "selected": selected, "categories": {c: counts[c] for c in _CATEGORIES},
                           "sources": dict(sorted(sources.items())),
                           "reason_counts": dict(conn.execute("SELECT reason,count(*) FROM decisions GROUP BY reason")),
                           "high_risk": conn.execute("SELECT count(*) FROM decisions WHERE high_risk=1").fetchone()[0],
                           "cells": [{"organ": a, "task_type": b, "category": c, "count": n}
                                     for (a, b, c), n in sorted(cells.items())],
                           "review_status": "all_pending_no_gold_changes", "api_calls": 0}
                path = directory / "disposition_manifest.json"
                manifest_fd = _private_file(path)
                try:
                    with os.fdopen(manifest_fd, "wb") as fh:
                        fh.write(orjson.dumps(summary, option=orjson.OPT_SORT_KEYS))
                        fh.flush()
                        os.fsync(fh.fileno())
                except Exception:
                    raise
                return summary
            finally:
                conn.close()
        finally:
            os.close(fd)
    except (OSError, ValueError, KeyError, TypeError, ValidationError, sqlite3.Error, orjson.JSONDecodeError, EOFError):
        raise BatchFailure("disposition_invalid") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline restricted v1 disposition (no API or gold promotion)")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--ledger-dir", required=True)
    options = parser.parse_args(argv)
    try:
        summary = run_disposition(options.manifest, options.ledger_dir)
    except Exception:
        print('{"error":"disposition_invalid"}', file=sys.stderr)
        return 2
    print(orjson.dumps({"selected": summary["selected"], "categories": summary["categories"],
                        "sources": summary["sources"], "high_risk": summary["high_risk"]}).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
