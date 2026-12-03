"""Offline-first, resumable semantic triage of restricted release or v2 candidate items.

Run with ``python -m jev2llm_benchmark.review.batch``. The private ledger
contains keyed, opaque item hashes and decision codes, never review text,
source IDs, gold answers, credentials, response bodies, or evidence quotes.
Manifest-verified restricted gold is joined in memory only and never leaves the
process. Triage is non-authoritative and cannot promote gold records.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import hmac
import math
import os
import re
import sqlite3
import stat
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from .. import _json_compat as orjson
from pydantic import ValidationError

from ..providers.http import ProviderError, RetryPolicy, post_json
from ..schemas import BenchmarkItem, ChoiceCriteria, ChoiceGold, GoldRecord, NoulCriteria, NoulGold, ScoreCriteria, ScoreGold
from . import blind
from .semantic import INVALID_RESPONSE_CATEGORIES, SemanticReviewer, InvalidReviewResponse, ReviewTriage

_SHARD_NAME = re.compile(r"items-\d{5}\.jsonl\.gz\Z")
_GOLD_NAME = re.compile(r"gold-\d{5}\.jsonl\.gz\Z")
_COMPARISONS = frozenset({"match", "mismatch", "comparison_unavailable"})
# Only offline validation writes may share a transaction. Execution always commits
# each pending marker before transport, including when resuming a dry-run ledger.
_DRY_RUN_COMMIT_ROWS = 256
_TRIAGE_POLICY = "obvious-error-triage-v4"
# Independent of triage_policy: older ledgers may contain unclassified failures.
_INVALID_REASON_VERSION = "response-invalid-reasons-v1"
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_REASONS = frozenset({
    "ok", "input_invalid", "input_unsafe", "response_invalid", "key_missing",
    "http_failure", "transport_failure", "provider_failure", "internal_failure",
})


class BatchFailure(Exception):
    """Only constant, public-safe reason codes are used in CLI error output."""

    def __init__(self, code: str) -> None:
        super().__init__(code)


def _endpoint(base_url: str) -> bool:
    try:
        parsed = urlsplit(base_url)
        return (parsed.scheme == "https" and bool(parsed.hostname) and
                parsed.username is None and parsed.password is None and
                not parsed.query and not parsed.fragment and
                not any(c.isspace() for c in base_url))
    except ValueError:
        return False


def _verified_shards(path: Path, entries: Any, kind: str, selected: int) -> list[tuple[Path, int]]:
    if not isinstance(entries, list) or not entries:
        raise ValueError
    name_pattern = _SHARD_NAME if kind == "items" else _GOLD_NAME
    shards: list[tuple[Path, int]] = []
    seen: set[str] = set()
    for entry in entries:
        name, count, digest, size = (entry[key] for key in ("path", "records", "sha256", "size_bytes"))
        if (not isinstance(name, str) or not name_pattern.fullmatch(name) or name in seen or
            not isinstance(count, int) or isinstance(count, bool) or count < 1 or
            not isinstance(size, int) or isinstance(size, bool) or size < 1 or
            not isinstance(digest, str) or not _HASH.fullmatch(digest)):
            raise ValueError
        seen.add(name)
        shard = path.parent / kind / name
        if not shard.is_file() or shard.is_symlink() or shard.stat().st_size != size:
            raise ValueError
        check = hashlib.sha256()
        with shard.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                check.update(chunk)
        if check.hexdigest() != digest:
            raise ValueError
        shards.append((shard, count))
    if sum(count for _, count in shards) != selected:
        raise ValueError
    return shards


def _manifest(path: Path) -> tuple[str, list[tuple[Path, int]]]:

    try:
        raw = path.read_bytes()
        manifest = orjson.loads(raw)
        if (not isinstance(manifest, dict) or manifest.get("release_policy") != "restricted" or
            manifest.get("schema_version") != "1.0.0"):
            raise ValueError
        selection = manifest["run_manifest"]["selection"]["selected"]
        if type(selection) is not int or selection < 1:
            raise ValueError
        items = _verified_shards(path, manifest["shards"]["items"], "items", selection)
        return hashlib.sha256(raw).hexdigest(), items
    except (KeyError, TypeError, ValueError, OSError, orjson.JSONDecodeError):
        raise BatchFailure("manifest_invalid") from None


def _candidate(path: Path) -> tuple[str, str, list[tuple[int, dict[str, Any]]], dict[str, GoldRecord]]:
    """Accept only the fixed, restricted v2 assembly triplet, never caller files."""
    try:
        if path.name != "assembly_manifest.json" or path.is_symlink():
            raise ValueError
        directory = path.parent
        if directory.is_symlink():
            raise ValueError
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError
        for name in ("assembly_manifest.json", "items.jsonl.gz", "gold.jsonl.gz", "private_provenance.jsonl.gz"):
            entry = directory / name
            info = entry.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
                info.st_mode & 0o077 or info.st_nlink != 1):
                raise ValueError
        manifest = orjson.loads(path.read_bytes())
        if (not isinstance(manifest, dict) or manifest.get("review_candidate_version") != "2" or
            manifest.get("release_policy") != "restricted" or manifest.get("schema_version") != "1.0.0" or
            not isinstance(manifest.get("outputs"), dict) or
            any(manifest["outputs"].get(key) != name for key, name in
                (("items", "items.jsonl.gz"), ("gold", "gold.jsonl.gz"), ("private", "private_provenance.jsonl.gz")))):
            raise ValueError
        digest = manifest.get("selected_item_ids_sha256")
        count = manifest.get("selection", {}).get("selected")
        if not isinstance(digest, str) or not _HASH.fullmatch(digest) or type(count) is not int or count < 1:
            raise ValueError
        hashes, _, rows = blind._bundle(directory)
        ids = {item.item_id for item, _, _ in rows}
        if (len(rows) != count or
            hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() != digest or
            len({item.metadata.provenance_ref for item, _, _ in rows}) != count or
            len({private.provenance_ref for _, _, private in rows}) != count or
            any(item.metadata.gold_grade != answer.grade or
                (isinstance(item.criteria, ChoiceCriteria) and isinstance(answer.answer, ChoiceGold) and
                 not {answer.answer.option_id, *answer.answer.acceptable_option_ids} <=
                 {option.id for option in item.criteria.options}) or
                (isinstance(item.criteria, ScoreCriteria) and isinstance(answer.answer, ScoreGold) and
                 not item.criteria.levels[0].value <= answer.answer.value <= item.criteria.levels[-1].value)
                for item, answer, _ in rows)):
            raise ValueError
        # The in-memory snapshot is the only candidate item stream used for API
        # calls; changes to compressed input after validation cannot alter it.
        records = [(index, item.model_dump(mode="json")) for index, (item, _, _) in enumerate(rows, 1)]
        gold = {item.item_id: answer for item, answer, _ in rows}
        # The blind loader hashes each file before parsing; recheck after parsing
        # to detect ordinary in-place changes before opening the ledger.
        for kind, name in (("manifest", "assembly_manifest.json"), ("items", "items.jsonl.gz"),
                           ("gold", "gold.jsonl.gz"), ("private", "private_provenance.jsonl.gz")):
            entry = directory / name
            info = entry.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
                info.st_mode & 0o077 or info.st_nlink != 1 or
                hashlib.sha256(entry.read_bytes()).hexdigest() != hashes[kind]):
                raise ValueError
        binding = hashlib.sha256(orjson.dumps([hashes[k] for k in ("manifest", "items", "gold", "private")])).hexdigest()
        return hashes["manifest"], binding, records, gold
    except (OSError, ValueError, TypeError, KeyError, AttributeError, blind.BlindReviewError, orjson.JSONDecodeError):
        raise BatchFailure("candidate_invalid") from None


def _records(shards: list[tuple[Path, int]]) -> Iterator[tuple[int, dict[str, Any] | None]]:
    ordinal = 0
    try:
        for shard, expected in shards:
            count = 0
            with gzip.open(shard, "rb") as handle:
                for line in handle:
                    if not line.strip():
                        raise BatchFailure("shard_invalid")
                    ordinal += 1
                    count += 1
                    try:
                        raw = orjson.loads(line)
                    except orjson.JSONDecodeError:
                        raw = None
                    yield ordinal, raw if isinstance(raw, dict) else None
            if count != expected:
                raise BatchFailure("shard_invalid")
    except (OSError, EOFError):
        raise BatchFailure("shard_invalid") from None


def _gold_join(manifest: Path, manifest_hash: str,
               items: list[tuple[Path, int]]) -> tuple[dict[str, GoldRecord], list[tuple[int, dict[str, Any]]]]:
    """Verify both sides of the local join before any API call; never persist answers."""
    try:
        manifest_bytes = manifest.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != manifest_hash:
            raise ValueError
        raw = orjson.loads(manifest_bytes)
        selected = sum(count for _, count in items)
        gold_shards = _verified_shards(manifest, raw["shards"]["gold"], "gold", selected)
        gold: dict[str, GoldRecord] = {}
        for _, record in _records(gold_shards):
            if record is None:
                raise ValueError
            answer = GoldRecord.model_validate(record)
            if answer.item_id in gold:
                raise ValueError
            gold[answer.item_id] = answer
        seen: set[str] = set()
        snapshot: list[tuple[int, dict[str, Any]]] = []
        for ordinal, record in _records(items):
            if record is None or not isinstance(record.get("item_id"), str):
                raise ValueError
            item_id = record["item_id"]
            if item_id in seen or item_id not in gold:
                raise ValueError
            seen.add(item_id)
            if record.get("primitive") != gold[item_id].answer.kind:
                raise ValueError
            snapshot.append((ordinal, record))
        if len(seen) != selected or len(gold) != selected:
            raise ValueError
        # Reject changed shards before using this in-memory execution snapshot.
        _verified_shards(manifest, raw["shards"]["items"], "items", selected)
        return gold, snapshot
    except (OSError, EOFError, ValueError, TypeError, KeyError, ValidationError,
            orjson.JSONDecodeError, BatchFailure):
        raise BatchFailure("gold_join_invalid") from None


def _comparison(item: BenchmarkItem, gold: GoldRecord, triage: ReviewTriage) -> str:
    """Compare grounded API hints locally; agreement does not establish correctness."""
    if isinstance(item.criteria, ChoiceCriteria) and isinstance(gold.answer, ChoiceGold):
        proposed = triage.proposed_option_id
        if proposed is None:
            return "comparison_unavailable"
        return "match" if proposed in {gold.answer.option_id, *gold.answer.acceptable_option_ids} else "mismatch"
    if isinstance(item.criteria, NoulCriteria) and isinstance(gold.answer, NoulGold):
        proposed = triage.proposed_noul_label
        if proposed is None or gold.answer.label is None:
            return "comparison_unavailable"
        return "match" if proposed is gold.answer.label else "mismatch"
    if isinstance(item.criteria, ScoreCriteria) and isinstance(gold.answer, ScoreGold):
        proposed = triage.proposed_score_value
        if proposed is None:
            return "comparison_unavailable"
        return "match" if abs(proposed - gold.answer.value) <= gold.answer.tolerance else "mismatch"
    return "comparison_unavailable"


def _provider_reason(exc: ProviderError) -> str:
    if exc.error_code == "review.input_unsafe":
        return "input_unsafe"
    if exc.error_code == "review.invalid_response":
        return "response_invalid"
    if exc.status_code is not None:
        return "http_failure"
    if exc.error_code == "review.cache_unsafe":
        return "internal_failure"
    # Never print or persist ProviderError messages/codes or HTTP response bodies.
    return "provider_failure"


def _usage(envelope: Any) -> tuple[int | None, int | None, float | None]:
    """Use only provider-reported usage and price; never estimate or infer cost."""
    if not isinstance(envelope, dict) or not isinstance(envelope.get("usage"), dict):
        return None, None, None
    usage = envelope["usage"]
    def tokens(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    prompt = tokens(usage.get("prompt_tokens"))
    completion = tokens(usage.get("completion_tokens"))
    cost = usage.get("cost")
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        cost = None
    return prompt, completion, cost


class _Ledger:
    def __init__(self, directory: Path, manifest_hash: str, source: str = "release") -> None:
        self.directory = directory
        self.manifest_hash = manifest_hash
        self.source = source
        self.conn: sqlite3.Connection | None = None
        self.fd: int | None = None
        self.secret: bytes = b""

    def __enter__(self) -> _Ledger:
        try:
            if self.directory.is_symlink():
                raise OSError
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = self.directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise OSError
            path = self.directory / "decisions.sqlite3"
            self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            info = os.fstat(self.fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
                info.st_mode & 0o077 or info.st_nlink != 1 or
                os.stat(path, follow_symlinks=False).st_ino != info.st_ino):
                raise OSError
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.conn = sqlite3.connect(str(path), timeout=30)
            self.conn.execute("PRAGMA journal_mode=DELETE")
            self.conn.execute("PRAGMA synchronous=FULL")
            self.conn.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self.conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
                item_hash TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE,
                request_hash TEXT NOT NULL, status TEXT NOT NULL, reason TEXT NOT NULL,
                disposition TEXT, issue TEXT, prompt_tokens INTEGER,
                completion_tokens INTEGER, reported_cost REAL,
                comparison TEXT CHECK (comparison IN ('match','mismatch','comparison_unavailable')),
                source_family TEXT, organ TEXT, task_type TEXT, primitive TEXT,
                proposal_downgraded INTEGER NOT NULL DEFAULT 0,
                invalid_response_category TEXT)""")
            # Older ledgers cannot establish that a completed review compared gold.
            # Refuse them rather than silently presenting old 'done' rows as audited.
            columns = {row[1] for row in self.conn.execute("PRAGMA table_info(decisions)")}
            if not {"comparison", "source_family", "organ", "task_type", "primitive", "proposal_downgraded"} <= columns:
                raise BatchFailure("ledger_mismatch")
            existing = dict(self.conn.execute("SELECT name, value FROM meta"))
            if existing:
                if (existing.get("manifest") != self.manifest_hash or
                    existing.get("source", "release") != self.source or
                    existing.get("triage_policy") != _TRIAGE_POLICY or
                    not re.fullmatch(r"[a-f0-9]{64}", existing.get("secret", ""))):
                    raise BatchFailure("ledger_mismatch")
                self.secret = bytes.fromhex(existing["secret"])
            # Add only a nullable, future-facing classification after validating
            # the policy binding; never infer historical failure categories.
            if "invalid_response_category" not in columns:
                self.conn.execute("ALTER TABLE decisions ADD COLUMN invalid_response_category TEXT")
            if not existing:
                self.secret = os.urandom(32)
                with self.conn:
                    self.conn.executemany("INSERT INTO meta VALUES (?, ?)",
                                          (("manifest", self.manifest_hash), ("source", self.source),
                                           ("triage_policy", _TRIAGE_POLICY), ("secret", self.secret.hex())))
            return self
        except (OSError, sqlite3.Error):
            self.__exit__(None, None, None)
            raise BatchFailure("ledger_unsafe") from None
        except BatchFailure:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: object, *_: object) -> None:
        if self.conn is not None:
            try:
                # A dry-run chunk not yet committed must never survive a failed
                # validation, interruption, or failed summary.
                if self.conn.in_transaction:
                    self.conn.rollback()
            finally:
                self.conn.close()
                self.conn = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def key(self, item_id: Any, ordinal: int) -> str:
        # Fallback for malformed/missing IDs remains stable without storing raw input.
        value = item_id if isinstance(item_id, str) and item_id else f"invalid-position:{ordinal}"
        return hmac.new(self.secret, value.encode("utf-8"), hashlib.sha256).hexdigest()

    def get(self, key: str) -> tuple[Any, ...] | None:
        assert self.conn is not None
        return self.conn.execute("SELECT ordinal, request_hash, status FROM decisions WHERE item_hash=?", (key,)).fetchone()

    def put(self, key: str, ordinal: int, digest: str, status: str, reason: str,
            disposition: str | None = None, issue: str | None = None,
            usage: tuple[int | None, int | None, float | None] = (None, None, None),
            comparison: str | None = None, cell: tuple[str, str, str, str] | None = None,
            *, proposal_downgraded: bool = False, invalid_response_category: str | None = None,
            durable: bool = True) -> None:
        assert self.conn is not None
        if (reason not in _REASONS or (comparison is not None and comparison not in _COMPARISONS) or
            (invalid_response_category is not None and
             (status != "failed" or reason != "response_invalid" or
              invalid_response_category not in INVALID_RESPONSE_CATEGORIES))):
            raise BatchFailure("ledger_unsafe")
        source, organ, task, primitive = cell if cell is not None else (None, None, None, None)
        try:
            self.conn.execute("""INSERT INTO decisions (
                item_hash, ordinal, request_hash, status, reason, disposition, issue,
                prompt_tokens, completion_tokens, reported_cost, comparison,
                source_family, organ, task_type, primitive, proposal_downgraded,
                invalid_response_category) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_hash) DO UPDATE SET request_hash=excluded.request_hash,
                status=excluded.status, reason=excluded.reason, disposition=excluded.disposition,
                issue=excluded.issue, prompt_tokens=excluded.prompt_tokens,
                completion_tokens=excluded.completion_tokens, reported_cost=excluded.reported_cost,
                comparison=excluded.comparison, source_family=excluded.source_family,
                organ=excluded.organ, task_type=excluded.task_type, primitive=excluded.primitive,
                proposal_downgraded=excluded.proposal_downgraded,
                invalid_response_category=excluded.invalid_response_category""",
                (key, ordinal, digest, status, reason, disposition, issue, *usage,
                 comparison, source, organ, task, primitive, int(proposal_downgraded),
                 invalid_response_category))
            if durable:
                self.conn.commit()
        except sqlite3.Error:
            self.conn.rollback()
            raise BatchFailure("ledger_unsafe") from None

    def commit_dry_run(self) -> None:
        assert self.conn is not None
        try:
            if self.conn.in_transaction:
                self.conn.commit()
        except sqlite3.Error:
            self.conn.rollback()
            raise BatchFailure("ledger_unsafe") from None

    def bind_execution(self, base_url: str, model: str) -> None:
        assert self.conn is not None
        identity = hashlib.sha256(orjson.dumps([base_url, model])).hexdigest()
        row = self.conn.execute("SELECT value FROM meta WHERE name='execution'").fetchone()
        if row is not None and row[0] != identity:
            raise BatchFailure("ledger_mismatch")
        if row is None:
            with self.conn:
                self.conn.execute("INSERT INTO meta VALUES ('execution', ?)", (identity,))

    def summary(self, selected: int, mode: str) -> dict[str, Any]:
        assert self.conn is not None
        statuses = dict(self.conn.execute("SELECT status, COUNT(*) FROM decisions WHERE ordinal<=? GROUP BY status", (selected,)))
        dispositions = dict(self.conn.execute("SELECT disposition, COUNT(*) FROM decisions WHERE ordinal<=? AND status='done' GROUP BY disposition", (selected,)))
        issues = dict(self.conn.execute("SELECT issue, COUNT(*) FROM decisions WHERE ordinal<=? AND status='done' GROUP BY issue", (selected,)))
        reasons = dict(self.conn.execute("SELECT reason, COUNT(*) FROM decisions WHERE ordinal<=? AND status='failed' GROUP BY reason", (selected,)))
        categories = dict(self.conn.execute("""SELECT invalid_response_category, COUNT(*) FROM decisions
            WHERE ordinal<=? AND status='failed' AND reason='response_invalid'
            AND invalid_response_category IS NOT NULL GROUP BY invalid_response_category""", (selected,)))
        if not set(categories) <= INVALID_RESPONSE_CATEGORIES:
            raise BatchFailure("ledger_unsafe")
        unclassified = reasons.get("response_invalid", 0) - sum(categories.values())
        comparisons = dict(self.conn.execute("""SELECT comparison, COUNT(*) FROM decisions
            WHERE ordinal<=? AND status='done' GROUP BY comparison""", (selected,)))
        cells = [{"source_family": source, "organ": organ, "task_type": task,
                  "primitive": primitive, "comparison": comparison, "count": count}
                 for source, organ, task, primitive, comparison, count in self.conn.execute("""
                    SELECT source_family, organ, task_type, primitive, comparison, COUNT(*)
                    FROM decisions WHERE ordinal<=? AND status='done'
                    GROUP BY source_family, organ, task_type, primitive, comparison
                    ORDER BY source_family, organ, task_type, primitive, comparison""", (selected,))]
        values = self.conn.execute("""SELECT COUNT(*), SUM(prompt_tokens), SUM(completion_tokens),
            SUM(reported_cost), COUNT(prompt_tokens), COUNT(completion_tokens), COUNT(reported_cost),
            COUNT(CASE WHEN prompt_tokens IS NOT NULL AND completion_tokens IS NOT NULL THEN 1 END)
            FROM decisions WHERE ordinal<=? AND status='done'""", (selected,)).fetchone()
        done, prompt, completion, cost, known_p, known_c, known_cost, known_both = values
        downgraded = self.conn.execute("""SELECT COUNT(*) FROM decisions
            WHERE ordinal<=? AND status='done' AND proposal_downgraded=1""", (selected,)).fetchone()[0]
        uncertain = issues.get("ambiguity", 0)
        return {"mode": mode, "selected": selected,
                "triage_policy": _TRIAGE_POLICY,
                "invalid_response_reason_version": _INVALID_REASON_VERSION,
                "invalid_response_categories": {**{category: categories.get(category, 0)
                                                    for category in sorted(INVALID_RESPONSE_CATEGORIES)},
                                                "unclassified": unclassified},
                "obvious_error_screen": {"not_flagged": dispositions.get("no_issue", 0),
                                         "uncertain_not_obviously_wrong": uncertain,
                                         "passed_obvious_error_screen": dispositions.get("no_issue", 0) + uncertain,
                                         "flagged_for_review": dispositions.get("needs_review", 0) - uncertain,
                                         "flagged": dispositions.get("needs_review", 0),
                                         "proposal_downgraded": downgraded,
                                         "response_invalid": reasons.get("response_invalid", 0)},
                ("candidate_assembly_sha256" if self.source == "candidate" else "release_manifest_sha256"): self.manifest_hash,
                "status": statuses, "disposition": dispositions, "issue": issues,
                "comparison": comparisons, "cells": cells,
                "triage_confidence": "not_provided", "reviewed_items": 0,
                "review_status": "triage_only_no_gold_promotion", "failure_reasons": reasons,
                "usage": {"prompt_tokens": prompt if known_p == done and done else "unknown",
                          "completion_tokens": completion if known_c == done and done else "unknown",
                          "reported_cost": cost if known_cost == done and done else "unknown",
                          "currency": "unknown", "priced_items": known_cost,
                          "token_reported_items": known_both}}


def run_batch(*, manifest: str | Path | None = None, candidate_assembly: str | Path | None = None,
              ledger_dir: str | Path, execute: bool = False,
              base_url: str | None = None, model: str | None = None, limit: int | None = None,
              sample_ordinals: frozenset[int] | None = None,
              delay_seconds: float = 0.25, transport: Callable[..., dict[str, Any]] = post_json,
              sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Review manifest-selected items sequentially; compare gold only locally.

    ``transport``/``sleep`` are injectable for offline synthetic tests only. A
    pending request is NOT retried automatically after an interrupted run: its
    outcome is ambiguous and requires manual reconciliation.
    """
    if (manifest is None) == (candidate_assembly is None):
        raise BatchFailure("configuration_invalid")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise BatchFailure("configuration_invalid")
    if sample_ordinals is not None and (
        not isinstance(sample_ordinals, frozenset) or not sample_ordinals or
        any(type(ordinal) is not int or ordinal < 1 for ordinal in sample_ordinals) or
        (limit is not None and max(sample_ordinals) > limit)
    ):
        raise BatchFailure("configuration_invalid")
    if not isinstance(delay_seconds, (int, float)) or not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise BatchFailure("configuration_invalid")
    if execute:
        if not base_url or not _endpoint(base_url) or not model or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", model):
            raise BatchFailure("configuration_invalid")
        if not os.environ.get("OPENAI_API_KEY"):
            raise BatchFailure("key_missing")
    if candidate_assembly is not None:
        location = Path(candidate_assembly)
        candidate_path = location / "assembly_manifest.json" if location.is_dir() else location
        digest, binding, snapshot, gold_by_id = _candidate(candidate_path)
        expected = len(snapshot)
        source = "candidate"
        records = iter(snapshot)
    else:
        manifest_path = Path(manifest)  # type: ignore[arg-type]
        digest, shards = _manifest(manifest_path)
        expected = sum(count for _, count in shards)
        # Gold is strictly local and kept in memory; fail before transport on any
        # corrupted, missing, duplicated, or mismatched item/gold mapping.
        gold_by_id, snapshot = _gold_join(manifest_path, digest, shards)
        source = "release"
        binding = digest
        records = iter(snapshot)
    selected = min(expected, limit) if limit is not None else expected
    if sample_ordinals is not None and max(sample_ordinals) > selected:
        raise BatchFailure("configuration_invalid")
    # Reviewer is used for both real and dry-run outbound payload construction;
    # its cache is disabled so no response text is persisted and usage is visible.
    reviewer = SemanticReviewer(base_url=base_url if execute else "https://offline.invalid/v1",
                                       model=model if execute else "offline-review",
                                       api_key_env="OPENAI_API_KEY", retry=RetryPolicy(max_attempts=1),
                                       transport=transport)
    with _Ledger(Path(ledger_dir), binding, source) as ledger:
        if execute:
            ledger.bind_execution(base_url or "", model or "")
        dry_run_uncommitted = 0
        for ordinal, raw in records:
            if ordinal > selected:
                break
            if sample_ordinals is not None and ordinal not in sample_ordinals:
                continue
            key = ledger.key(raw.get("item_id") if raw else None, ordinal)
            item: BenchmarkItem | None = None
            payload: dict[str, Any] | None = None
            reason = "ok"
            try:
                if raw is None:
                    raise ValueError
                item = BenchmarkItem.model_validate(raw)
                payload = reviewer.request_payload(item, source_family=item.metadata.source_family.value)
            except (ValidationError, ValueError, TypeError):
                reason = "input_invalid"
            except ProviderError:
                reason = "input_unsafe"
            request_hash = hashlib.sha256(orjson.dumps({"messages": payload["messages"], "response_format": payload["response_format"]}) if payload is not None else b"invalid").hexdigest()
            previous = ledger.get(key)
            if previous is not None and (previous[0] != ordinal or
                (previous[2] in ("done", "pending") and previous[1] != request_hash)):
                raise BatchFailure("ledger_mismatch")
            if previous is not None and previous[2] == "pending":
                # A previous transport outcome is ambiguous; do not retry or
                # replace its decision during validation or execution.
                continue
            if not execute:
                # Dry-run always revalidates even when a prior execution is complete.
                if previous is None or previous[2] != "done":
                    ledger.put(key, ordinal, request_hash, "validated" if reason == "ok" else "failed", reason,
                               durable=False)
                    dry_run_uncommitted += 1
                    if dry_run_uncommitted >= _DRY_RUN_COMMIT_ROWS:
                        ledger.commit_dry_run()
                        dry_run_uncommitted = 0
                continue
            if previous is not None and previous[2] in ("done", "pending", "failed"):
                continue
            if reason != "ok" or item is None or payload is None:
                ledger.put(key, ordinal, request_hash, "failed", reason)
                continue
            cell = (item.metadata.source_family.value, item.organ.value,
                    item.task_type.value, item.primitive.value)
            # Durable mark BEFORE transport: an interruption cannot silently resend.
            ledger.put(key, ordinal, request_hash, "pending", "ok", cell=cell)
            reported: tuple[int | None, int | None, float | None] = (None, None, None)
            def capture(url: str, outgoing: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
                nonlocal reported
                response = transport(url, outgoing, **kwargs)
                reported = _usage(response)
                return response
            reviewer.transport = capture
            try:
                triage = reviewer.review(item, source_family=item.metadata.source_family.value)
            except ProviderError as exc:
                ledger.put(key, ordinal, request_hash, "failed", _provider_reason(exc), usage=reported, cell=cell,
                           invalid_response_category=exc.category if isinstance(exc, InvalidReviewResponse) else None)
            except Exception:
                ledger.put(key, ordinal, request_hash, "failed", "internal_failure", usage=reported, cell=cell)
            else:
                comparison = _comparison(item, gold_by_id[item.item_id], triage)
                ledger.put(key, ordinal, request_hash, "done", "ok", triage.disposition, triage.issue,
                           reported, comparison=comparison, cell=cell,
                           proposal_downgraded=triage.proposal_downgraded)
            if ordinal < selected:
                sleep(delay_seconds)
        if not execute:
            ledger.commit_dry_run()
        summary = ledger.summary(selected, "execute" if execute else "dry_run")
        if source == "candidate":
            summary["candidate_assembly_sha256"] = digest
            summary["candidate_triplet_binding_sha256"] = binding
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline-first restricted review triage")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", help="Restricted release_manifest.json (existing mode)")
    inputs.add_argument("--candidate-assembly", help="Restricted v2 assembly directory or assembly_manifest.json")
    parser.add_argument("--ledger-dir", required=True, help="New or existing private 0700 directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Explicitly enable API requests")
    mode.add_argument("--dry-run", action="store_true", help="Validate outbound locally (default)")
    parser.add_argument("--limit", type=int, help="Process first N items (pilot)")
    parser.add_argument("--sample-ordinals", help="Comma-separated assembly positions to review; omitted positions remain untouched")
    parser.add_argument("--base-url", help="HTTPS provider /v1 base URL; required for --execute")
    parser.add_argument("--model", help="Provider model; required for --execute")
    parser.add_argument("--delay-seconds", type=float, default=0.25)
    options = parser.parse_args(argv)
    try:
        sample_ordinals = None
        if options.sample_ordinals is not None:
            parts = options.sample_ordinals.split(",")
            if not parts or any(not re.fullmatch(r"[1-9][0-9]*", part) for part in parts):
                raise BatchFailure("configuration_invalid")
            sample_ordinals = frozenset(map(int, parts))
            if len(parts) != len(sample_ordinals):
                raise BatchFailure("configuration_invalid")
        result = run_batch(manifest=options.manifest, candidate_assembly=options.candidate_assembly,
                           ledger_dir=options.ledger_dir,
                           execute=options.execute, base_url=options.base_url,
                           model=options.model, limit=options.limit, sample_ordinals=sample_ordinals,
                           delay_seconds=options.delay_seconds)
    except BatchFailure as exc:
        print(orjson.dumps({"error": str(exc)}).decode(), file=sys.stderr)
        return 2
    except Exception:
        # Do not expose paths, IDs, record content, provider exceptions or tracebacks.
        print('{"error":"internal_failure"}', file=sys.stderr)
        return 2
    print(orjson.dumps(result, option=orjson.OPT_SORT_KEYS).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
