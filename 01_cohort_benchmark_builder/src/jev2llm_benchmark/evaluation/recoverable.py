"""Authorized, answer-only Jev receipts with offline, versioned reparsing.

No live call is made by preparation, status, reparsing, or scoring. The execute
command requires TYPESAFE_API_KEY in the environment and never retries a recorded
attempt, including a crash-ambiguous pending attempt. Input data stays in its
original private sample, not in the ledger or reports.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time
from typing import Any
import urllib.request

from .. import _json_compat as orjson

from ..privacy import scan_record, scan_text
from ..providers.http import ProviderError, RetryPolicy, post_json
from ..providers.typesafe import (
    EXACT_NORMALIZATION, PARSER_VERSION, RECEIPT_VERSION, SCORE_NORMALIZATION,
    TypeSafeJevAdapter, parse_typesafe_receipt, project_typesafe_receipt, safe_typesafe_model,
)
from ..review.semantic import _EMBEDDED_IDENTIFIER, _FORBIDDEN_OUTBOUND, _MAX_PAYLOAD_BYTES, _MIMIC_DATE
from ..schemas import BenchmarkItem, GoldRecord

POLICY = "authorized-jev-recoverability-v1"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
FROZEN500_MANIFEST = Path(__file__).resolve().parents[3] / "runs/jev-research-500-20260926/sample_manifest.json"
FROZEN500_SHA256 = "d47cf3eab40965bb9311fb412ddf2c3204052de125e1acb2c03b145bc6a01484"
HEX = re.compile(r"[a-f0-9]{64}\Z")
MAX_INPUT_BYTES = 256 * 1024 * 1024
MAX_REPORT_BYTES = 16 * 1024 * 1024
ERROR_CODES = frozenset({
    "configuration_invalid", "unsafe_path", "input_invalid", "manifest_binding_mismatch",
    "input_binding_mismatch", "request_binding_mismatch", "ledger_binding_mismatch",
    "unsafe_payload", "ledger_locked", "ledger_missing", "ledger_already_exists",
    "credential_missing", "credential_invalid", "http_failure", "transport_unknown",
    "response_decode_failure", "response_invalid", "response_model_mismatch", "receipt_invalid",
    "score_expectation_mismatch", "typed_response_validation", "internal_failure",
    "report_invalid", "report_publication_failed", "parse_version_missing", "gold_join_mismatch",
})


class RecoverableError(RuntimeError):
    """Only a predefined error constant; never input/provider/credential text."""
    def __init__(self, code: str):
        super().__init__(code if code in ERROR_CODES else "internal_failure")


def _require(condition: Any, code: str = "input_invalid") -> None:
    if not condition:
        raise RecoverableError(code)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: Any) -> bytes:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def _ancestors(path: Path) -> None:
    """Reject symlinks in *every* existing path component, not just the leaf."""
    _require(path.is_absolute() and ".." not in path.parts, "unsafe_path")
    for candidate in reversed((path, *path.parents)):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            continue
        _require(not stat.S_ISLNK(info.st_mode), "unsafe_path")


def _private_dir(path: Path, *, create: bool = False) -> None:
    _ancestors(path)
    if create:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
    info = path.lstat()
    _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
             and stat.S_IMODE(info.st_mode) == 0o700, "unsafe_path")


def _file_info(info: os.stat_result) -> None:
    _require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid()
             and info.st_nlink == 1 and stat.S_IMODE(info.st_mode) == 0o600, "unsafe_path")


def _private_bytes(path: Path, *, max_bytes: int = MAX_INPUT_BYTES) -> bytes:
    _ancestors(path)
    _private_dir(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        _file_info(info)
        _require(info.st_size <= max_bytes, "input_invalid")
        _require((info.st_dev, info.st_ino) == (path.lstat().st_dev, path.lstat().st_ino), "unsafe_path")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(max_bytes + 1)
        _require(len(raw) <= max_bytes, "input_invalid")
        return raw
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class RunConfig:
    sample_manifest: Path
    manifest_sha256: str
    run_directory: Path
    model: str = MODEL
    # Only preparation may use this to freeze a research manifest without hashes.
    # Execute always verifies against the stored exact request hashes.
    freeze_generated_requests: bool = False
    timeout: float = 90.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "sample_manifest", Path(self.sample_manifest).absolute())
        object.__setattr__(self, "run_directory", Path(self.run_directory).absolute())
        _require(isinstance(self.manifest_sha256, str) and HEX.fullmatch(self.manifest_sha256)
                 and safe_typesafe_model(self.model), "configuration_invalid")
        _require(type(self.freeze_generated_requests) is bool, "configuration_invalid")
        _require(type(self.timeout) in (int, float) and math.isfinite(self.timeout)
                 and 0 < self.timeout <= 600, "configuration_invalid")
        sample_directory = self.sample_manifest.parent
        _require(self.run_directory != sample_directory and sample_directory not in self.run_directory.parents,
                 "configuration_invalid")

    @property
    def ledger_path(self) -> Path:
        return self.run_directory / "receipts.sqlite3"


@dataclass
class Snapshot:
    items: list[BenchmarkItem]
    payloads: list[dict[str, Any]]
    hashes: list[str]
    input_hashes: list[str]
    binding: dict[str, Any]
    gold_path: Path


def check_payload(payload: Mapping[str, Any], item: BenchmarkItem, model: str) -> None:
    """Reuse restricted outbound checks without weakening any formal release gate."""
    text = orjson.dumps(payload).decode()
    source = item.metadata.source_family.value
    _require(set(payload) == {"state", "model", "questions"} and payload["model"] == model
             and set(payload["questions"]) == {"answer"}, "unsafe_payload")
    _require(len(text.encode()) <= _MAX_PAYLOAD_BYTES
             and not _EMBEDDED_IDENTIFIER.search(text) and not _FORBIDDEN_OUTBOUND.search(text), "unsafe_payload")
    findings = scan_record(payload) + scan_text(text)
    _require(not [finding for finding in findings if not (source == "pmc_patients" and finding.code == "date")],
             "unsafe_payload")
    _require(source != "mimic" or not _MIMIC_DATE.search(text), "unsafe_payload")
    _require(all(value not in text for value in (item.item_id, item.metadata.provenance_ref, item.metadata.cluster_id)),
             "unsafe_payload")


def _decompress_lines(raw: bytes, path: Path) -> list[bytes]:
    import io
    if path.name.endswith(".gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            raw = stream.read(MAX_INPUT_BYTES + 1)
    _require(len(raw) <= MAX_INPUT_BYTES, "input_invalid")
    lines = raw.splitlines()
    _require(lines and all(lines), "input_invalid")
    return lines


def load_sample(config: RunConfig, *, allow_generated: bool = False) -> Snapshot:
    """Read only items, never gold/keys; require the exact pinned manifest bytes.

    Supports the frozen500 sample contract and explicitly pinned research candidates
    with outputs.items/gold, selected_item_ids_sha256 and sample_count or
    coverage.selected_count. There is no candidate auto-discovery or gate bypass.
    """
    try:
        _private_dir(config.sample_manifest.parent)
        raw = _private_bytes(config.sample_manifest)
        _require(_sha(raw) == config.manifest_sha256, "manifest_binding_mismatch")
        manifest = orjson.loads(raw)
        _require(isinstance(manifest, dict) and manifest.get("research_only") is True
                 and manifest.get("release_ready") is False, "input_invalid")
        _require(manifest.get("model", config.model) == config.model, "request_binding_mismatch")
        outputs = manifest.get("outputs")
        _require(isinstance(outputs, dict), "input_invalid")
        paths: dict[str, Path] = {}
        for role in ("items", "gold"):
            entry = outputs.get(role)
            _require(isinstance(entry, dict) and isinstance(entry.get("filename"), str)
                     and entry["filename"] in {f"{role}.jsonl", f"{role}.jsonl.gz"}
                     and isinstance(entry.get("sha256"), str) and HEX.fullmatch(entry["sha256"]), "input_invalid")
            paths[role] = config.sample_manifest.parent / entry["filename"]
        data = _private_bytes(paths["items"])
        _require(_sha(data) == outputs["items"]["sha256"], "input_binding_mismatch")
        lines = _decompress_lines(data, paths["items"])
        items = [BenchmarkItem.model_validate_json(line) for line in lines]
        count = manifest.get("sample_count", manifest.get("coverage", {}).get("selected_count"))
        ids = [item.item_id for item in items]
        _require(type(count) is int and count == len(items) == len(set(ids)) and count > 0, "input_invalid")
        _require(_sha("\n".join(sorted(ids)).encode()) == manifest.get("selected_item_ids_sha256"), "input_binding_mismatch")
        adapter = TypeSafeJevAdapter(model=config.model, mock=True)
        payloads = [adapter.request_payload(item) for item in items]
        for item, payload in zip(items, payloads):
            check_payload(payload, item, config.model)
        hashes = [_sha(orjson.dumps(payload)) for payload in payloads]
        pinned = manifest.get("request_sha256")
        if pinned is not None:
            _require(isinstance(pinned, list) and pinned == hashes, "request_binding_mismatch")
            mode = "manifest-exact-v1"
        else:
            _require(allow_generated, "request_binding_mismatch")
            mode = "prepare-frozen-exact-v1"
        binding = {
            "policy": POLICY, "manifest_sha256": config.manifest_sha256,
            "items_sha256": outputs["items"]["sha256"], "gold_sha256": outputs["gold"]["sha256"],
            "model": config.model, "endpoint": ENDPOINT, "endpoint_sha256": _sha(ENDPOINT.encode()),
            "selected_count": count, "request_hash_mode": mode,
            "request_hashes_sha256": _sha(_json(hashes)), "receipt_version": RECEIPT_VERSION,
        }
        _require(_private_bytes(config.sample_manifest) == raw and _private_bytes(paths["items"]) == data,
                 "input_binding_mismatch")
        return Snapshot(items, payloads, hashes, [_sha(line) for line in lines], binding, paths["gold"])
    except RecoverableError:
        raise
    except Exception:
        raise RecoverableError("input_invalid") from None


_SCHEMA = """
CREATE TABLE meta (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE requests (ordinal INTEGER PRIMARY KEY, request_sha256 TEXT NOT NULL, input_sha256 TEXT NOT NULL);
CREATE TABLE attempts (ordinal INTEGER PRIMARY KEY REFERENCES requests(ordinal), request_sha256 TEXT NOT NULL);
CREATE TABLE receipts (
 ordinal INTEGER PRIMARY KEY REFERENCES attempts(ordinal), receipt_json TEXT,
 receipt_sha256 TEXT NOT NULL, transport_error TEXT, http_status INTEGER, elapsed_ms INTEGER NOT NULL);
CREATE TABLE parse_versions (
 version INTEGER PRIMARY KEY, parser_version TEXT NOT NULL, normalization_version TEXT NOT NULL,
 snapshot_sha256 TEXT NOT NULL, outcomes_sha256 TEXT NOT NULL);
CREATE TABLE parse_outcomes (
 version INTEGER NOT NULL REFERENCES parse_versions(version), ordinal INTEGER NOT NULL REFERENCES receipts(ordinal),
 status TEXT NOT NULL CHECK(status IN ('done','failed')), response_json TEXT, error_code TEXT,
 normalization_version TEXT, PRIMARY KEY(version,ordinal));
"""


def _immutable_triggers(db: sqlite3.Connection) -> None:
    for table in ("meta", "requests", "attempts", "receipts", "parse_versions", "parse_outcomes"):
        for operation in ("UPDATE", "DELETE"):
            db.execute(f"CREATE TRIGGER immutable_{table}_{operation.lower()} BEFORE {operation} ON {table} "
                       "BEGIN SELECT RAISE(ABORT, 'immutable_record'); END")


@contextmanager
def ledger(config: RunConfig, *, create: bool = False, readonly: bool = False):
    """Owner-only ledger, process lock, DELETE journal and synchronous FULL commits."""
    directory, path = config.run_directory, config.ledger_path
    _private_dir(directory, create=create)
    _ancestors(path)
    if create:
        _require(not path.exists(), "ledger_already_exists")
    else:
        _require(path.exists(), "ledger_missing")
    for suffix in ("-journal", "-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            _ancestors(sidecar)
            _file_info(sidecar.lstat())
    flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL) if create else (os.O_RDONLY if readonly else os.O_RDWR)
    fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        _file_info(info)
        _require((info.st_dev, info.st_ino) == (path.lstat().st_dev, path.lstat().st_ino), "unsafe_path")
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if readonly else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RecoverableError("ledger_locked") from None
        uri = path.as_uri() + ("?mode=ro" if readonly else "?mode=rw")
        db = sqlite3.connect(uri, uri=True)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            if not readonly:
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA fullfsync=ON")
                _require(db.execute("PRAGMA synchronous").fetchone()[0] == 2, "ledger_binding_mismatch")
            if create:
                db.executescript(_SCHEMA)
                _immutable_triggers(db)
                db.commit()
                os.fsync(fd)
                _fsync_dir(directory)
            _require((info.st_dev, info.st_ino) == (path.lstat().st_dev, path.lstat().st_ino), "unsafe_path")
            yield db
        finally:
            db.close()
    finally:
        os.close(fd)


def _binding(db: sqlite3.Connection) -> dict[str, Any]:
    try:
        values = dict(db.execute("SELECT name,value FROM meta"))
        _require(set(values) == {"binding", "binding_sha256"}, "ledger_binding_mismatch")
        _require(_sha(values["binding"].encode()) == values["binding_sha256"], "ledger_binding_mismatch")
        return orjson.loads(values["binding"])
    except RecoverableError:
        raise
    except Exception:
        raise RecoverableError("ledger_binding_mismatch") from None


def _verify(db: sqlite3.Connection, snapshot: Snapshot) -> None:
    _require(_binding(db) == snapshot.binding, "ledger_binding_mismatch")
    expected = [(index + 1, request, source) for index, (request, source) in enumerate(zip(snapshot.hashes, snapshot.input_hashes))]
    _require(db.execute("SELECT ordinal,request_sha256,input_sha256 FROM requests ORDER BY ordinal").fetchall() == expected,
             "ledger_binding_mismatch")
    attempts = db.execute("SELECT ordinal,request_sha256 FROM attempts ORDER BY ordinal").fetchall()
    _require(all(type(ordinal) is int and 1 <= ordinal <= len(snapshot.hashes) and digest == snapshot.hashes[ordinal - 1]
                 for ordinal, digest in attempts), "ledger_binding_mismatch")
    _require(db.execute("PRAGMA foreign_key_check").fetchall() == [], "ledger_binding_mismatch")


def _load_for_ledger(config: RunConfig, db: sqlite3.Connection) -> Snapshot:
    frozen = _binding(db)
    # A missing manifest request list is allowed only when *already* explicitly frozen.
    snapshot = load_sample(config, allow_generated=frozen.get("request_hash_mode") == "prepare-frozen-exact-v1")
    _verify(db, snapshot)
    return snapshot


def prepare(config: RunConfig) -> dict[str, Any]:
    snapshot = load_sample(config, allow_generated=config.freeze_generated_requests)
    with ledger(config, create=True) as db:
        binding = _json(snapshot.binding)
        with db:
            db.executemany("INSERT INTO meta VALUES (?,?)", [("binding", binding.decode()), ("binding_sha256", _sha(binding))])
            db.executemany("INSERT INTO requests VALUES (?,?,?)",
                           [(index + 1, request, source) for index, (request, source) in enumerate(zip(snapshot.hashes, snapshot.input_hashes))])
        result = _summary(db, len(snapshot.items))
    _fsync_dir(config.run_directory)
    return {"mode": "prepare", "network_requests": 0, "binding_sha256": _sha(binding), **result}


def _receipt_rows(db: sqlite3.Connection) -> list[tuple[Any, ...]]:
    rows = db.execute("SELECT ordinal,receipt_json,receipt_sha256,transport_error,http_status,elapsed_ms FROM receipts ORDER BY ordinal").fetchall()
    for ordinal, text, digest, error, status, elapsed in rows:
        body = {"receipt": orjson.loads(text) if text is not None else None,
                "transport_error": error, "http_status": status, "elapsed_ms": elapsed}
        _require(_sha(_json(body)) == digest and (error is None or error in {"http_failure", "transport_unknown", "response_decode_failure"})
                 and (status is None or type(status) is int and 100 <= status <= 599)
                 and type(elapsed) is int and elapsed >= 0, "ledger_binding_mismatch")
    return rows


def _snapshot_sha(db: sqlite3.Connection) -> str:
    return _sha(_json({"attempts": db.execute("SELECT ordinal,request_sha256 FROM attempts ORDER BY ordinal").fetchall(),
                       "receipts": [(row[0], row[2]) for row in _receipt_rows(db)]}))


def _summary(db: sqlite3.Connection, selected: int, *, parse_version: int | None = None) -> dict[str, Any]:
    receipts = {row[0]: row for row in _receipt_rows(db)}
    version = parse_version if parse_version is not None else db.execute("SELECT MAX(version) FROM parse_versions").fetchone()[0]
    parsed = dict(db.execute("SELECT ordinal,status FROM parse_outcomes WHERE version=?", (version,))) if version else {}
    counts: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    parse_failures = Counter(row[0] for row in db.execute(
        "SELECT error_code FROM parse_outcomes WHERE version=? AND status='failed'", (version,)))
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "items_with_usage": 0}
    for (ordinal,) in db.execute("SELECT ordinal FROM attempts ORDER BY ordinal"):
        receipt = receipts.get(ordinal)
        state = "pending" if receipt is None else ("failed" if receipt[3] is not None else parsed.get(ordinal, "received"))
        counts[state] += 1
        if receipt is not None:
            if receipt[3]:
                failures[receipt[3]] += 1
            if receipt[1] is not None:
                value = orjson.loads(receipt[1]).get("usage", {})
                accounted = False
                for name in ("input_tokens", "output_tokens", "cached_tokens"):
                    if name in value:
                        usage[name] += value[name]
                        accounted = True
                usage["items_with_usage"] += accounted
    return {"selected": selected, "attempted": sum(counts.values()), "unattempted": selected - sum(counts.values()),
            "status": dict(sorted(counts.items())), "transport_failures": dict(sorted(failures.items())),
            "parse_failures": dict(sorted(parse_failures.items())),
            "usage_all_attempts": usage, "parse_version": version}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _network_transport(url: str, payload: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
    _require(url == ENDPOINT, "configuration_invalid")
    # Do not use proxy environment variables or urllib's redirecting default opener.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return post_json(url, payload, opener=opener.open, **kwargs)


def _environment_key() -> str:
    value = os.environ.get("TYPESAFE_API_KEY")
    _require(bool(value), "credential_missing")
    _require(isinstance(value, str) and len(value) <= 4096 and all(33 <= ord(char) <= 126 for char in value),
             "credential_invalid")
    return value


def _store_receipt(db: sqlite3.Connection, ordinal: int, receipt: dict[str, Any] | None,
                   error: str | None, status: int | None, elapsed_ms: int) -> None:
    body = {"receipt": receipt, "transport_error": error, "http_status": status, "elapsed_ms": elapsed_ms}
    with db:
        db.execute("INSERT INTO receipts VALUES (?,?,?,?,?,?)",
                   (ordinal, _json(receipt).decode() if receipt is not None else None, _sha(_json(body)), error, status, elapsed_ms))


def _parse_all(db: sqlite3.Connection, snapshot: Snapshot) -> int:
    """Persist a fresh parse version transactionally. Receipts remain untouched."""
    source_digest = _snapshot_sha(db)
    outcomes = []
    for ordinal, text, _, transport_error, _, _ in _receipt_rows(db):
        response_json = normalization = None
        error = transport_error
        if error is None:
            try:
                response, normalization = parse_typesafe_receipt(snapshot.items[ordinal - 1], orjson.loads(text),
                                                                expected_model=snapshot.binding["model"])
                response_json = _json(response.model_dump(mode="json")).decode()
            except ProviderError as exc:
                error = exc.error_code if exc.error_code in ERROR_CODES else "response_invalid"
            except Exception:
                error = "internal_failure"
        outcomes.append((ordinal, "failed" if error else "done", response_json, error, normalization))
    version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM parse_versions").fetchone()[0]
    with db:
        db.execute("INSERT INTO parse_versions VALUES (?,?,?,?,?)",
                   (version, PARSER_VERSION, SCORE_NORMALIZATION, source_digest, _sha(_json(outcomes))))
        db.executemany("INSERT INTO parse_outcomes VALUES (?,?,?,?,?,?)", [(version, *row) for row in outcomes])
    return version


def execute(config: RunConfig, *, limit: int | None = None, transport: Callable[..., Any] | None = None,
            max_seconds: float = 480.0) -> dict[str, Any]:
    _require(limit is None or type(limit) is int and limit > 0, "configuration_invalid")
    _require(type(max_seconds) in (int, float) and math.isfinite(max_seconds) and max_seconds > 0, "configuration_invalid")
    new_attempts, stop_reason = 0, None
    transport = transport or _network_transport
    with ledger(config) as db:
        snapshot = _load_for_ledger(config, db)
        attempted = {row[0] for row in db.execute("SELECT ordinal FROM attempts")}
        key = None
        started_run = time.monotonic()
        consecutive_transport_failures = 0
        for index, (item, payload) in enumerate(zip(snapshot.items, snapshot.payloads)):
            ordinal = index + 1
            if ordinal in attempted:
                continue
            if (limit is not None and new_attempts >= limit) or time.monotonic() - started_run >= max_seconds:
                break
            # Keys are read only if a new authorized attempt will be made, never during reparse.
            if key is None:
                key = _environment_key()
            check_payload(payload, item, config.model)
            _require(_sha(orjson.dumps(payload)) == snapshot.hashes[index], "request_binding_mismatch")
            with db:
                db.execute("INSERT INTO attempts VALUES (?,?)", (ordinal, snapshot.hashes[index]))
            # The durable pending row above precedes the only transport invocation.
            new_attempts += 1
            started = time.monotonic()
            receipt = None
            error = status = None
            try:
                envelope = transport(ENDPOINT, payload, headers={"Authorization": "Bearer " + key},
                                     timeout=config.timeout, retry=RetryPolicy(max_attempts=1))
                receipt = project_typesafe_receipt(item, envelope)
            except ProviderError as exc:
                status = exc.status_code if type(exc.status_code) is int and 100 <= exc.status_code <= 599 else None
                error = "response_decode_failure" if exc.error_code == "response_decode_failure" else (
                    "http_failure" if status is not None else "transport_unknown")
            except Exception:
                error = "transport_unknown"
            # Do not parse in this block: a parse crash must not destroy received accounting.
            _store_receipt(db, ordinal, receipt, error, status, max(0, round((time.monotonic() - started) * 1000)))
            consecutive_transport_failures = consecutive_transport_failures + 1 if error else 0
            if status in (400, 401, 402, 403, 404, 422, 429, 529) or consecutive_transport_failures >= 3:
                stop_reason = "provider_check_required"
                break
        version = _parse_all(db, snapshot) if new_attempts else None
        result = _summary(db, len(snapshot.items))
    return {"mode": "execute", "new_attempts": new_attempts, "stop_reason": stop_reason,
            "created_parse_version": version, **result}


def reparse(config: RunConfig) -> dict[str, Any]:
    with ledger(config) as db:
        snapshot = _load_for_ledger(config, db)
        version = _parse_all(db, snapshot)
        result = _summary(db, len(snapshot.items))
    return {"mode": "reparse", "network_requests": 0, "created_parse_version": version, **result}


def status(config: RunConfig) -> dict[str, Any]:
    with ledger(config, readonly=True) as db:
        snapshot = _load_for_ledger(config, db)
        return {"mode": "status", "network_requests": 0, **_summary(db, len(snapshot.items))}


def publish_report_version(directory: Path, report: Mapping[str, Any], *, metadata: Mapping[str, Any] | None = None) -> Path:
    """Atomic directory publication; older versions and interrupted writes never overlap."""
    import tempfile
    directory = Path(directory).absolute()
    _private_dir(directory, create=True)
    # A separate flock serializes publishers; the private parent blocks outside replacement.
    lock_path = directory / ".publish.lock"
    _ancestors(lock_path)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    temporary = None
    try:
        _file_info(os.fstat(fd))
        fcntl.flock(fd, fcntl.LOCK_EX)
        value = {"report": dict(report), "metadata": dict(metadata or {})}
        def finite_json(child: Any) -> bool:
            if isinstance(child, Mapping):
                return all(isinstance(key, str) and finite_json(part) for key, part in child.items())
            if isinstance(child, (list, tuple)):
                return all(finite_json(part) for part in child)
            return child is None or type(child) in (bool, int, str) or type(child) is float and math.isfinite(child)
        _require(finite_json(value), "report_invalid")
        data = _json(value) + b"\n"
        _require(len(data) <= MAX_REPORT_BYTES, "report_invalid")
        versions = []
        for path in directory.iterdir():
            if path.name.startswith("version-"):
                _require(re.fullmatch(r"version-[0-9]{6}", path.name), "unsafe_path")
                _private_dir(path)
                versions.append(int(path.name.split("-")[1]))
        version = max(versions, default=0) + 1
        _require(version <= 999999, "report_invalid")
        target = directory / f"version-{version:06d}"
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory))
        report_path = temporary / "report.json"
        output = os.open(report_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(output, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _fsync_dir(temporary)
        _require(not target.exists() and not target.is_symlink(), "unsafe_path")
        os.rename(temporary, target)
        temporary = None
        _fsync_dir(directory)
        return target / "report.json"
    except RecoverableError:
        raise
    except Exception:
        raise RecoverableError("report_publication_failed") from None
    finally:
        if temporary is not None:
            (temporary / "report.json").unlink(missing_ok=True)
            temporary.rmdir()
        os.close(fd)


def score(config: RunConfig, *, parse_version: int | None = None,
          score_correctness: str | None = None, score_tolerance: float | None = None) -> dict[str, Any]:
    from .report import evaluate_records
    with ledger(config, readonly=True) as db:
        snapshot = _load_for_ledger(config, db)
        version = parse_version if parse_version is not None else db.execute("SELECT MAX(version) FROM parse_versions").fetchone()[0]
        _require(type(version) is int and version > 0, "parse_version_missing")
        meta = db.execute("SELECT parser_version,normalization_version,snapshot_sha256,outcomes_sha256 FROM parse_versions WHERE version=?",
                          (version,)).fetchone()
        _require(meta is not None, "parse_version_missing")
        # Never label an earlier partial snapshot as scoring all current receipts.
        _require(meta[2] == _snapshot_sha(db), "ledger_binding_mismatch")
        outcomes = db.execute("SELECT ordinal,status,response_json,error_code,normalization_version FROM parse_outcomes WHERE version=? ORDER BY ordinal",
                              (version,)).fetchall()
        _require(_sha(_json(outcomes)) == meta[3], "ledger_binding_mismatch")
        data = _private_bytes(snapshot.gold_path)
        _require(_sha(data) == snapshot.binding["gold_sha256"], "input_binding_mismatch")
        try:
            gold = [GoldRecord.model_validate_json(line) for line in _decompress_lines(data, snapshot.gold_path)]
        except Exception:
            raise RecoverableError("input_invalid") from None
        _require(len(gold) == len(snapshot.items) and all(item.item_id == answer.item_id and item.primitive.value == answer.answer.kind
                 for item, answer in zip(snapshot.items, gold)), "gold_join_mismatch")
        predictions = [{"item_id": snapshot.items[ordinal - 1].item_id, "response": orjson.loads(text)}
                       for ordinal, state, text, _, _ in outcomes if state == "done"]
        metrics = evaluate_records(snapshot.items, gold, predictions, score_correctness=score_correctness, score_tolerance=score_tolerance)
        metrics.pop("missing_prediction_ids", None)
        result = {"research_only": True, "release_ready": False, "gold_sent_to_model": False,
                  **_summary(db, len(snapshot.items), parse_version=version), "parse_version": version, "metrics": metrics}
        metadata = {**snapshot.binding, "parse_version": version, "parser_version": meta[0],
                    "normalization_version": meta[1], "receipt_snapshot_sha256": meta[2], "parse_outcomes_sha256": meta[3],
                    "scoring_version": metrics.get("scoring_version"), "report_schema_version": metrics.get("report_schema_version")}
    path = publish_report_version(config.run_directory / "reports", result, metadata=metadata)
    return {"mode": "score", "network_requests": 0, "report_path": str(path), "parse_version": version}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "execute", "reparse", "score", "status"):
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--sample-manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--frozen500", action="store_true", help="Use supplied frozen500 manifest binding; never inferred or auto-executed")
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--freeze-generated-requests", action="store_true", help="Preparation only: explicitly freeze exact requests for a hash-pinned research candidate")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-seconds", type=float, default=480.0)
    parser.add_argument("--parse-version", type=int)
    parser.add_argument("--score-correctness", choices=("argmax", "tolerance"))
    parser.add_argument("--score-tolerance", type=float)
    args = parser.parse_args(argv)
    try:
        _require(not args.freeze_generated_requests or args.prepare, "configuration_invalid")
        if args.frozen500:
            _require(args.sample_manifest is None and args.manifest_sha256 is None, "configuration_invalid")
            args.sample_manifest, args.manifest_sha256 = FROZEN500_MANIFEST, FROZEN500_SHA256
        _require(args.sample_manifest is not None and args.manifest_sha256 is not None, "configuration_invalid")
        config = RunConfig(args.sample_manifest, args.manifest_sha256, args.run_directory,
                           model=args.model, freeze_generated_requests=args.freeze_generated_requests)
        if args.prepare:
            result = prepare(config)
        elif args.execute:
            result = execute(config, limit=args.limit, max_seconds=args.max_seconds)
        elif args.reparse:
            result = reparse(config)
        elif args.score:
            result = score(config, parse_version=args.parse_version, score_correctness=args.score_correctness,
                           score_tolerance=args.score_tolerance)
        else:
            result = status(config)
        print(_json(result).decode())
        return 0
    except RecoverableError as exc:
        print(_json({"error": str(exc)}).decode(), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('{"error":"interrupted_pending_not_resent"}', file=sys.stderr)
        return 130
    except Exception:
        print('{"error":"internal_failure"}', file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
