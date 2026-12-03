#!/usr/bin/env python3
"""单次图像请求运行器。除显式、已批准正式 run 外，所有入口完全离线。

合成 transport(task, frozen, notify_stop) 返回 status/body/headers/error/complete。
在读取正文前调用 notify_stop(status, headers)；也可传固定停止原因字符串。
transport 不得自行重试；冻结 body 仅在内存中，回传保存 JSON 和 wire/image hash，
不重复保存输入图像。SQLite 只有 coordinator 写入，worker 只做一次传输。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import queue
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile

from common import (PortableError, checked_path, decode_json, disk_files, hashfile,
                    jsonbytes, parse_body, read_json, require, safe_child, sha, utc,
                    write_bytes, write_json)
from request_protocol import ENDPOINT, FORMAT, MODEL, freeze_request, smoke_units, validate_package

STATE_FORMAT = "jev-vlm-image-work-20261015-v1"
RETURN_FORMAT = "jev-vlm-image-return-20261015-v1"
MAX_POSTS = 10021
MAX_WORKERS = 256
TIMEOUT_SECONDS = 120
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
SAFE_HEADERS = frozenset({"content-type", "x-request-id", "request-id", "retry-after",
                          "x-typesafe-error-code", "x-error-code"})
BLOCK_STATUSES = {401, 402, 403, 451, 429}
STOP_REASONS = frozenset({"http_redirect_refused", "account_or_region_http_401",
    "account_or_region_http_402", "account_or_region_http_403", "account_or_region_http_451",
    "rate_limit_http_429", "endpoint_or_schema_incompatible", "explicit_policy_refusal",
    "explicit_account_refusal", "response_schema_incompatible", "response_model_mismatch"})
ACCOUNT_CODES = frozenset({"ce_011", "insufficient_quota", "freeusagelimiterror", "invalid_api_key",
    "authentication_error", "permission_denied", "billing_error", "quota_exceeded"})
POLICY_CODES = frozenset({"content_policy_violation", "content_filter", "policy_violation", "refusal",
    "region_not_supported", "unsupported_country_region_territory", "geoblocked"})
SAFE_ERRORS = frozenset({"transport_failure_unknown", "response_body_too_large", "response_read_failure",
    "interrupted_unknown", "http_error", "response_invalid", "response_model_mismatch",
    "receipt_invalid", "response_decode_failure", "score_expectation_mismatch",
    "typed_response_validation", "response_schema_incompatible"})
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
PART = re.compile(r"[0-9a-f]{32}\.part\Z")

# This schema is itself verified, including triggers. Counters cannot be reconstructed
# from successes: every reservation, including UNKNOWN, consumes one durable credit.
SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE budget(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 used INTEGER NOT NULL CHECK(used>=0), max_posts INTEGER NOT NULL CHECK(max_posts>0));
CREATE TABLE frozen(unit_id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL UNIQUE,
 input_sha256 TEXT NOT NULL);
CREATE TABLE reservations(reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,
 unit_id TEXT NOT NULL UNIQUE REFERENCES frozen(unit_id), input_sha256 TEXT NOT NULL,
 request_sha256 TEXT NOT NULL, body_sha256 TEXT NOT NULL, body_bytes INTEGER NOT NULL,
 request_path TEXT NOT NULL UNIQUE, raw_path TEXT NOT NULL UNIQUE, reserved_utc TEXT NOT NULL);
CREATE TABLE attempts(reservation_id INTEGER PRIMARY KEY REFERENCES reservations(reservation_id),
 outcome TEXT NOT NULL CHECK(outcome IN ('valid','failed','unknown')),
 record_path TEXT NOT NULL UNIQUE, record_sha256 TEXT NOT NULL);
CREATE TABLE events(seq INTEGER PRIMARY KEY AUTOINCREMENT,
 kind TEXT NOT NULL CHECK(kind IN ('reserve','attempt','stop','settle')),
 reservation_id INTEGER REFERENCES reservations(reservation_id),
 payload TEXT NOT NULL, created_utc TEXT NOT NULL);
CREATE TRIGGER reservation_budget BEFORE INSERT ON reservations BEGIN
 SELECT CASE WHEN (SELECT used>=max_posts FROM budget WHERE singleton=1)
 THEN RAISE(ABORT,'post_budget_exhausted') END;
 SELECT CASE WHEN EXISTS(SELECT 1 FROM events WHERE kind='stop')
 THEN RAISE(ABORT,'persistent_stop') END;
END;
CREATE TRIGGER reservation_count AFTER INSERT ON reservations BEGIN
 UPDATE budget SET used=used+1 WHERE singleton=1;
END;
CREATE TRIGGER reservation_no_update BEFORE UPDATE ON reservations BEGIN
 SELECT RAISE(ABORT,'immutable_reservation'); END;
CREATE TRIGGER reservation_no_delete BEFORE DELETE ON reservations BEGIN
 SELECT RAISE(ABORT,'immutable_reservation'); END;
CREATE TRIGGER attempt_no_update BEFORE UPDATE ON attempts BEGIN
 SELECT RAISE(ABORT,'immutable_attempt'); END;
CREATE TRIGGER attempt_no_delete BEFORE DELETE ON attempts BEGIN
 SELECT RAISE(ABORT,'immutable_attempt'); END;
CREATE TRIGGER event_no_update BEFORE UPDATE ON events BEGIN
 SELECT RAISE(ABORT,'immutable_event'); END;
CREATE TRIGGER event_no_delete BEFORE DELETE ON events BEGIN
 SELECT RAISE(ABORT,'immutable_event'); END;
"""


def _package(pkg, *, formal=False):
    root = getattr(pkg, "root", pkg)
    expected = getattr(pkg, "manifest_sha256", None)
    return validate_package(root, expected_manifest_sha256=expected,
                            allow_fixture=not formal, require_release=formal)


def _work_path(pkg, work):
    work = checked_path(work)
    root = checked_path(pkg.root)
    require(not work.is_relative_to(root) and not root.is_relative_to(work), "work_package_overlap")
    return work


def _config_digest(config):
    return sha(jsonbytes(config))


def _paths(unit):
    return ("requests/" + unit + ".json", "raw/" + unit + ".json",
            "raw/" + unit + ".body", "records/" + unit + ".json")


def _descriptor(frozen):
    return {key: frozen[key] for key in ("json", "content_type", "body_sha256", "body_bytes",
                                        "image_hashes", "boundary", "size_estimates")}


def _event(db, kind, rid=None, payload=None):
    db.execute("INSERT INTO events(kind,reservation_id,payload,created_utc) VALUES(?,?,?,?)",
               (kind, rid, jsonbytes({} if payload is None else payload).decode(), utc()))


@contextmanager
def _connect(work):
    path = safe_child(work, "ledger.sqlite3")
    require(path.is_file(), "ledger_missing")
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA synchronous=FULL")
    try:
        yield db
    finally:
        db.close()


def _signature(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, hashfile(path))


@contextmanager
def readonly_db(work):
    """复制主库及 WAL/SHM 后只读查询；绝不在原库连接 SQLite 或触碰锁。"""
    source = safe_child(work, "ledger.sqlite3")
    require(source.is_file(), "ledger_missing")
    names = ["ledger.sqlite3" + suffix for suffix in ("", "-wal", "-shm", "-journal")]
    before = {name: _signature(safe_child(work, name)) for name in names
              if safe_child(work, name).exists()}
    with tempfile.TemporaryDirectory(prefix="jev-image-readonly-") as directory:
        target = Path(directory)
        for name in before:
            shutil.copyfile(safe_child(work, name), target / name)
        require(before == {name: _signature(safe_child(work, name)) for name in names
                           if safe_child(work, name).exists()}, "ledger_changed_during_snapshot")
        # SQLite may create a SHM on this disposable copy, never on original evidence.
        db = sqlite3.connect((target / "ledger.sqlite3").as_uri() + "?mode=ro", uri=True, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        try:
            yield db
        finally:
            db.close()
        require(before == {name: _signature(safe_child(work, name)) for name in names
                           if safe_child(work, name).exists()}, "ledger_changed_during_snapshot")


@contextmanager
def _work_lock(work):
    path = safe_child(work, ".executor.lock")
    require(path.is_file(), "executor_lock_missing")
    # r+b does not create, truncate, or change evidence bytes.
    with path.open("r+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PortableError("executor_already_running") from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def init_work(pkg, work, *, workers=32, max_posts=None):
    pkg = _package(pkg)
    require(type(workers) is int and 1 <= workers <= MAX_WORKERS, "workers_invalid")
    ceiling = pkg.manifest["max_posts"]
    limit = ceiling if max_posts is None else max_posts
    require(type(limit) is int and 1 <= limit <= ceiling <= MAX_POSTS, "post_budget_invalid")
    work = _work_path(pkg, work)
    require(not work.exists(), "work_already_exists")
    work.mkdir(parents=True, mode=0o700)
    config = {"format": STATE_FORMAT, "package_format": FORMAT, "run_id": uuid.uuid4().hex,
              "manifest_sha256": pkg.manifest_sha256, "model": MODEL, "endpoint": ENDPOINT,
              "profile": pkg.manifest["profile"], "max_posts": limit, "workers": workers,
              "timeout_seconds": TIMEOUT_SECONDS, "created_utc": utc()}
    write_json(work / "config.json", config, exclusive=True, staging_root=work)
    write_bytes(work / ".executor.lock", b"", exclusive=True, staging_root=work)
    db = sqlite3.connect(work / "ledger.sqlite3")
    try:
        db.executescript(SCHEMA)
        with db:
            db.execute("INSERT INTO meta VALUES('config_sha256',?)", (_config_digest(config),))
            db.execute("INSERT INTO meta VALUES('manifest_sha256',?)", (pkg.manifest_sha256,))
            db.execute("INSERT INTO budget VALUES(1,0,?)", (limit,))
            db.executemany("INSERT INTO frozen VALUES(?,?,?)", ((unit, ordinal, task["input_sha256"])
                           for ordinal, (unit, task) in enumerate(pkg.tasks.items(), 1)))
    finally:
        db.close()
    return verify_work(pkg, work)


def _load_config(pkg, work):
    config = read_json(safe_child(work, "config.json"))
    fields = {"format", "package_format", "run_id", "manifest_sha256", "model", "endpoint",
              "profile", "max_posts", "workers", "timeout_seconds", "created_utc"}
    require(isinstance(config, dict) and set(config) == fields, "config_fields_invalid")
    require(config["format"] == STATE_FORMAT and config["package_format"] == FORMAT
            and config["manifest_sha256"] == pkg.manifest_sha256
            and config["model"] == MODEL and config["endpoint"] == ENDPOINT
            and config["profile"] == pkg.manifest["profile"], "config_identity_mismatch")
    require(type(config["max_posts"]) is int and 1 <= config["max_posts"] <= pkg.manifest["max_posts"] <= MAX_POSTS,
            "post_budget_invalid")
    require(type(config["workers"]) is int and 1 <= config["workers"] <= MAX_WORKERS
            and config["timeout_seconds"] == TIMEOUT_SECONDS, "config_limits_invalid")
    require(isinstance(config["run_id"], str) and re.fullmatch(r"[0-9a-f]{32}", config["run_id"])
            and isinstance(config["created_utc"], str) and bool(config["created_utc"]), "config_identity_invalid")
    return config


def _headers(headers):
    result = {}
    if headers is None:
        return result
    try:
        pairs = headers.items()
    except AttributeError:
        return result
    for key, value in pairs:
        key = str(key).lower()
        if key in SAFE_HEADERS and isinstance(value, str):
            # Do not persist arbitrary HTTP headers (Authorization, cookies, etc.).
            result[key] = "".join(char for char in value[:512] if 32 <= ord(char) < 127)
    return result


def blocker(status=None, headers=None, body=b""):
    if type(status) is int:
        if 300 <= status < 400:
            return "http_redirect_refused"
        if status in {401, 402, 403, 451}:
            return "account_or_region_http_" + str(status)
        if status == 429:
            return "rate_limit_http_429"
        if status in {400, 404, 405, 415, 422}:
            return "endpoint_or_schema_incompatible"
    codes = {value.lower().replace("-", "_") for key, value in _headers(headers).items()
             if key in {"x-typesafe-error-code", "x-error-code"}}
    refused = False
    try:
        value = decode_json(body)
    except (PortableError, ValueError, TypeError):
        value = None

    def walk(obj):
        nonlocal refused
        if isinstance(obj, dict):
            for key, item in obj.items():
                if key in {"code", "type", "error_code", "stop_reason"} and isinstance(item, str):
                    codes.add(item.lower().replace("-", "_"))
                if key in {"refusal", "blocked", "policy_violation"} and item:
                    refused = True
                walk(item)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(value)
    if refused or codes & POLICY_CODES:
        return "explicit_policy_refusal"
    if codes & ACCOUNT_CODES:
        return "explicit_account_refusal"
    return None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_once(task, frozen, notify_stop, *, key, timeout=TIMEOUT_SECONDS):
    """一次 urllib POST；无 proxy/netrc/重试/redirect，先通知 header 再读正文。"""
    require(type(timeout) in {int, float} and timeout > 0, "timeout_invalid")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(ENDPOINT, data=frozen["body"], method="POST", headers={
        "Authorization": "Bearer " + key, "Content-Type": frozen["content_type"],
        "Accept": "application/json", "TypeSafe-Danger-Zone-Images": "true",
        "User-Agent": "jev-image-portable/1"})
    result = {"status": None, "body": b"", "headers": {}, "error": None, "complete": False}
    response = None
    try:
        try:
            response = opener.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            response = exc
        result["status"] = getattr(response, "status", None) or getattr(response, "code", None)
        result["headers"] = _headers(response.headers)
        notify_stop(result["status"], result["headers"])
        try:
            result["body"] = response.read(MAX_RESPONSE_BYTES + 1)
            result["complete"] = True
        except Exception as exc:
            partial = getattr(exc, "partial", None)
            if isinstance(partial, bytes):
                result["body"] = partial[:MAX_RESPONSE_BYTES]
            result["error"] = "response_read_failure"
        if len(result["body"]) > MAX_RESPONSE_BYTES:
            result["body"] = result["body"][:MAX_RESPONSE_BYTES]
            result["complete"] = False
            result["error"] = "response_body_too_large"
    except Exception:
        result["error"] = "transport_failure_unknown"
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                result["complete"] = False
                result["error"] = "response_read_failure"
    return result


class _Gate:
    """A header signal and a reservation commit share this very small critical section."""
    def __init__(self):
        self.lock = threading.Lock()
        self.stopped = False
        self.signals = queue.SimpleQueue()

    def notify(self, rid, status=None, headers=None):
        reason = status if isinstance(status, str) and status in STOP_REASONS else blocker(status, headers)
        if reason:
            with self.lock:
                self.stopped = True
                self.signals.put((rid, reason))


def _stop(db, reason, rid=None):
    require(reason in STOP_REASONS, "stop_reason_invalid")
    if db.execute("SELECT 1 FROM events WHERE kind='stop'").fetchone():
        return
    high = db.execute("SELECT COALESCE(MAX(reservation_id),0) FROM reservations").fetchone()[0]
    inflight = [row[0] for row in db.execute("SELECT reservation_id FROM reservations WHERE reservation_id "
                "NOT IN (SELECT reservation_id FROM attempts) ORDER BY reservation_id")]
    with db:
        _event(db, "stop", rid, {"reason": reason, "high_watermark": high, "inflight": inflight})


def _drain_stops(db, gate):
    while True:
        try:
            rid, reason = gate.signals.get_nowait()
        except queue.Empty:
            return
        _stop(db, reason, rid)


def _request_evidence(pkg, work, reservation, frozen=None):
    unit = reservation["unit_id"]
    frozen = freeze_request(pkg.tasks[unit], pkg) if frozen is None else frozen
    descriptor = _descriptor(frozen)
    require(sha(jsonbytes(descriptor) + b"\n") == reservation["request_sha256"]
            and frozen["body_sha256"] == reservation["body_sha256"]
            and frozen["body_bytes"] == reservation["body_bytes"], "reservation_request_mismatch")
    path = safe_child(work, reservation["request_path"])
    if path.exists():
        require(path.read_bytes() == jsonbytes(descriptor) + b"\n", "frozen_request_mismatch")
    else:
        write_json(path, descriptor, exclusive=True, staging_root=work)
    return frozen


def _reserve(pkg, work, db, unit, frozen):
    request_path, raw_path, _, _ = _paths(unit)
    descriptor = _descriptor(frozen)
    with db:
        cursor = db.execute("INSERT INTO reservations(unit_id,input_sha256,request_sha256,body_sha256,"
            "body_bytes,request_path,raw_path,reserved_utc) VALUES(?,?,?,?,?,?,?,?)", (
            unit, pkg.tasks[unit]["input_sha256"], sha(jsonbytes(descriptor) + b"\n"),
            frozen["body_sha256"], frozen["body_bytes"], request_path, raw_path, utc()))
        rid = cursor.lastrowid
        _event(db, "reserve", rid)
    return dict(db.execute("SELECT * FROM reservations WHERE reservation_id=?", (rid,)).fetchone())


def _invoke(transport, task, frozen, gate, rid):
    started = time.monotonic()
    try:
        value = transport(task, frozen, lambda status=None, headers=None: gate.notify(rid, status, headers))
        require(isinstance(value, dict), "transport_result_invalid")
        status = value.get("status")
        require(status is None or type(status) is int and 100 <= status <= 599, "transport_result_invalid")
        body = value.get("body", b"")
        require(isinstance(body, bytes), "transport_result_invalid")
        headers = _headers(value.get("headers"))
        gate.notify(rid, status, headers)
        complete = value.get("complete", False)
        require(type(complete) is bool, "transport_result_invalid")
        error = value.get("error")
        if error is not None and error not in SAFE_ERRORS:
            error = "transport_failure_unknown"
        if len(body) > MAX_RESPONSE_BYTES:
            body, complete, error = body[:MAX_RESPONSE_BYTES], False, "response_body_too_large"
        result = {"status": status, "body": body, "headers": headers, "error": error, "complete": complete}
    except Exception:
        result = {"status": None, "body": b"", "headers": {},
                  "error": "transport_failure_unknown", "complete": False}
    result["elapsed_seconds"] = round(time.monotonic() - started, 6)
    result["finished_utc"] = utc()
    return result


def _persist_raw(pkg, config, work, reservation, result, *, key=None):
    _, raw_path, body_path, _ = _paths(reservation["unit_id"])
    original = result["body"]
    body = original.replace(key.encode(), b"[REDACTED_CREDENTIAL]") if key else original
    headers = {name: value.replace(key, "[REDACTED_CREDENTIAL]") if key else value
               for name, value in result["headers"].items()}
    metadata = {"format": STATE_FORMAT, "run_id": config["run_id"],
        "manifest_sha256": pkg.manifest_sha256, "reservation_id": reservation["reservation_id"],
        "unit_id": reservation["unit_id"], "input_sha256": reservation["input_sha256"],
        "requested_model": MODEL, "endpoint": ENDPOINT, "request_sha256": reservation["request_sha256"],
        "body_sha256": sha(body), "original_body_sha256": sha(original),
        "redaction_applied": body != original, "body_path": body_path,
        "http_status": result["status"], "headers": headers, "transport_error": result["error"],
        "complete": result["complete"], "elapsed_seconds": result["elapsed_seconds"],
        "finished_utc": result["finished_utc"]}
    # Crash after body publication but before metadata is UNKNOWN, never a replay.
    write_bytes(safe_child(work, body_path), body, exclusive=True, staging_root=work)
    write_json(safe_child(work, raw_path), metadata, exclusive=True, staging_root=work)


def _raw_record(pkg, config, work, reservation):
    unit, rid = reservation["unit_id"], reservation["reservation_id"]
    _, raw_path, body_path, _ = _paths(unit)
    meta_path, bodyfile = safe_child(work, raw_path), safe_child(work, body_path)
    record = {"format": STATE_FORMAT, "run_id": config["run_id"],
        "manifest_sha256": pkg.manifest_sha256, "reservation_id": rid, "unit_id": unit,
        "input_sha256": reservation["input_sha256"], "request_sha256": reservation["request_sha256"],
        "wire_body_sha256": reservation["body_sha256"], "requested_model": MODEL,
        "outcome": "unknown", "http_status": None, "complete": False,
        "error": "interrupted_unknown", "stop_reason": None, "model": None,
        "prediction": None, "receipt": None, "normalization": None,
        "raw_metadata_sha256": hashfile(meta_path) if meta_path.exists() else None,
        "raw_body_sha256": hashfile(bodyfile) if bodyfile.exists() else None}
    if not meta_path.exists():
        return record
    raw = read_json(meta_path)
    expected = {"format", "run_id", "manifest_sha256", "reservation_id", "unit_id", "input_sha256",
        "requested_model", "endpoint", "request_sha256", "body_sha256", "original_body_sha256",
        "redaction_applied", "body_path", "http_status", "headers", "transport_error", "complete",
        "elapsed_seconds", "finished_utc"}
    require(isinstance(raw, dict) and set(raw) == expected, "raw_fields_invalid")
    identity = {"format": STATE_FORMAT, "run_id": config["run_id"], "manifest_sha256": pkg.manifest_sha256,
        "reservation_id": rid, "unit_id": unit, "input_sha256": reservation["input_sha256"],
        "requested_model": MODEL, "endpoint": ENDPOINT, "request_sha256": reservation["request_sha256"],
        "body_path": body_path}
    require(all(raw[key] == value for key, value in identity.items()), "raw_identity_mismatch")
    require(bodyfile.is_file() and hashfile(bodyfile) == raw["body_sha256"], "raw_body_hash_mismatch")
    require(isinstance(raw["original_body_sha256"], str) and HEX64.fullmatch(raw["original_body_sha256"])
            and type(raw["redaction_applied"]) is bool
            and (raw["redaction_applied"] or raw["original_body_sha256"] == raw["body_sha256"]),
            "raw_original_hash_invalid")
    require(type(raw["complete"]) is bool and (raw["transport_error"] is None
            or raw["transport_error"] in SAFE_ERRORS), "raw_transport_invalid")
    require(isinstance(raw["headers"], dict) and _headers(raw["headers"]) == raw["headers"], "raw_headers_invalid")
    status = raw["http_status"]
    require(status is None or type(status) is int and 100 <= status <= 599, "raw_status_invalid")
    require(type(raw["elapsed_seconds"]) in {int, float} and 0 <= raw["elapsed_seconds"] < 1e12
            and isinstance(raw["finished_utc"], str) and bool(raw["finished_utc"]), "raw_timing_invalid")
    body = bodyfile.read_bytes()
    reason = blocker(status, raw["headers"], body)
    record.update(http_status=status, complete=raw["complete"], error=raw["transport_error"], stop_reason=reason)
    if not raw["complete"] or status is None:
        record["error"] = raw["transport_error"] or "interrupted_unknown"
        return record
    record["outcome"] = "failed"
    if not 200 <= status < 300:
        record["error"] = raw["transport_error"] or "http_error"
        return record
    if raw["transport_error"] or reason:
        return record
    parsed = parse_body(pkg.tasks[unit], body, pkg.native, model=MODEL)
    require(isinstance(parsed, dict) and type(parsed.get("valid")) is bool
            and type(parsed.get("stop")) is bool, "parser_contract_invalid")
    record.update(model=parsed["model"], prediction=parsed["prediction"], receipt=parsed["receipt"],
                  normalization=parsed["normalization"], error=parsed["error"])
    if parsed["stop"]:
        record["stop_reason"] = ("response_model_mismatch" if parsed["error"] == "response_model_mismatch"
                                 else "response_schema_incompatible")
    if parsed["valid"]:
        require(parsed["model"] == MODEL and not parsed["stop"] and parsed["error"] is None,
                "parser_contract_invalid")
        record["outcome"] = "valid"
    return record


def _settle(pkg, config, work, db, reservation):
    record = _raw_record(pkg, config, work, reservation)
    if record["stop_reason"]:
        _stop(db, record["stop_reason"], reservation["reservation_id"])
    path = _paths(reservation["unit_id"])[3]
    target = safe_child(work, path)
    encoded = jsonbytes(record) + b"\n"
    if target.exists():
        require(target.read_bytes() == encoded, "existing_record_mismatch")
    else:
        write_bytes(target, encoded, exclusive=True, staging_root=work)
    with db:
        db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (reservation["reservation_id"],
                   record["outcome"], path, sha(encoded)))
        _event(db, "settle", reservation["reservation_id"], {"outcome": record["outcome"],
                                                              "record_sha256": sha(encoded)})


def _recover(pkg, config, work, db):
    pending = [dict(row) for row in db.execute("SELECT * FROM reservations WHERE reservation_id NOT IN "
               "(SELECT reservation_id FROM attempts) ORDER BY reservation_id")]
    for reservation in pending:
        # Missing frozen JSON is reconstructible from the bound, validated package;
        # a missing response is not. No transport is ever called during recovery.
        _request_evidence(pkg, work, reservation)
        _settle(pkg, config, work, db, reservation)


def run_work(pkg, work, *, smoke=False, max_posts=None, workers=None, transport=None):
    # No key access occurs before full offline validation and the formal release gate.
    pkg = _package(pkg, formal=transport is None)
    work = _work_path(pkg, work)
    config = _load_config(pkg, work)
    count = config["workers"] if workers is None else workers
    require(type(count) is int and 1 <= count <= MAX_WORKERS, "workers_invalid")
    session_limit = config["max_posts"] if max_posts is None else max_posts
    require(type(session_limit) is int and 0 <= session_limit <= config["max_posts"], "post_budget_invalid")
    require(type(smoke) is bool, "smoke_invalid")
    key = None
    with _work_lock(work):
        # Verify first: recovery is not a mechanism for silently repairing tampering.
        verify_work(pkg, work)
        with _connect(work) as db:
            _recover(pkg, config, work, db)
            if db.execute("SELECT 1 FROM events WHERE kind='stop'").fetchone():
                return verify_work(pkg, work)
            if transport is None:
                # Fixed environment only. Never consult credential files, argv, or netrc.
                key = os.environ.get("JEV_API_KEY")
                require(isinstance(key, str) and bool(key) and "\r" not in key and "\n" not in key,
                        "credential_environment_missing")
                transport = lambda task, frozen, notify: post_once(task, frozen, notify, key=key,
                                                                  timeout=config["timeout_seconds"])
            chosen = smoke_units(pkg) if smoke else list(pkg.tasks)
            existing = {row[0] for row in db.execute("SELECT unit_id FROM reservations")}
            todo = iter(unit for unit in chosen if unit not in existing)
            gate, futures, launched, exhausted = _Gate(), {}, 0, False
            with ThreadPoolExecutor(max_workers=count, thread_name_prefix="jev-image") as executor:
                try:
                    while True:
                        # Header stop signals always win over completed futures / refill.
                        _drain_stops(db, gate)
                        done = [future for future in futures if future.done()]
                        for future in done:
                            _drain_stops(db, gate)
                            reservation = futures.pop(future)
                            result = future.result()
                            _persist_raw(pkg, config, work, reservation, result, key=key)
                            _drain_stops(db, gate)
                            _settle(pkg, config, work, db, reservation)
                        _drain_stops(db, gate)
                        while not exhausted and len(futures) < count and launched < session_limit:
                            if db.execute("SELECT used>=max_posts FROM budget WHERE singleton=1").fetchone()[0]:
                                exhausted = True
                                break
                            if gate.stopped or db.execute("SELECT 1 FROM events WHERE kind='stop'").fetchone():
                                exhausted = True
                                break
                            try:
                                unit = next(todo)
                            except StopIteration:
                                exhausted = True
                                break
                            # Freezing can take time, so recheck under the notify/commit gate.
                            frozen = freeze_request(pkg.tasks[unit], pkg)
                            with gate.lock:
                                if gate.stopped:
                                    exhausted = True
                                    break
                                reservation = _reserve(pkg, work, db, unit, frozen)
                            _request_evidence(pkg, work, reservation, frozen)
                            with db:
                                _event(db, "attempt", reservation["reservation_id"])
                            future = executor.submit(_invoke, transport, pkg.tasks[unit], frozen,
                                                     gate, reservation["reservation_id"])
                            futures[future] = reservation
                            launched += 1
                            _drain_stops(db, gate)
                        if not futures:
                            break
                        time.sleep(0.001)
                finally:
                    # Executor context waits for every worker before releasing process lock.
                    # An interrupted receipt is left pending and later becomes UNKNOWN.
                    gate.stopped = True
    return verify_work(pkg, work)


def _schema_contract(db):
    def objects(connection):
        return [(row[0], row[1], row[2]) for row in connection.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type,name")]
    reference = sqlite3.connect(":memory:")
    try:
        reference.executescript(SCHEMA)
        require(objects(db) == objects(reference), "ledger_schema_mismatch")
    finally:
        reference.close()
    require(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "ledger_integrity_invalid")
    require(not db.execute("PRAGMA foreign_key_check").fetchall(), "ledger_foreign_key_invalid")


def _inventory(work):
    return {relative: _signature(safe_child(work, relative)) for relative in sorted(disk_files(work))}


def _summary(pkg, config, reservations, attempts, events):
    outcomes = {name: sum(row["outcome"] == name for row in attempts) for name in ("valid", "failed", "unknown")}
    stop = next((decode_json(row["payload"]) for row in events if row["kind"] == "stop"), None)
    return {"format": STATE_FORMAT, "manifest_sha256": pkg.manifest_sha256, "run_id": config["run_id"],
        "task_count": len(pkg.tasks), "max_posts": config["max_posts"], "workers": config["workers"],
        "reserved": len(reservations), "attempted": sum(row["kind"] == "attempt" for row in events),
        "settled": len(attempts), "pending": len(reservations) - len(attempts), **outcomes,
        "unreserved": len(pkg.tasks) - len(reservations),
        "budget_remaining": config["max_posts"] - len(reservations), "stop": stop,
        "event_count": len(events)}


def _verify_work(pkg, work):
    config = _load_config(pkg, work)
    before = _inventory(work)
    with readonly_db(work) as db:
        _schema_contract(db)
        require(dict(db.execute("SELECT key,value FROM meta")) == {
            "config_sha256": _config_digest(config), "manifest_sha256": pkg.manifest_sha256}, "ledger_meta_mismatch")
        frozen = [(row[0], row[1], row[2]) for row in db.execute("SELECT * FROM frozen ORDER BY ordinal")]
        require(frozen == [(unit, ordinal, task["input_sha256"]) for ordinal, (unit, task)
                           in enumerate(pkg.tasks.items(), 1)], "ledger_frozen_mismatch")
        reservations = [dict(row) for row in db.execute("SELECT * FROM reservations ORDER BY reservation_id")]
        attempts = [dict(row) for row in db.execute("SELECT * FROM attempts ORDER BY reservation_id")]
        events = [dict(row) for row in db.execute("SELECT * FROM events ORDER BY seq")]
        budget = [tuple(row) for row in db.execute("SELECT * FROM budget")]
        require(budget == [(1, len(reservations), config["max_posts"])], "ledger_budget_mismatch")
    require(len(reservations) <= config["max_posts"], "ledger_budget_exceeded")
    expected = {"config.json", "ledger.sqlite3", ".executor.lock"}
    require(safe_child(work, ".executor.lock").read_bytes() == b"", "executor_lock_invalid")
    expected |= {name for name in before if name in {"ledger.sqlite3-wal", "ledger.sqlite3-shm", "ledger.sqlite3-journal"}}
    for name in before:
        if name.startswith(".staging/"):
            require(len(name.split("/")) == 2 and PART.fullmatch(name.split("/")[1]), "staging_path_invalid")
            expected.add(name)
    by_rid = {}
    actual_records = {}
    for ordinal, reservation in enumerate(reservations, 1):
        rid, unit = reservation["reservation_id"], reservation["unit_id"]
        require(type(rid) is int and rid == ordinal and unit in pkg.tasks, "reservation_sequence_invalid")
        require(reservation["input_sha256"] == pkg.tasks[unit]["input_sha256"], "reservation_identity_mismatch")
        request_path, raw_path, body_path, record_path = _paths(unit)
        require(reservation["request_path"] == request_path and reservation["raw_path"] == raw_path,
                "reservation_paths_invalid")
        require(isinstance(reservation["reserved_utc"], str) and bool(reservation["reserved_utc"]), "reservation_time_invalid")
        wire = freeze_request(pkg.tasks[unit], pkg)
        descriptor = jsonbytes(_descriptor(wire)) + b"\n"
        require(reservation["request_sha256"] == sha(descriptor)
                and reservation["body_sha256"] == wire["body_sha256"]
                and reservation["body_bytes"] == wire["body_bytes"], "reservation_wire_mismatch")
        if request_path in before:
            expected.add(request_path)
            require(safe_child(work, request_path).read_bytes() == descriptor, "frozen_request_mismatch")
        for path in (raw_path, body_path, record_path):
            if path in before:
                expected.add(path)
        actual = _raw_record(pkg, config, work, reservation)
        if record_path in before:
            require(safe_child(work, record_path).read_bytes() == jsonbytes(actual) + b"\n", "offline_raw_reparse_mismatch")
        actual_records[rid] = actual
        by_rid[rid] = reservation
    by_attempt = {}
    for attempt in attempts:
        rid = attempt["reservation_id"]
        require(rid in by_rid and rid not in by_attempt, "attempt_identity_invalid")
        record = actual_records[rid]
        path = _paths(by_rid[rid]["unit_id"])[3]
        require(attempt["record_path"] == path and path in before
                and attempt["record_sha256"] == hashfile(safe_child(work, path))
                and attempt["outcome"] == record["outcome"], "attempt_record_mismatch")
        # Settled evidence must always contain a frozen JSON; recovery creates it offline.
        require(by_rid[rid]["request_path"] in before, "settled_request_missing")
        by_attempt[rid] = attempt
    reserved, attempted, settled, stopped = set(), set(), set(), False
    stop_payload = None
    for seq, event in enumerate(events, 1):
        require(event["seq"] == seq and isinstance(event["created_utc"], str)
                and bool(event["created_utc"]), "event_sequence_invalid")
        kind, rid, payload = event["kind"], event["reservation_id"], decode_json(event["payload"])
        if kind == "reserve":
            require(not stopped and rid in by_rid and rid not in reserved and payload == {}, "event_reserve_invalid")
            require(rid == len(reserved) + 1, "event_reservation_order_invalid")
            reserved.add(rid)
        elif kind == "attempt":
            require(rid in reserved and rid not in attempted and rid not in settled and payload == {},
                    "event_attempt_invalid")
            # A header can stop while the coordinator is preparing a previously committed
            # slot. Such an H-bound attempt is legal, but never a new reservation.
            if stopped:
                require(rid in stop_payload["inflight"], "event_attempt_after_stop_invalid")
            attempted.add(rid)
        elif kind == "stop":
            require(not stopped and (rid is None or rid in reserved), "event_stop_invalid")
            require(isinstance(payload, dict) and set(payload) == {"reason", "high_watermark", "inflight"}
                    and payload["reason"] in STOP_REASONS
                    and payload["high_watermark"] == max(reserved, default=0)
                    and payload["inflight"] == sorted(reserved - settled), "event_stop_snapshot_invalid")
            stopped, stop_payload = True, payload
        elif kind == "settle":
            require(rid in reserved and rid not in settled and rid in by_attempt, "event_settle_invalid")
            attempt = by_attempt[rid]
            require(payload == {"outcome": attempt["outcome"], "record_sha256": attempt["record_sha256"]},
                    "event_settle_record_invalid")
            record = actual_records[rid]
            if record["outcome"] != "unknown":
                require(rid in attempted, "settled_without_attempt")
            if record["stop_reason"]:
                require(stopped, "blocking_response_without_stop")
            settled.add(rid)
        else:
            raise PortableError("event_kind_invalid")
    require(reserved == set(by_rid) and settled == set(by_attempt), "event_ledger_closure_invalid")
    require(set(before) == expected, "work_file_closure_invalid")
    require(before == _inventory(work), "work_changed_during_verification")
    result = _summary(pkg, config, reservations, attempts, events)
    result["staging_files"] = sum(name.startswith(".staging/") for name in before)
    result["missing_response_evidence"] = sum(row["raw_metadata_sha256"] is None for row in actual_records.values())
    return result


def verify_work(pkg, work, read_only=True):
    require(read_only is True, "readonly_verification_required")
    pkg = _package(pkg)
    return _verify_work(pkg, _work_path(pkg, work))


def status_work(pkg, work):
    return verify_work(pkg, work, read_only=True)


def make_return(pkg, work, output):
    """新建审计 ZIP；动态闭包包括全部失败/UNKNOWN/staging，不包含原图。"""
    pkg = _package(pkg)
    work = _work_path(pkg, work)
    output = checked_path(output)
    require(not output.exists() and not output.is_relative_to(work)
            and not output.is_relative_to(checked_path(pkg.root)), "return_output_invalid")
    summary = verify_work(pkg, work)
    before = _inventory(work)
    with tempfile.TemporaryDirectory(prefix="jev-image-return-") as directory:
        root = Path(directory)
        snapshot = root / "work"
        snapshot.mkdir(mode=0o700)
        for name in before:
            if name in {"ledger.sqlite3", "ledger.sqlite3-wal", "ledger.sqlite3-shm", "ledger.sqlite3-journal"}:
                continue
            target = safe_child(snapshot, name)
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(safe_child(work, name), target)
        with readonly_db(work) as source:
            target_db = sqlite3.connect(snapshot / "ledger.sqlite3")
            try:
                source.backup(target_db)
                # A portable consolidated DB has no dependency on source WAL/SHM.
                target_db.execute("PRAGMA journal_mode=DELETE")
            finally:
                target_db.close()
        require(before == _inventory(work), "work_changed_during_return")
        require(_verify_work(pkg, snapshot) == summary, "return_snapshot_mismatch")
        files = {"work/" + name: safe_child(snapshot, name) for name in sorted(disk_files(snapshot))}
        manifest = {"format": RETURN_FORMAT, "package_format": FORMAT,
            "manifest_sha256": pkg.manifest_sha256, "summary": summary,
            "files": {name: {"sha256": hashfile(path), "size_bytes": path.stat().st_size}
                      for name, path in files.items()}}
        manifest_path = root / "return_manifest.json"
        write_json(manifest_path, manifest, exclusive=True, staging_root=root)
        files["return_manifest.json"] = manifest_path
        temporary_zip = root / "return.zip"
        with zipfile.ZipFile(temporary_zip, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
        with zipfile.ZipFile(temporary_zip) as archive:
            require(len(archive.infolist()) == len(files) and set(archive.namelist()) == set(files),
                    "return_zip_closure_invalid")
            for name, path in files.items():
                with archive.open(name) as handle:
                    import hashlib
                    digest, size = hashlib.sha256(), 0
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
                require(digest.hexdigest() == hashfile(path) and size == path.stat().st_size,
                        "return_zip_member_mismatch")
        # Atomic no-overwrite publish in the destination filesystem.
        output.parent.mkdir(parents=True, exist_ok=True)
        write_bytes(output, temporary_zip.read_bytes(), exclusive=True, staging_root=output.parent)
    require(before == _inventory(work), "work_changed_during_return")
    return {"format": RETURN_FORMAT, "path": str(output), "sha256": hashfile(output),
            "size_bytes": output.stat().st_size, "summary": summary,
            "file_count": len(files)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="图像交付运行器；offline/verify/status/return不读取凭据")
    commands = parser.add_subparsers(dest="command", required=True)
    offline = commands.add_parser("offline")
    offline.add_argument("package")
    for command in ("init", "run", "status", "verify", "verify-return", "make-return"):
        sub = commands.add_parser(command)
        sub.add_argument("package")
        sub.add_argument("work")
        if command in {"init", "run"}:
            sub.add_argument("--workers", type=int, default=32 if command == "init" else None)
            sub.add_argument("--max-posts", type=int)
        if command == "run":
            sub.add_argument("--smoke", action="store_true")
        if command == "make-return":
            sub.add_argument("output")
    args = parser.parse_args(argv)
    try:
        if args.command == "offline":
            pkg = _package(args.package)
            result = {"format": FORMAT, "manifest_sha256": pkg.manifest_sha256,
                      "task_count": len(pkg.tasks), "network_requests": 0}
        elif args.command == "init":
            result = init_work(args.package, args.work, workers=args.workers, max_posts=args.max_posts)
        elif args.command == "run":
            result = run_work(args.package, args.work, workers=args.workers,
                              max_posts=args.max_posts, smoke=args.smoke)
        elif args.command == "make-return":
            result = make_return(args.package, args.work, args.output)
        else:
            result = verify_work(args.package, args.work)
        print(jsonbytes(result).decode())
        return 0
    except (PortableError, sqlite3.Error, OSError):
        # A stable error code only; never repr(exc), input text, paths, or key values.
        print('{"error":"runner_operation_blocked"}')
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
