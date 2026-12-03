"""Offline, read-only ordinal sampler for the original restricted v2 candidate.

No review transport is imported or invoked. Output contains only aggregate category
counts and one-based assembly ordinals; it is not a review or execution command.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import hmac
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
from typing import Any

from .. import _json_compat as orjson

from .batch import BatchFailure, _candidate

_ORIGINAL_SIZE = 16391
# Hash of the original, fully verified assembly triplet (not an API credential).
_ORIGINAL_BINDING = "a2efd2a40f63d82c8c651371717360f4a0ba7d42b3da974f521cbd1a33bf6c1c"
_UNSAFE_SIZE = 58
_READMISSION_SIZE = 960
_EXCLUDED_ORDINALS = frozenset({9, 525})  # Flagged case; unresolved pending in OLD ledger.
_POLICY = "obvious-error-triage-v2"
_HEX64 = re.compile(r"[a-f0-9]{64}\Z")


class SampleFailure(Exception):
    """A public-safe error code; never carry restricted records or paths."""


def _private_directory(path: Path) -> None:
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SampleFailure("private_path_unsafe")


def _ledger_rows(directory: Path, binding: str, records: list[tuple[int, dict[str, Any]]]) -> dict[int, tuple[str, str]]:
    """Verify the entire existing ledger against the validated candidate, without writes."""
    _private_directory(directory)
    path = directory / "decisions.sqlite3"
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            info.st_mode & 0o077 or info.st_nlink != 1 or
            os.stat(path, follow_symlinks=False).st_ino != info.st_ino):
            raise SampleFailure("ledger_unsafe")
        # Refuse an in-flight batch and do not create a database or journal file.
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("BEGIN")
            meta = dict(conn.execute("SELECT name,value FROM meta"))
            if (meta.get("manifest") != binding or meta.get("source") != "candidate" or
                meta.get("triage_policy") != _POLICY or
                not _HEX64.fullmatch(meta.get("secret", ""))):
                raise SampleFailure("ledger_mismatch")
            secret = bytes.fromhex(meta["secret"])
            rows = conn.execute("SELECT ordinal,item_hash,status,reason FROM decisions").fetchall()
            by_ordinal: dict[int, tuple[str, str]] = {}
            expected_keys = {
                ordinal: hmac.new(secret, raw["item_id"].encode("utf-8"), hashlib.sha256).hexdigest()
                for ordinal, raw in records
            }
            for ordinal, item_hash, status, reason in rows:
                if (type(ordinal) is not int or ordinal not in expected_keys or
                    item_hash != expected_keys[ordinal] or ordinal in by_ordinal or
                    (status, reason) not in {("validated", "ok"), ("failed", "input_unsafe"),
                                             ("failed", "response_invalid"), ("done", "ok"),
                                             ("pending", "ok"), ("failed", "http_failure"),
                                             ("failed", "provider_failure"), ("failed", "transport_failure"),
                                             ("failed", "internal_failure"), ("failed", "input_invalid"),
                                             ("failed", "key_missing")}):
                    raise SampleFailure("ledger_mismatch")
                by_ordinal[ordinal] = (status, reason)
            if len(by_ordinal) != len(records):
                raise SampleFailure("ledger_incomplete")
            return by_ordinal
    finally:
        os.close(fd)


def select_ordinals(records: list[tuple[int, dict[str, Any]]],
                    ledger: dict[int, tuple[str, str]], count: int = 120,
                    *, expected_size: int | None = None,
                    expected_unsafe: int | None = None,
                    expected_readmission: int | None = None) -> dict[str, Any]:
    """Deterministically balance sources, populated task/primitive cells and organs.

    Expected totals are configurable only for synthetic in-process test fixtures;
    the CLI always enforces the original 16,391-item candidate totals.
    """
    expected_size = _ORIGINAL_SIZE if expected_size is None else expected_size
    expected_unsafe = _UNSAFE_SIZE if expected_unsafe is None else expected_unsafe
    expected_readmission = _READMISSION_SIZE if expected_readmission is None else expected_readmission
    if type(count) is not int or count < 1 or len(records) != expected_size:
        raise SampleFailure("candidate_mismatch")
    if [ordinal for ordinal, _ in records] != list(range(1, len(records) + 1)):
        raise SampleFailure("candidate_mismatch")
    if set(ledger) != {ordinal for ordinal, _ in records}:
        raise SampleFailure("ledger_incomplete")
    unsafe = sum(status == "failed" and reason == "input_unsafe" for status, reason in ledger.values())
    readmission = sum(raw["metadata"]["source_family"] == "mimic" and
                      raw["task_type"] == "follow_up_recurrence" for _, raw in records)
    if unsafe != expected_unsafe or readmission != expected_readmission:
        raise SampleFailure("population_mismatch")

    cells: dict[tuple[str, str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ordinal, raw in records:
        if ordinal in _EXCLUDED_ORDINALS or ledger[ordinal] != ("validated", "ok"):
            continue
        source = raw["metadata"]["source_family"]
        task = raw["task_type"]
        if source == "mimic" and task == "follow_up_recurrence":
            continue
        cells[(source, task, raw["primitive"])][raw["organ"]].append(ordinal)
    available = sum(len(choices) for organs in cells.values() for choices in organs.values())
    if available < count:
        raise SampleFailure("insufficient_eligible")

    chosen: list[int] = []
    by_source: Counter[str] = Counter()
    by_cell: Counter[tuple[str, str, str]] = Counter()
    by_organ: Counter[str] = Counter()
    by_cell_organ: Counter[tuple[tuple[str, str, str], str]] = Counter()
    # Fixed seed + ordinal avoids dependence on Python hash randomization or input order.
    def rank(ordinal: int) -> bytes:
        return hashlib.sha256(f"jev2llm-safe-sample-v1:{ordinal}".encode()).digest()
    for organs in cells.values():
        for ordinals in organs.values():
            ordinals.sort(key=rank, reverse=True)
    while len(chosen) < count:
        source, task, primitive = min(
            (cell for cell, organs in cells.items() if any(organs.values())),
            key=lambda cell: (by_source[cell[0]], by_cell[cell], cell),
        )
        cell = (source, task, primitive)
        organ = min((name for name, ordinals in cells[cell].items() if ordinals),
                    key=lambda name: (by_organ[name], by_cell_organ[cell, name], name))
        ordinal = cells[cell][organ].pop()
        chosen.append(ordinal)
        by_source[source] += 1
        by_cell[cell] += 1
        by_organ[organ] += 1
        by_cell_organ[cell, organ] += 1

    targets = set(chosen)
    if len(targets) != count or not targets <= {ordinal for ordinal, _ in records}:
        raise SampleFailure("selection_invalid")
    return {
        "candidate_count": len(records), "input_unsafe_count": unsafe,
        "excluded_mimic_readmission_count": readmission,
        "eligible_count": available, "selected_count": count,
        "ordinals": sorted(targets),
        "source_counts": dict(sorted(by_source.items())),
        "source_task_primitive_counts": [
            {"source_family": source, "task_type": task, "primitive": primitive, "count": n}
            for (source, task, primitive), n in sorted(by_cell.items())
        ],
        "organ_counts": dict(sorted(by_organ.items())),
    }


def sample(candidate: Path, ledger_dir: Path, count: int = 120) -> dict[str, Any]:
    candidate_path = candidate / "assembly_manifest.json" if candidate.is_dir() else candidate
    _, binding, records, _ = _candidate(candidate_path)
    if binding != _ORIGINAL_BINDING:
        raise SampleFailure("candidate_mismatch")
    return select_ordinals(records, _ledger_rows(ledger_dir, binding, records), count)


def _write_private(path: Path, result: dict[str, Any]) -> None:
    _private_directory(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            raise SampleFailure("private_path_unsafe")
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(orjson.dumps(result, option=orjson.OPT_SORT_KEYS) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline safe ordinal sampling; no API access")
    parser.add_argument("--candidate-assembly", required=True)
    parser.add_argument("--ledger-dir", required=True, help="Existing current-policy private ledger")
    parser.add_argument("--output", required=True, help="New file in an existing 0700 private directory")
    parser.add_argument("--count", type=int, default=120)
    options = parser.parse_args(argv)
    try:
        result = sample(Path(options.candidate_assembly), Path(options.ledger_dir), options.count)
        _write_private(Path(options.output), result)
    except (SampleFailure, BatchFailure) as exc:
        print(orjson.dumps({"error": str(exc)}).decode(), file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error, ValueError, TypeError):
        print('{"error":"private_path_unsafe"}', file=sys.stderr)
        return 2
    print(orjson.dumps({"selected_count": result["selected_count"],
                        "eligible_count": result["eligible_count"]}).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
