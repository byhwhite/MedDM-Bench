"""Conservative operational supervisor; no changes to producer/receipt contracts.

Only this supervisor observes the cooperative lock. Do not run the producer CLI
or legacy controllers concurrently. STOP requests take effect between stages;
they never terminate an in-flight request. No implicit restart after a stop.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

PRODUCER = "jev2llm_benchmark.research_diagnostic_generation_v2"
STATUSES = frozenset({"pending", "generated", "passed", "excluded", "parse_failed",
                      "nonusable", "failed", "input_blocked", "already_attempted",
                      "attempt_unknown", "binding_invalid"})


class StopRun(Exception):
    pass


def parse_result(stdout: str, stage: str, limit: int, workers: int) -> dict:
    """Return only allowlisted aggregates, never arbitrary subprocess output."""
    try:
        result = json.loads(stdout)
        if not isinstance(result, dict):
            raise ValueError
        if result.get("stage") != stage:
            raise ValueError
        for key in ("cards", "selected", "completed", "attempts", "limit", "workers"):
            if type(result.get(key)) is not int or result[key] < 0:
                raise ValueError
        if result["limit"] != limit or result["workers"] != workers:
            raise ValueError
        if not 0 <= result["completed"] <= result["selected"] <= limit:
            raise ValueError
        if type(result.get("circuit_stopped")) is not bool:
            raise ValueError
        counts = result.get("status")
        if not isinstance(counts, dict) or not set(counts) <= STATUSES:
            raise ValueError
        if any(type(v) is not int or v < 0 for v in counts.values()):
            raise ValueError
        if sum(counts.values()) != result["cards"]:
            raise ValueError
        return {k: result[k] for k in ("cards", "selected", "completed", "attempts",
                    "limit", "workers", "stage", "circuit_stopped", "status")}
    except (ValueError, TypeError, KeyError):
        raise StopRun("invalid_stage_result") from None


@contextmanager
def exclusive_lock(ledger: Path):
    path = ledger / "diagnostic-supervisor.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StopRun("another_supervisor_running") from None
        yield
    finally:
        os.close(fd)


def active_producer(ledger: Path) -> bool:
    """Linux preflight guard for direct CLI writers outside the cooperative lock."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if PRODUCER.encode() not in args or b"--ledger-dir" not in args:
                continue
            directory = args[args.index(b"--ledger-dir") + 1].decode()
            target = Path(directory)
            if not target.is_absolute():
                target = (proc / "cwd").resolve() / target
            if target.resolve() == ledger.resolve():
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
    return False


def produce(ledger: Path, stage: str, limit: int, workers: int):
    return subprocess.run(
        [sys.executable, "-m", PRODUCER, "run", "--ledger-dir", str(ledger),
         "--stage", stage, "--limit", str(limit), "--workers", str(workers)],
        capture_output=True, text=True, start_new_session=True,
    )


def run_loop(*, ledger: Path, limit: int, workers: int, max_rounds: int,
             invoke, emit, stop_requested, producer_active=lambda: False) -> str:
    """Injectable transport boundary enables tests without any API requests."""
    for round_number in range(1, max_rounds + 1):
        for stage in ("generate", "screen"):
            if stop_requested():
                return "stop_requested"
            if producer_active():
                return "another_producer_running"
            emit({"event": "stage_start", "round": round_number, "stage": stage})
            result = invoke(ledger, stage, limit, workers)
            if result.returncode != 0:
                emit({"event": "stage_failed", "round": round_number,
                      "stage": stage, "returncode": result.returncode})
                return "stage_nonzero_exit"
            try:
                summary = parse_result(result.stdout, stage, limit, workers)
            except StopRun as exc:
                return str(exc)
            emit({"event": "stage_complete", "round": round_number, **summary,
                  "counts_scope": "producer_end_of_stage_rebuild"})
            if summary["circuit_stopped"]:
                return "circuit_stopped"
            if summary["status"].get("binding_invalid", 0):
                return "binding_invalid"
            if summary["completed"] != summary["selected"]:
                return "incomplete_stage"
            if stop_requested():
                return "stop_requested"
            if stage == "screen":
                counts = summary["status"]
                if not counts.get("pending", 0) and not counts.get("generated", 0):
                    return "schedulable_exhausted"
                if summary["selected"] == 0 and counts.get("generated", 0):
                    return "no_progress_with_screen_work"
            elif summary["selected"] == 0 and summary["status"].get("pending", 0):
                return "no_progress_with_generate_work"
    return "round_limit_reached"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-dir", type=Path, required=True)
    parser.add_argument("--control-dir", type=Path, required=True,
                        help="New owner-only directory; must not exist")
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-rounds", type=int, default=60)
    args = parser.parse_args(argv)
    if not (1 <= args.limit <= 1000 and 4 <= args.workers <= 8 and args.max_rounds > 0):
        parser.error("invalid limits")
    ledger = args.ledger_dir.resolve()
    if not (ledger / "diagnostic.sqlite3").is_file():
        parser.error("ledger not found")
    os.umask(0o077)
    control = args.control_dir.resolve()
    control.mkdir(mode=0o700, exist_ok=False)
    stopping = [False]
    def request_stop(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def emit(event):
        event = {"time_unix": time.time(), "pid": os.getpid(), **event}
        data = json.dumps(event, sort_keys=True) + "\n"
        with (control / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary = control / "status.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, control / "status.json")
        print(data, end="", flush=True)

    emit({"event": "supervisor_start", "limit": args.limit,
          "workers": args.workers, "max_rounds": args.max_rounds})
    try:
        with exclusive_lock(ledger):
            reason = run_loop(ledger=ledger, limit=args.limit, workers=args.workers,
                max_rounds=args.max_rounds, invoke=produce, emit=emit,
                stop_requested=lambda: stopping[0] or (control / "STOP").exists(),
                producer_active=lambda: active_producer(ledger))
    except StopRun as exc:
        reason = str(exc)
    except Exception:
        reason = "supervisor_internal_error"
    emit({"event": "supervisor_stop", "reason": reason})
    return 0 if reason in ("schedulable_exhausted", "stop_requested") else 2


if __name__ == "__main__":
    raise SystemExit(main())
