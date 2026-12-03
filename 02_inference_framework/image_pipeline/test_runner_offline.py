#!/usr/bin/env python3
"""运行器并发/故障证据测试；全部数据合成，所有 socket 连接被禁止。

可信启动示例（不执行 .pth）:
PYTHONPATH= /usr/local/conda/bin/python -I -S -B -c '
import sys; sys.path[:0]=["/usr/local/conda/lib/python3.10/site-packages", CODE];
import unittest; unittest.main(module="test_runner_offline")'
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error
import zipfile
import tempfile

from PIL import Image
import common
import portable_runner as runner
import request_protocol as protocol
from image_pipeline import process_image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def response(frozen, *, model=protocol.MODEL):
    primitive = frozen["json"]["questions"]["answer"]["type"]
    if primitive == "noul":
        answer = {"type": primitive, "noul": .7}
    elif primitive == "choice":
        answer = {"type": primitive, "choice": "A", "probabilities": {"A": .7, "B": .3}}
    else:
        answer = {"type": primitive, "score": 2.0,
                  "probabilities": {"0": .1, "1": .2, "2": .4, "3": .2, "4": .1}}
    return common.jsonbytes({"model": model, "answers": {"answer": answer}})


def good_transport(task, frozen, notify_stop):
    return {"status": 200, "body": response(frozen), "headers": {"content-type": "application/json"},
            "error": None, "complete": True}


def fixture(directory, *, count=12):
    """真实新协议/原生 parser 合成包，非 mock validate_package。"""
    package = directory / "package"
    package.mkdir()
    for relative in protocol.CODE_FILES:
        source = HERE / relative
        (package / relative).write_bytes(source.read_bytes() if source.exists()
                                          else b"# synthetic fixture; never executed\n")
    (package / "README_ZH.md").write_text("仅合成图像与符号；不含患者、gold或真实响应。\n", encoding="utf-8")
    (package / "requirements.txt").write_text("pydantic==2.11.10\norjson==3.11.9\nPillow==10.2.0\n", encoding="ascii")
    for relative in common.NATIVE_FILES:
        target = package / "src/jev2llm_benchmark" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "src/jev2llm_benchmark" / relative, target)
    schemas = common.native_modules(package / "src")[0]
    criteria = [schemas.NoulCriteria(instructions="Judge synthetic symbol.", condition="symbol is X",
                                    yes_means="X", no_means="not X"),
                schemas.ChoiceCriteria(instructions="Choose synthetic symbol.", options=[
                    schemas.ChoiceOption(id="A", label="X"), schemas.ChoiceOption(id="B", label="Y")]),
                schemas.ScoreCriteria(instructions="Score synthetic symbol.", levels=[
                    schemas.ScoreLevel(value=i, label="ESI" + str(i), description="symbol " + str(i))
                    for i in range(1, 6)])]
    images, tasks = {}, {}
    for case_index in range((count + 2) // 3):
        iid, cid = "i_" + format(case_index + 1, "032x"), "c_" + format(case_index + 1, "032x")
        source = directory / ("synthetic_" + str(case_index) + ".jpg")
        Image.new("L", (400, 300), 50 + case_index % 150).save(source, "JPEG", quality=90)
        relative = "images/" + iid + ".jpg"
        actual = process_image(source, package / relative)
        images[iid] = {"image_id": iid, "path": relative, **actual,
                       "view": "AP" if case_index % 2 else "PA", "case_uids": [cid]}
    for index in range(count):
        criterion = criteria[index % 3]
        image = list(images.values())[index // 3]
        if criterion.kind == "noul":
            wire = {"true": {"answer": "yes", "condition": criterion.condition, "definition": criterion.yes_means},
                    "false": {"answer": "no", "condition_not_satisfied": criterion.condition,
                              "definition": criterion.no_means}}
        elif criterion.kind == "choice":
            wire = {option.id: option.label for option in criterion.options}
        else:
            wire = [level.model_dump(mode="json") for level in criterion.levels]
        state = {"synthetic_symbol": "X", "iteration": index}
        question = {"type": criterion.kind,
                    "instructions": {"task": "Classify synthetic symbol.",
                        "evidence_reference": "Use only the evidence/context at these concrete state paths: `state.synthetic_symbol`."},
                    "criteria": wire}
        unit = "u_" + format(index + 1, "032x")
        tasks[unit] = protocol.project_task({"state": state, "question": question}, unit,
            image["case_uids"][0], image,
            {"primitive": criterion.kind, "criteria": criterion.model_dump(mode="json")})
    (package / "tasks.jsonl").write_bytes(b"".join(common.jsonbytes(task) + b"\n" for task in tasks.values()))
    (package / "image_manifest.jsonl").write_bytes(b"".join(common.jsonbytes(row) + b"\n" for row in images.values()))
    (package / "exclusions.jsonl").write_bytes(b"")
    (package / "smokelist.json").write_bytes(common.jsonbytes(protocol.smoke_units(SimpleNamespace(tasks=tasks, images=images))) + b"\n")
    manifest = {"format": protocol.FORMAT, "profile": "synthetic", "model": protocol.MODEL,
        "endpoint": protocol.ENDPOINT, "task_count": count, "case_count": len(images),
        "image_count": len(images), "arms": {"text_image": count},
        "primitive_counts": dict(Counter(task["parser_metadata"]["primitive"] for task in tasks.values())),
        "max_posts": count, "source_binding": {"fixture_version": "runner-offline-v1"},
        "release": {"status": "blocked", "basis": "synthetic-only"}, "files": {}}
    refresh_manifest(package, manifest)
    return protocol.validate_package(package, allow_fixture=True)


def refresh_manifest(package, manifest=None):
    if manifest is None:
        manifest = common.read_json(package / "manifest.json")
    manifest["files"] = {name: {"sha256": common.hashfile(package / name),
                                "size_bytes": (package / name).stat().st_size}
                         for name in sorted(common.disk_files(package) - {"manifest.json"})}
    (package / "manifest.json").write_bytes(common.jsonbytes(manifest) + b"\n")


class RunnerOfflineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jev-image-runner-test-")
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        for target in ("socket.create_connection", "socket.socket.connect", "socket.socket.connect_ex"):
            guard = mock.patch(target, side_effect=AssertionError("offline_network_forbidden"))
            guard.start()
            self.addCleanup(guard.stop)
        self.pkg = fixture(self.root)
        self.work = self.root / "work"

    def init(self, **kwargs):
        return runner.init_work(self.pkg, self.work, **kwargs)

    def rows(self, table):
        with runner.readonly_db(self.work) as db:
            return [dict(row) for row in db.execute("SELECT * FROM " + table)]

    def reserve_offline(self, unit=None, attempted=True):
        unit = unit or next(iter(self.pkg.tasks))
        with runner._connect(self.work) as db:
            frozen = protocol.freeze_request(self.pkg.tasks[unit], self.pkg)
            row = runner._reserve(self.pkg, self.work, db, unit, frozen)
            runner._request_evidence(self.pkg, self.work, row, frozen)
            if attempted:
                with db:
                    runner._event(db, "attempt", row["reservation_id"])
        return row, frozen

    def test_default32_budget_unique_and_shared_smoke(self):
        initial = self.init()
        self.assertEqual(initial["workers"], 32)
        calls = []
        def transport(task, frozen, notify):
            calls.append(task["unit_id"])
            return good_transport(task, frozen, notify)
        smoke = runner.run_work(self.pkg, self.work, smoke=True, transport=transport)
        self.assertEqual(smoke["valid"], 6)
        full = runner.run_work(self.pkg, self.work, transport=transport)
        self.assertEqual(full["reserved"], 12)
        self.assertEqual(full["valid"], 12)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(runner.run_work(self.pkg, self.work, transport=transport), full)
        self.assertEqual(full["budget_remaining"], 0)

    def test_32_workers_out_of_order(self):
        other = self.root / "parallel"
        other.mkdir()
        self.pkg = fixture(other, count=96)
        self.init()
        barrier, lock = threading.Barrier(32), threading.Lock()
        running, maximum, seen, finished = 0, 0, set(), []
        def transport(task, frozen, notify):
            nonlocal running, maximum
            index = int(task["unit_id"][2:], 16)
            with lock:
                running += 1
                maximum = max(maximum, running)
                seen.add(threading.get_ident())
            if index <= 32:
                barrier.wait(timeout=10)
            time.sleep((33 - index % 32) * .001)
            with lock:
                running -= 1
                finished.append(index)
            return good_transport(task, frozen, notify)
        result = runner.run_work(self.pkg, self.work, transport=transport)
        self.assertEqual((result["valid"], result["reserved"]), (96, 96))
        self.assertEqual(maximum, 32)
        self.assertEqual(len(seen), 32)
        self.assertNotEqual(finished, sorted(finished))
        events = self.rows("events")
        settle_ids = [event["reservation_id"] for event in events if event["kind"] == "settle"]
        self.assertNotEqual(settle_ids, sorted(settle_ids))
        self.assertEqual(runner.verify_work(self.pkg, self.work), result)

    def test_header_stop_drains32_freezes_event_highwater(self):
        other = self.root / "stop"
        other.mkdir()
        self.pkg = fixture(other, count=96)
        self.init()
        barrier, notified = threading.Barrier(32), threading.Event()
        called = []
        lock = threading.Lock()
        def transport(task, frozen, notify):
            index = int(task["unit_id"][2:], 16)
            with lock:
                called.append(index)
            barrier.wait(timeout=10)
            if index == 32:
                notify(429, {"retry-after": "100"})
                notified.set()
                time.sleep(.05)  # deliberately slow/error body; refill must stop now
                return {"status": 429, "body": b"", "headers": {"retry-after": "100"},
                        "error": "response_read_failure", "complete": False}
            self.assertTrue(notified.wait(timeout=10))
            time.sleep(.002 * (index % 5))
            return good_transport(task, frozen, notify)
        result = runner.run_work(self.pkg, self.work, transport=transport)
        self.assertEqual(result["reserved"], 32)
        self.assertEqual((result["valid"], result["unknown"], result["pending"]), (31, 1, 0))
        self.assertEqual(result["stop"]["high_watermark"], 32)
        self.assertEqual(result["stop"]["inflight"], list(range(1, 33)))
        self.assertEqual(sorted(called), list(range(1, 33)))
        events = self.rows("events")
        stop_index = next(i for i, event in enumerate(events) if event["kind"] == "stop")
        self.assertFalse(any(event["kind"] == "reserve" for event in events[stop_index + 1:]))
        self.assertEqual(runner.run_work(self.pkg, self.work, transport=transport), result)

    def test_notify_stop_wins_while_next_request_is_freezing(self):
        self.init(workers=2)
        entered, signaled = threading.Event(), threading.Event()
        original = runner.freeze_request
        def transport(task, frozen, notify):
            self.assertTrue(entered.wait(5))
            notify(401, {})
            signaled.set()
            return {"status": 401, "body": b"", "headers": {}, "error": None, "complete": True}
        # Only patch the scheduling phase, not full validation / initial verify.
        original_reserve = runner._reserve
        def reserve(*args):
            result = original_reserve(*args)
            if result["reservation_id"] == 1:
                counter_holder[0] = True
            return result
        # Count only unreserved scheduling freezes after full initial verification.
        counter_holder = [False]
        def scheduled_freeze(task, pkg):
            if counter_holder[0] and task["unit_id"] == list(self.pkg.tasks)[1]:
                entered.set()
                self.assertTrue(signaled.wait(5))
            return original(task, pkg)
        with mock.patch.object(runner, "_reserve", side_effect=reserve), \
             mock.patch.object(runner, "freeze_request", side_effect=scheduled_freeze):
            result = runner.run_work(self.pkg, self.work, transport=transport)
        self.assertEqual(result["reserved"], 1)
        self.assertEqual(result["stop"]["reason"], "account_or_region_http_401")

    def test_http_error_read_failure_preserves_status_and_stops_before_read(self):
        notified = []
        class Broken:
            code = 401
            status = 401
            headers = {"Content-Type": "application/json", "Authorization": "not-retained"}
            def read(self, amount):
                self_outer.assertEqual(notified, [(401, {"content-type": "application/json"})])
                raise OSError("synthetic stream error")
            def close(self):
                pass
        self_outer = self
        opener = mock.Mock()
        opener.open.side_effect = urllib.error.HTTPError(protocol.ENDPOINT, 401, "synthetic", Broken.headers, Broken())
        frozen = protocol.freeze_request(next(iter(self.pkg.tasks.values())), self.pkg)
        with mock.patch.object(runner.urllib.request, "build_opener", return_value=opener) as build:
            value = runner.post_once({}, frozen, lambda status, headers: notified.append((status, headers)),
                                     key="synthetic-never-a-real-key", timeout=3)
        self.assertEqual(value["status"], 401)
        self.assertEqual(value["error"], "response_read_failure")
        self.assertFalse(value["complete"])
        self.assertEqual(opener.open.call_count, 1)
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, protocol.ENDPOINT)
        self.assertEqual(request.data, frozen["body"])
        self.assertEqual(request.get_header("Typesafe-danger-zone-images"), "true")
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 3)
        self.assertIsInstance(build.call_args.args[1], runner.NoRedirect)
        self.assertEqual(build.call_args.args[0].proxies, {})
        self.assertIsNone(runner.NoRedirect().redirect_request(None, None, 307, None, None, "https://invalid.example"))

    def test_policy_status_and_header_stop_codes(self):
        for status in (401, 402, 403, 451, 429, 307, 400, 422):
            self.assertIsNotNone(runner.blocker(status))
        self.assertEqual(runner.blocker(200, {"X-Error-Code": "quota_exceeded"}), "explicit_account_refusal")
        self.assertEqual(runner.blocker(500, {}, b'{"error":{"code":"policy_violation"}}'), "explicit_policy_refusal")
        self.assertIsNone(runner.blocker(503, {}, b"unavailable"))

    def test_unknown_consumes_and_no_retry_after_restart(self):
        self.init(workers=1)
        calls = []
        def transport(task, frozen, notify):
            calls.append(task["unit_id"])
            raise OSError("synthetic unknown")
        first = runner.run_work(self.pkg, self.work, max_posts=1, transport=transport)
        self.assertEqual((first["reserved"], first["unknown"]), (1, 1))
        second = runner.run_work(self.pkg, self.work, transport=good_transport)
        self.assertEqual((second["valid"], second["unknown"]), (11, 1))
        self.assertEqual(len(calls), 1)

    def test_persistent_budget_limits_and_unique_sql_reservation(self):
        self.init(workers=3, max_posts=7)
        self.assertEqual(runner.run_work(self.pkg, self.work, max_posts=3, transport=good_transport)["reserved"], 3)
        self.assertEqual(runner.run_work(self.pkg, self.work, max_posts=3, transport=good_transport)["reserved"], 6)
        result = runner.run_work(self.pkg, self.work, transport=good_transport)
        self.assertEqual((result["reserved"], result["valid"], result["budget_remaining"]), (7, 7, 0))
        with self.assertRaises(common.PortableError):
            runner.run_work(self.pkg, self.work, max_posts=8, transport=good_transport)
        with runner._connect(self.work) as db:
            unit = list(self.pkg.tasks)[8]
            with self.assertRaises(sqlite3.IntegrityError):
                runner._reserve(self.pkg, self.work, db, unit, protocol.freeze_request(self.pkg.tasks[unit], self.pkg))
        self.assertEqual(runner.verify_work(self.pkg, self.work)["reserved"], 7)

    def test_model_schema_mismatch_stops_without_normalization(self):
        for label, body in (("model", lambda frozen: response(frozen, model="jev-1.14.1")),
                            ("schema", lambda frozen: b'{"model":"jev-1.14.0","answers":{}}'),
                            ("duplicate", lambda frozen: b'{"model":"jev-1.14.0","model":"jev-1.14.0"}')):
            with self.subTest(label=label):
                self.work = self.root / ("work_" + label)
                self.init(workers=1)
                result = runner.run_work(self.pkg, self.work, transport=lambda task, frozen, notify: {
                    "status": 200, "body": body(frozen), "headers": {}, "error": None, "complete": True})
                self.assertEqual((result["reserved"], result["failed"], result["valid"]), (1, 1, 0))
                self.assertIsNotNone(result["stop"])
                self.assertEqual(runner.run_work(self.pkg, self.work, transport=good_transport), result)

    def test_reservation_crash_before_request_and_attempt_is_unknown(self):
        self.init(workers=1)
        original = runner._reserve
        def crash(*args):
            original(*args)
            raise RuntimeError("synthetic crash after commit")
        with mock.patch.object(runner, "_reserve", side_effect=crash):
            with self.assertRaises(RuntimeError):
                runner.run_work(self.pkg, self.work, transport=good_transport)
        pending = runner.verify_work(self.pkg, self.work)
        self.assertEqual((pending["reserved"], pending["pending"], pending["attempted"]), (1, 1, 0))
        resumed = runner.run_work(self.pkg, self.work, max_posts=0, transport=good_transport)
        self.assertEqual((resumed["unknown"], resumed["attempted"], resumed["pending"]), (1, 0, 0))
        self.assertEqual(len(list((self.work / "requests").glob("*.json"))), 1)

    def test_raw_body_without_metadata_crash_unknown_preserves_evidence(self):
        self.init(workers=1)
        original = runner.write_json
        def crash(path, value, **kwargs):
            if Path(path).parent.name == "raw":
                raise RuntimeError("synthetic raw metadata crash")
            return original(path, value, **kwargs)
        with mock.patch.object(runner, "write_json", side_effect=crash):
            with self.assertRaises(RuntimeError):
                runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
        orphan = next((self.work / "raw").glob("*.body"))
        before = orphan.read_bytes()
        self.assertEqual(runner.verify_work(self.pkg, self.work)["pending"], 1)
        result = runner.run_work(self.pkg, self.work, max_posts=0, transport=good_transport)
        self.assertEqual(result["unknown"], 1)
        self.assertEqual(orphan.read_bytes(), before)
        record = common.read_json(next((self.work / "records").glob("*.json")))
        self.assertEqual(record["raw_body_sha256"], common.sha(before))
        self.assertIsNone(record["raw_metadata_sha256"])

    def test_complete_raw_crash_offline_reparse_without_transport(self):
        self.init(workers=1)
        with mock.patch.object(runner, "_settle", side_effect=RuntimeError("synthetic post-meta crash")):
            with self.assertRaises(RuntimeError):
                runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
        self.assertEqual(runner.verify_work(self.pkg, self.work)["pending"], 1)
        no_calls = mock.Mock(side_effect=AssertionError("recovery must not transmit"))
        result = runner.run_work(self.pkg, self.work, max_posts=0, transport=no_calls)
        self.assertEqual((result["valid"], result["unknown"], result["pending"]), (1, 0, 0))
        no_calls.assert_not_called()

    def test_record_before_settle_commit_crash_reuses_record(self):
        self.init(workers=1)
        original = runner._event
        def crash(db, kind, *args, **kwargs):
            if kind == "settle":
                raise RuntimeError("synthetic transaction rollback")
            return original(db, kind, *args, **kwargs)
        with mock.patch.object(runner, "_event", side_effect=crash):
            with self.assertRaises(RuntimeError):
                runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
        path = next((self.work / "records").glob("*.json"))
        before = path.read_bytes()
        self.assertEqual(runner.verify_work(self.pkg, self.work)["pending"], 1)
        result = runner.run_work(self.pkg, self.work, max_posts=0, transport=good_transport)
        self.assertEqual(result["valid"], 1)
        self.assertEqual(path.read_bytes(), before)

    def test_raw_staging_crash_is_kept_and_returned(self):
        self.init(workers=1)
        original = common.os.link
        def crash(source, target, **kwargs):
            if Path(target).suffix == ".body":
                raise OSError("synthetic publish failure")
            return original(source, target, **kwargs)
        with mock.patch.object(common.os, "link", side_effect=crash):
            with self.assertRaises(OSError):
                runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
        pending = runner.verify_work(self.pkg, self.work)
        self.assertEqual(pending["staging_files"], 1)
        parts = {name: common.hashfile(self.work / name) for name in common.staging_files(self.work)}
        result = runner.run_work(self.pkg, self.work, max_posts=0, transport=good_transport)
        self.assertEqual((result["unknown"], result["staging_files"]), (1, 1))
        archive = self.root / "staging-return.zip"
        runner.make_return(self.pkg, self.work, archive)
        with zipfile.ZipFile(archive) as handle:
            for name, digest in parts.items():
                self.assertEqual(common.sha(handle.read("work/" + name)), digest)

    def test_nooverwrite_raw_and_request_tampering(self):
        self.init(workers=1)
        row, frozen = self.reserve_offline()
        config = runner._load_config(self.pkg, self.work)
        value = good_transport({}, frozen, None)
        value.update(elapsed_seconds=.01, finished_utc=common.utc())
        runner._persist_raw(self.pkg, config, self.work, row, value)
        with self.assertRaises(FileExistsError):
            runner._persist_raw(self.pkg, config, self.work, row, value)
        request = self.work / row["request_path"]
        request.write_bytes(request.read_bytes() + b" ")
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work)

    def test_tampered_body_record_schema_and_file_closure_rejected(self):
        self.init(workers=1)
        runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
        body = next((self.work / "raw").glob("*.body"))
        saved = body.read_bytes()
        body.write_bytes(saved + b" ")
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work)
        body.write_bytes(saved)
        extra = self.work / "unexpected.json"
        extra.write_bytes(b"{}")
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work)
        extra.unlink()
        record = next((self.work / "records").glob("*.json"))
        saved_record = record.read_bytes()
        record.write_bytes(saved_record.replace(b'"valid"', b'"failed"'))
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work)
        record.write_bytes(saved_record)
        with sqlite3.connect(self.work / "ledger.sqlite3") as db:
            db.execute("DROP TRIGGER reservation_budget")
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work)

    def test_readonly_verification_wal_and_return_strict_closure(self):
        self.init(workers=2)
        result = runner.run_work(self.pkg, self.work, max_posts=4, transport=good_transport)
        connection = sqlite3.connect(self.work / "ledger.sqlite3")
        self.addCleanup(connection.close)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        with connection:
            # Identical logical update creates committed WAL, not a semantic change.
            connection.execute("UPDATE budget SET used=used WHERE singleton=1")
        self.assertTrue((self.work / "ledger.sqlite3-wal").exists())
        before = runner._inventory(self.work)
        self.assertEqual(runner.verify_work(self.pkg, self.work), result)
        self.assertEqual(before, runner._inventory(self.work))
        output = self.root / "return.zip"
        receipt = runner.make_return(self.pkg, self.work, output)
        self.assertEqual(receipt["summary"], result)
        self.assertEqual(before, runner._inventory(self.work))
        with zipfile.ZipFile(output) as handle:
            names = set(handle.namelist())
            self.assertFalse(any(name.endswith(".jpg") or "-wal" in name or "-shm" in name for name in names))
            manifest = common.decode_json(handle.read("return_manifest.json"))
            self.assertEqual(names, set(manifest["files"]) | {"return_manifest.json"})
            for name, pin in manifest["files"].items():
                data = handle.read(name)
                self.assertEqual({"sha256": common.sha(data), "size_bytes": len(data)}, pin)
            request_name = next(name for name in names if name.startswith("work/requests/"))
            descriptor = common.decode_json(handle.read(request_name))
            self.assertEqual(set(descriptor), {"json", "content_type", "body_sha256", "body_bytes",
                                               "image_hashes", "boundary", "size_estimates"})
            self.assertEqual(descriptor["json"]["model"], protocol.MODEL)
        with self.assertRaises(common.PortableError):
            runner.make_return(self.pkg, self.work, output)
        import verify_delivery
        verification = verify_delivery.verify_return(output, self.root / "extracted-return",
                                                      self.pkg.root, self.pkg.manifest_sha256,
                                                      allow_fixture=True)
        self.assertTrue(isinstance(verification, dict))
        self.assertEqual(before, runner._inventory(self.work))

    def test_verify_does_not_take_executor_lock_or_modify_evidence(self):
        self.init()
        before = runner._inventory(self.work)
        with runner._work_lock(self.work):
            self.assertEqual(runner.verify_work(self.pkg, self.work)["reserved"], 0)
            with self.assertRaises(common.PortableError):
                runner.run_work(self.pkg, self.work, transport=good_transport)
        self.assertEqual(before, runner._inventory(self.work))
        with self.assertRaises(common.PortableError):
            runner.verify_work(self.pkg, self.work, read_only=False)

    def test_credentials_only_formal_run_and_no_network_gate(self):
        original_get = runner.os.environ.get
        reads = []
        def get(name, *args):
            if name == "JEV_API_KEY":
                reads.append(name)
                raise AssertionError("offline credential access forbidden")
            return original_get(name, *args)
        with mock.patch.object(runner.os.environ, "get", side_effect=get):
            self.init()
            runner.run_work(self.pkg, self.work, max_posts=1, transport=good_transport)
            runner.status_work(self.pkg, self.work)
            runner.make_return(self.pkg, self.work, self.root / "offline-return.zip")
            with self.assertRaises(common.PortableError):
                runner.run_work(self.pkg, self.work)  # synthetic / blocked is never a formal run
        self.assertEqual(reads, [])

    def test_controlled_headers_and_credential_redaction(self):
        self.init(workers=1)
        row, frozen = self.reserve_offline()
        config = runner._load_config(self.pkg, self.work)
        fake_key = "synthetic-key-never-from-environment"
        value = {"status": 500, "body": ("echo " + fake_key).encode(),
                 "headers": {"x-request-id": fake_key}, "complete": True, "error": None,
                 "elapsed_seconds": .1, "finished_utc": common.utc()}
        runner._persist_raw(self.pkg, config, self.work, row, value, key=fake_key)
        raw = common.read_json(self.work / row["raw_path"])
        self.assertTrue(raw["redaction_applied"])
        self.assertEqual(raw["original_body_sha256"], common.sha(value["body"]))
        self.assertNotIn(fake_key.encode(), (self.work / row["raw_path"]).read_bytes())
        self.assertNotIn(fake_key.encode(), (self.work / runner._paths(row["unit_id"])[2]).read_bytes())
        self.assertEqual(runner._headers({"Authorization": "forbidden", "Set-Cookie": "forbidden",
                                         "X-Request-ID": "safe\n"}), {"x-request-id": "safe"})
        self.assertEqual(runner.run_work(self.pkg, self.work, max_posts=0, transport=good_transport)["failed"], 1)


if __name__ == "__main__":
    unittest.main()
