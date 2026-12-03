"""Frozen mixed research evaluation; no generation, discovery, or live calls by default.

Compose recoverable's durable ledger and atomic publisher without modifying its
loader or schemas. Multi is one question/request with independent Noul answers.
Only --execute can contact Jev; an attempted ordinal is NEVER automatically resent.
Gold is opened only by score. Private provenance is hash-bound but never opened:
source-quote verification belongs to upstream assembly, not model evaluation.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from .. import _json_compat as orjson

from . import recoverable as durable
from .composite import evaluate_composite
from .report import evaluate_records
from ..composite import CompositeItem, parse_research_gold, parse_research_item
from ..privacy import scan_record, scan_text
from ..providers import composite_typesafe as multi
from ..providers import typesafe as single
from ..providers.http import ProviderError, RetryPolicy
from ..review.semantic import _EMBEDDED_IDENTIFIER, _FORBIDDEN_OUTBOUND, _MAX_PAYLOAD_BYTES, _MIMIC_DATE
from ..schemas import BenchmarkItem

RunConfig = durable.RunConfig
RecoverableError = durable.RecoverableError
_require = durable._require
_sha = durable._sha
_json = durable._json
_private_bytes = durable._private_bytes
ledger = durable.ledger
publish_report_version = durable.publish_report_version
_environment_key = durable._environment_key
_network_transport = durable._network_transport
ENDPOINT, MODEL = durable.ENDPOINT, durable.MODEL
POLICY = "frozen-mixed-research-v1"
PARSER_VERSION = "mixed-v1/" + single.PARSER_VERSION + "/" + multi.PARSER_VERSION
NORMALIZATION = "mixed-v1/" + single.SCORE_NORMALIZATION + "/independent-noul-exact"
# Public observations are allowed; full source reports, provenance and answer
# annotations are not. These checks supplement (not replace) upstream masking.
_PUBLIC_STATE = frozenset({
    "case", "summary", "passage", "clinical", "early_evidence", "observations", "target",
    "evidence_span", "context", "window", "chief_complaints", "early_medications",
    "early_procedures", "early_laboratory_results", "early_vital_signs", "early_timeline",
    "observation_window_hours", "prediction_horizon_days",
})
_PRIVATE_FIELD = re.compile(
    r"(?:source_report|full_report|private|gold|correct_option_ids|option_support|"
    r"source_quote|rule_output|provenance|reference_answer|diagnosis_link|known_diagnosis_labels)", re.I)


@dataclass
class Snapshot:
    items: list[BenchmarkItem | CompositeItem]
    payloads: list[dict[str, Any]]
    hashes: list[str]
    input_hashes: list[str]
    binding: dict[str, Any]
    gold_path: Path
    linked_ids: frozenset[str]


def check_payload(payload: Mapping[str, Any], item: BenchmarkItem | CompositeItem, model: str) -> None:
    """Gold-free outbound guard; do not silently strip observations or repair input."""
    single.validate_typesafe_payload(payload)
    expected = [option.id for option in item.criteria.options] if isinstance(item, CompositeItem) else ["answer"]
    _require(payload["model"] == model and list(payload["questions"]) == expected, "unsafe_payload")
    _require(isinstance(payload["state"], dict) and set(payload["state"]) <= _PUBLIC_STATE, "unsafe_payload")
    def public_keys(value: Any) -> bool:
        if isinstance(value, Mapping):
            return all(not _PRIVATE_FIELD.search(str(key)) and public_keys(child) for key, child in value.items())
        if isinstance(value, list):
            return all(public_keys(child) for child in value)
        return True
    _require(public_keys(payload), "unsafe_payload")
    text = orjson.dumps(payload).decode()
    _require(len(text.encode()) <= _MAX_PAYLOAD_BYTES and not _EMBEDDED_IDENTIFIER.search(text)
             and not _FORBIDDEN_OUTBOUND.search(text), "unsafe_payload")
    source = item.metadata.source_family.value
    findings = scan_record(payload) + scan_text(text)
    _require(not [finding for finding in findings if not (source == "pmc_patients" and finding.code == "date")], "unsafe_payload")
    _require(source != "mimic" or not _MIMIC_DATE.search(text), "unsafe_payload")
    _require(all(value not in text for value in (item.item_id, item.metadata.provenance_ref, item.metadata.cluster_id)), "unsafe_payload")


def load_sample(config: RunConfig, *, allow_generated: bool = False) -> Snapshot:
    """Read pinned manifest + public items only. Bind private/gold declared hashes."""
    try:
        raw = _private_bytes(config.sample_manifest)
        _require(_sha(raw) == config.manifest_sha256, "manifest_binding_mismatch")
        manifest = orjson.loads(raw)
        _require(isinstance(manifest, dict) and manifest.get("research_only") is True
                 and manifest.get("release_ready") is False)
        _require(manifest.get("model", config.model) == config.model, "request_binding_mismatch")
        _require(manifest.get("endpoint", ENDPOINT) == ENDPOINT, "request_binding_mismatch")
        outputs = manifest.get("outputs")
        _require(isinstance(outputs, dict))
        paths = {}
        for role in ("items", "gold", "private"):
            entry = outputs.get(role)
            _require(isinstance(entry, dict) and entry.get("filename") in {f"{role}.jsonl", f"{role}.jsonl.gz"}
                     and isinstance(entry.get("sha256"), str) and durable.HEX.fullmatch(entry["sha256"]))
            paths[role] = config.sample_manifest.parent / entry["filename"]
        data = _private_bytes(paths["items"])
        _require(_sha(data) == outputs["items"]["sha256"], "input_binding_mismatch")
        lines = durable._decompress_lines(data, paths["items"])
        items = [parse_research_item(line) for line in lines]
        ids = [item.item_id for item in items]
        coverage = manifest.get("coverage", {})
        _require(isinstance(coverage, dict))
        count = manifest.get("sample_count", coverage.get("selected_count"))
        _require(type(count) is int and count == len(items) == len(set(ids)) and count > 0)
        _require(_sha("\n".join(sorted(ids)).encode()) == manifest.get("selected_item_ids_sha256"), "input_binding_mismatch")
        for role in paths:
            _require("count" not in outputs[role] or type(outputs[role]["count"]) is int and outputs[role]["count"] == count)
        linked = manifest.get("report_linked_diagnostic_item_ids", [])
        _require(isinstance(linked, list) and all(isinstance(value, str) for value in linked)
                 and len(linked) == len(set(linked)) and set(linked) <= set(ids))
        linked_ids = frozenset(linked) | frozenset(item.item_id for item in items
            if isinstance(item, CompositeItem) and item.research_kind == "report_linked_diagnostic")
        _require(all(item.task_type.value == "diagnosis" for item in items if item.item_id in linked_ids))
        declared_linked = coverage.get("report_linked_diagnostic_count", manifest.get("report_linked_diagnostic_count"))
        _require(declared_linked is None or type(declared_linked) is int and declared_linked == len(linked_ids), "input_binding_mismatch")
        adapter = single.TypeSafeJevAdapter(model=config.model, mock=True)
        payloads = [multi.composite_request(item, model=config.model) if isinstance(item, CompositeItem)
                    else adapter.request_payload(item) for item in items]
        for item, payload in zip(items, payloads):
            check_payload(payload, item, config.model)
        # post_json uses these EXACT bytes (unsorted), including question order.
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
            **{role + "_sha256": outputs[role]["sha256"] for role in paths},
            "model": config.model, "endpoint": ENDPOINT, "endpoint_sha256": _sha(ENDPOINT.encode()),
            "selected_count": count, "request_hash_mode": mode,
            "request_hashes_sha256": _sha(_json(hashes)),
            "receipt_versions": {"legacy": single.RECEIPT_VERSION, "multiselect": multi.RECEIPT_VERSION},
            "report_linked_diagnostic_count": len(linked_ids),
            "report_linked_diagnostic_ids_sha256": _sha(_json(sorted(linked_ids))),
            "diagnostic_flags_basis": "manifest_ids_or_item_research_kind",
            "private_evidence_verified": False,
        }
        _require(_private_bytes(config.sample_manifest) == raw and _private_bytes(paths["items"]) == data, "input_binding_mismatch")
        return Snapshot(items, payloads, hashes, [_sha(line) for line in lines], binding, paths["gold"], linked_ids)
    except RecoverableError:
        raise
    except Exception:
        raise RecoverableError("input_invalid") from None


def _load_for_ledger(config: RunConfig, db: sqlite3.Connection) -> Snapshot:
    frozen = durable._binding(db)
    snapshot = load_sample(config, allow_generated=frozen.get("request_hash_mode") == "prepare-frozen-exact-v1")
    durable._verify(db, snapshot)
    return snapshot


def prepare(config: RunConfig) -> dict[str, Any]:
    snapshot = load_sample(config, allow_generated=config.freeze_generated_requests)
    with ledger(config, create=True) as db:
        binding = _json(snapshot.binding)
        with db:
            db.executemany("INSERT INTO meta VALUES (?,?)", [("binding", binding.decode()), ("binding_sha256", _sha(binding))])
            db.executemany("INSERT INTO requests VALUES (?,?,?)", [(index + 1, request, source)
                for index, (request, source) in enumerate(zip(snapshot.hashes, snapshot.input_hashes))])
        result = durable._summary(db, len(snapshot.items))
    durable._fsync_dir(config.run_directory)
    return {"mode": "prepare", "network_requests": 0, "binding_sha256": _sha(binding), **result}


def _parse_all(db: sqlite3.Connection, snapshot: Snapshot) -> int:
    source_digest = durable._snapshot_sha(db)
    outcomes = []
    for ordinal, text, _, transport_error, _, _ in durable._receipt_rows(db):
        response_json = normalization = None
        error = transport_error
        if error is None:
            try:
                item = snapshot.items[ordinal - 1]
                receipt = orjson.loads(text)
                if isinstance(item, CompositeItem):
                    response = multi.parse_composite_receipt(item, receipt, expected_model=snapshot.binding["model"])
                    normalization = "independent-noul-exact-v1"
                else:
                    parsed, normalization = single.parse_typesafe_receipt(item, receipt, expected_model=snapshot.binding["model"])
                    response = parsed.model_dump(mode="json")
                response_json = _json(response).decode()
            except ProviderError as exc:
                error = exc.error_code if exc.error_code in durable.ERROR_CODES else "response_invalid"
            except Exception:
                error = "internal_failure"
        outcomes.append((ordinal, "failed" if error else "done", response_json, error, normalization))
    version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM parse_versions").fetchone()[0]
    with db:
        db.execute("INSERT INTO parse_versions VALUES (?,?,?,?,?)", (version, PARSER_VERSION, NORMALIZATION, source_digest, _sha(_json(outcomes))))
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
        consecutive_failures = 0
        for index, (item, payload) in enumerate(zip(snapshot.items, snapshot.payloads)):
            ordinal = index + 1
            if ordinal in attempted:
                continue
            if limit is not None and new_attempts >= limit or time.monotonic() - started_run >= max_seconds:
                break
            if key is None:
                key = _environment_key()
            check_payload(payload, item, config.model)
            _require(_sha(orjson.dumps(payload)) == snapshot.hashes[index], "request_binding_mismatch")
            with db:
                db.execute("INSERT INTO attempts VALUES (?,?)", (ordinal, snapshot.hashes[index]))
            new_attempts += 1
            started = time.monotonic()
            receipt = error = status_code = None
            try:
                envelope = transport(ENDPOINT, payload, headers={"Authorization": "Bearer " + key},
                                     timeout=config.timeout, retry=RetryPolicy(max_attempts=1))
                projector = multi.project_composite_receipt if isinstance(item, CompositeItem) else single.project_typesafe_receipt
                receipt = projector(item, envelope)
            except ProviderError as exc:
                status_code = exc.status_code if type(exc.status_code) is int and 100 <= exc.status_code <= 599 else None
                error = "response_decode_failure" if exc.error_code == "response_decode_failure" else (
                    "http_failure" if status_code is not None else "transport_unknown")
            except Exception:
                error = "transport_unknown"
            # Commit projection BEFORE any semantic parsing. BaseException leaves pending.
            durable._store_receipt(db, ordinal, receipt, error, status_code, max(0, round((time.monotonic() - started) * 1000)))
            consecutive_failures = consecutive_failures + 1 if error else 0
            if status_code in (400, 401, 402, 403, 404, 422, 429, 529) or consecutive_failures >= 3:
                stop_reason = "provider_check_required"
                break
        version = _parse_all(db, snapshot) if new_attempts else None
        result = durable._summary(db, len(snapshot.items))
    return {"mode": "execute", "new_attempts": new_attempts, "stop_reason": stop_reason,
            "created_parse_version": version, **result}


def reparse(config: RunConfig) -> dict[str, Any]:
    with ledger(config) as db:
        snapshot = _load_for_ledger(config, db)
        version = _parse_all(db, snapshot)
        result = durable._summary(db, len(snapshot.items))
    return {"mode": "reparse", "network_requests": 0, "created_parse_version": version, **result}


def status(config: RunConfig) -> dict[str, Any]:
    with ledger(config, readonly=True) as db:
        snapshot = _load_for_ledger(config, db)
        return {"mode": "status", "network_requests": 0, **durable._summary(db, len(snapshot.items))}


def score(config: RunConfig, *, parse_version: int | None = None,
          score_correctness: str | None = None, score_tolerance: float | None = None) -> dict[str, Any]:
    with ledger(config, readonly=True) as db:
        snapshot = _load_for_ledger(config, db)
        version = parse_version if parse_version is not None else db.execute("SELECT MAX(version) FROM parse_versions").fetchone()[0]
        _require(type(version) is int and version > 0, "parse_version_missing")
        meta = db.execute("SELECT parser_version,normalization_version,snapshot_sha256,outcomes_sha256 FROM parse_versions WHERE version=?", (version,)).fetchone()
        _require(meta is not None, "parse_version_missing")
        _require(meta[2] == durable._snapshot_sha(db), "ledger_binding_mismatch")
        outcomes = db.execute("SELECT ordinal,status,response_json,error_code,normalization_version FROM parse_outcomes WHERE version=? ORDER BY ordinal", (version,)).fetchall()
        _require(_sha(_json(outcomes)) == meta[3], "ledger_binding_mismatch")
        data = _private_bytes(snapshot.gold_path)
        _require(_sha(data) == snapshot.binding["gold_sha256"], "input_binding_mismatch")
        try:
            gold = [parse_research_gold(line) for line in durable._decompress_lines(data, snapshot.gold_path)]
            _require(len(gold) == len(snapshot.items) and all(item.item_id == truth.item_id
                and item.criteria.kind == truth.answer.kind for item, truth in zip(snapshot.items, gold)), "gold_join_mismatch")
            predictions = {ordinal: orjson.loads(text) for ordinal, state, text, _, _ in outcomes if state == "done"}
            legacy_items, legacy_gold, legacy_predictions = [], [], []
            multi_items, multi_gold, multi_predictions = [], {}, {}
            diagnostic_flags = []
            for ordinal, (item, truth) in enumerate(zip(snapshot.items, gold), 1):
                if isinstance(item, CompositeItem):
                    multi_items.append(item)
                    multi_gold[item.item_id] = truth
                    if ordinal in predictions:
                        multi_predictions[item.item_id] = predictions[ordinal]
                else:
                    legacy_items.append(item)
                    legacy_gold.append(truth)
                    if ordinal in predictions:
                        legacy_predictions.append({"item_id": item.item_id, "response": predictions[ordinal]})
                if item.task_type.value == "diagnosis":
                    # Ordinal joins back to the pinned input; never publish clinical text.
                    diagnostic_flags.append({"ordinal": ordinal, "report_linked_diagnostic": item.item_id in snapshot.linked_ids})
            legacy_metrics = evaluate_records(legacy_items, legacy_gold, legacy_predictions,
                score_correctness=score_correctness, score_tolerance=score_tolerance)
            legacy_metrics.pop("missing_prediction_ids", None)
            multi_metrics = evaluate_composite(multi_items, multi_gold, multi_predictions)
            # The shared publisher requires JSON string object keys, while the
            # pure scorer returns integer cardinality histogram keys.
            for name in ("gold_cardinality_all_selected", "predicted_cardinality_valid"):
                multi_metrics[name] = {str(key): value for key, value in multi_metrics[name].items()}
        except RecoverableError:
            raise
        except Exception:
            raise RecoverableError("input_invalid") from None
        totals = {"selected": legacy_metrics["overall"]["selected_count"] + multi_metrics["selected"],
                  "valid": legacy_metrics["overall"]["valid_count"] + multi_metrics["valid"],
                  "missing": legacy_metrics["overall"]["missing_count"] + multi_metrics["missing"]}
        _require(totals["selected"] == len(snapshot.items) == totals["valid"] + totals["missing"], "report_invalid")
        result = {"research_only": True, "release_ready": False, "gold_sent_to_model": False,
                  "private_sent_to_model": False, "private_evidence_verified": False,
                  **durable._summary(db, len(snapshot.items), parse_version=version),
                  "totals": totals, "missing_scope": "all_selected_without_valid_parse_including_failed_pending_unattempted",
                  "legacy": legacy_metrics, "multiselect": multi_metrics,
                  "diagnostic_flags": diagnostic_flags, "report_linked_diagnostic_count": len(snapshot.linked_ids),
                  "diagnostic_flags_basis": "manifest_ids_or_item_research_kind"}
        metadata = {**snapshot.binding, "parse_version": version, "parser_version": meta[0], "normalization_version": meta[1],
                    "receipt_snapshot_sha256": meta[2], "parse_outcomes_sha256": meta[3],
                    "legacy_scoring_version": legacy_metrics["scoring_version"], "mixed_report_version": POLICY}
    path = publish_report_version(config.run_directory / "reports", result, metadata=metadata)
    return {"mode": "score", "network_requests": 0, "report_path": str(path), "parse_version": version}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "execute", "reparse", "score", "status"):
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--sample-manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--freeze-generated-requests", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-seconds", type=float, default=480.0)
    parser.add_argument("--parse-version", type=int)
    parser.add_argument("--score-correctness", choices=("argmax", "tolerance"))
    parser.add_argument("--score-tolerance", type=float)
    args = parser.parse_args(argv)
    try:
        _require(not args.freeze_generated_requests or args.prepare, "configuration_invalid")
        config = RunConfig(args.sample_manifest, args.manifest_sha256, args.run_directory,
                           model=args.model, freeze_generated_requests=args.freeze_generated_requests)
        if args.prepare:
            result = prepare(config)
        elif args.execute:
            result = execute(config, limit=args.limit, max_seconds=args.max_seconds)
        elif args.reparse:
            result = reparse(config)
        elif args.score:
            result = score(config, parse_version=args.parse_version, score_correctness=args.score_correctness, score_tolerance=args.score_tolerance)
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
