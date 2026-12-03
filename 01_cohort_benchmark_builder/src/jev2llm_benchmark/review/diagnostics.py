"""Offline, aggregate-only diagnostics for rejected semantic-review inputs.

No API, cache, ledger, raw sample, identifier, or exception text is emitted. This
module never substitutes its explanation for the reviewer's actual privacy gate.
Run with ``python -m jev2llm_benchmark.review.diagnostics --manifest PATH``.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .. import _json_compat as orjson
from pydantic import ValidationError

from ..privacy import scan_record, scan_text
from ..providers.http import ProviderError
from ..schemas import BenchmarkItem
from . import semantic
from .batch import BatchFailure, _gold_join, _manifest, _records

# These are the complete public vocabulary. Never include fields, matches, paths,
# provider messages, or arbitrary values supplied by the records in the result.
_CODES = frozenset({"ok", "input_invalid", "size", "shape", "privacy_date",
                    "privacy_id", "privacy_other", "forbidden_field", "unknown"})
_ID_FINDINGS = frozenset({"account_id", "mrn", "sensitive_key"})


class DiagnosticFailure(Exception):
    """Failure with a constant, public-safe code."""


def _text(value: Any, limit: int) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "shape"
    if len(value) > limit:
        return "size"
    return None


def _scalar(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip() and len(value) <= 160:
            return None
        return _text(value, 160)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "shape"
    return "size" if abs(value) > 1_000_000 else None


def _state_reason(item: BenchmarkItem, family: str) -> str | None:
    """Mirror _selected_state's bounds in evaluation order; do not export state."""
    state = item.state
    selected = False
    if family == "pmc_patients":
        for key in sorted(semantic._PMC_TEXT):
            if key in state:
                selected = True
                reason = _text(state[key], 8000 if key == "passage" else 600)
                if reason:
                    return reason
    else:
        context = state.get("admission_context")
        if context is not None:
            if not isinstance(context, dict):
                return "shape"
            selected = True
            for key in sorted(semantic._CONTEXT_FIELDS & context.keys()):
                reason = _text(context[key], 100)
                if reason:
                    return reason
        for key in sorted(semantic._WINDOW_FIELDS):
            if key in state:
                selected = True
                value = state[key]
                reason = _scalar(value)
                if reason:
                    return reason
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    return "shape"
                if value < 0 or value > 10000:
                    return "size"
        for key in sorted(semantic._LIST_FIELDS):
            if key in state:
                selected = True
                values = state[key]
                if not isinstance(values, list):
                    return "shape"
                if len(values) > 30:
                    return "size"
                for value in values:
                    reason = _text(value, 160)
                    if reason:
                        return reason
        for key, allowed in semantic._STRUCTURED_FIELDS.items():
            if key in state:
                selected = True
                rows = state[key]
                if not isinstance(rows, list):
                    return "shape"
                if len(rows) > 30:
                    return "size"
                for row in rows:
                    if not isinstance(row, dict) or not row or not set(row) <= allowed:
                        return "shape"
                    for value in row.values():
                        reason = _scalar(value)
                        if reason:
                            return reason
    return None if selected else "shape"


def _privacy_reason(item: BenchmarkItem, family: str) -> str:
    """Classify only gates witnessed on the same allowlisted projection.

    A failure not conclusively attributable from local checks remains unknown.
    Multiple different findings are ambiguous rather than arbitrarily assigned.
    """
    state = semantic._selected_state(item, family)
    criteria = item.criteria.model_dump(mode="json", exclude_none=True)
    user = {"question": item.question, "state": state, "criteria": criteria}
    content = orjson.dumps(user).decode("utf-8")
    # The actual gate checks size before text/privacy. A user projection already
    # over the cap therefore has an unambiguous first failing gate.
    if len(orjson.dumps(user)) > semantic._MAX_PAYLOAD_BYTES:
        return "size"
    findings = {f.code for f in scan_text(content)}
    findings.update(f.code for f in scan_record(user))
    reasons: set[str] = set()
    for code in findings:
        if code == "date" and family == "mimic":
            reasons.add("privacy_date")
        elif code in _ID_FINDINGS:
            reasons.add("privacy_id")
        else:
            reasons.add("privacy_other")
    if semantic._EMBEDDED_IDENTIFIER.search(content):
        reasons.add("privacy_id")
    if semantic._FORBIDDEN_OUTBOUND.search(content):
        reasons.add("forbidden_field")
    if family == "mimic" and semantic._MIMIC_DATE.search(content):
        reasons.add("privacy_date")
    return next(iter(reasons)) if len(reasons) == 1 else "unknown"


def _explain(item: BenchmarkItem, family: str) -> str:
    if family not in ("mimic", "pmc_patients"):
        return "shape"
    reason = _state_reason(item, family)
    if reason:
        return reason
    reason = _text(item.question, 500 if family == "mimic" else 800)
    if reason:
        return reason
    if family == "mimic" and ("\n" in item.question or "?" not in item.question):
        return "shape"
    if len(orjson.dumps(item.criteria.model_dump(mode="json", exclude_none=True))) > 6000:
        return "size"
    return _privacy_reason(item, family)


def diagnose(*, manifest: str | Path, limit: int | None = None) -> dict[str, Any]:
    """Verify a restricted release and count true reviewer rejections offline.

    Gold is optional for source releases; if declared, it must pass the complete
    local join. Neither gold nor individual records are returned or persisted.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise DiagnosticFailure("configuration_invalid")
    manifest_path = Path(manifest)
    try:
        digest, shards = _manifest(manifest_path)
        manifest_bytes = manifest_path.read_bytes()
        if hashlib.sha256(manifest_bytes).hexdigest() != digest:
            raise DiagnosticFailure("manifest_invalid")
        raw_manifest = orjson.loads(manifest_bytes)
        if not isinstance(raw_manifest, dict) or not isinstance(raw_manifest.get("shards"), dict):
            raise DiagnosticFailure("manifest_invalid")
        if "gold" in raw_manifest["shards"]:
            _gold_join(manifest_path, digest, shards)
        selected = min(sum(n for _, n in shards), limit) if limit is not None else sum(n for _, n in shards)
        reviewer = semantic.SemanticReviewer(
            base_url="https://offline.invalid/v1", model="offline-review", mock=True,
            transport=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("offline only")),
        )
        counts: Counter[str] = Counter()
        for ordinal, raw in _records(shards):
            if ordinal > selected:
                break
            try:
                if raw is None:
                    counts["input_invalid"] += 1
                    continue
                item = BenchmarkItem.model_validate(raw)
            except (ValidationError, ValueError, TypeError):
                counts["input_invalid"] += 1
                continue
            family = item.metadata.source_family.value
            try:
                reviewer.request_payload(item, source_family=family)
            except ProviderError as exc:
                if exc.error_code != "review.input_unsafe":
                    counts["unknown"] += 1
                else:
                    try:
                        explanation = _explain(item, family)
                        counts[explanation if explanation in _CODES else "unknown"] += 1
                    except Exception:
                        counts["unknown"] += 1
            except Exception:
                counts["unknown"] += 1
            else:
                counts["ok"] += 1
        return {"total": selected, "accepted": counts["ok"],
                "rejected": selected - counts["ok"],
                "reasons": {key: counts[key] for key in sorted(_CODES - {"ok"}) if counts[key]}}
    except (BatchFailure, OSError, ValueError, TypeError, KeyError, orjson.JSONDecodeError):
        raise DiagnosticFailure("manifest_invalid") from None


class _SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise DiagnosticFailure("configuration_invalid")


def main(argv: list[str] | None = None) -> int:
    parser = _SafeParser(description="Offline aggregate-only review input diagnostics")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int)
    try:
        options = parser.parse_args(argv)
        result = diagnose(manifest=options.manifest, limit=options.limit)
    except DiagnosticFailure as exc:
        print(orjson.dumps({"error": str(exc)}).decode(), file=sys.stderr)
        return 2
    except Exception:
        print('{"error":"internal_failure"}', file=sys.stderr)
        return 2
    print(orjson.dumps(result, option=orjson.OPT_SORT_KEYS).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
