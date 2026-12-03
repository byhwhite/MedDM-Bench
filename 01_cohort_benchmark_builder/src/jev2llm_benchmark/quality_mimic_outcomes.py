"""Explicit offline structured death-outcome verification; never clinical inference.

The caller loads/pins baseline item/gold/private JSON and supplies the historical
HMAC key in memory. No key discovery, network, subprocess, database, or writes.
Only opt-in admissions scans are performed. Archive checksums are NOT historical
producer pins. Results contain baseline item IDs and fixed codes, never original
IDs, dates, narrative, source labels, or key material. This verifies outcome
labels only, NOT public observations, organ selection, or clinical predictability.
"""
from __future__ import annotations

import csv
from datetime import timedelta
import gzip
import hashlib
import hmac
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

ARCHIVE_ADMISSIONS_SHA256 = "a9584ed88e9ed664a2f66f86a5cf9fd175c8bb0af50e3b6115598b19e978384e"
DEPENDENCY_PATHS = ("quality_mimic_outcomes.py", "mimic/cohort.py", "mimic/templates.py", "mimic/candidates.py")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"mimic-[a-p]{24}\Z")
_RECORD = re.compile(r"sha256:[a-p]{64}\Z")
_COLUMNS = frozenset({"subject_id", "hadm_id", "admittime", "dischtime", "deathtime",
                      "discharge_location", "hospital_expire_flag"})
POLICY = "outcome.in_hospital_death"
RULE = "mimic.outcome.in_hospital_death"
VERSION = "mimic-gold-policy-4.3.0"
QUESTION = "Based on the first observation_window_hours, will the admission end in in-hospital death?"
CRITERIA = {"kind": "noul", "instructions": "Judge one explicitly defined binary outcome.",
            "condition": "The admission has a recorded in-hospital death outcome.",
            "yes_means": "In-hospital death occurred.", "no_means": "In-hospital death did not occur."}
WINDOW = {"anchor": "admission", "observation_end": "hospital_discharge"}
CENSORING = {"status": "complete", "basis": "admission_disposition"}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex(value) -> bool:
    return type(value) is str and _HEX.fullmatch(value) is not None


def _token(key: bytes, *parts: str, length: int = 64) -> str:
    digest = hmac.new(key, "\x1f".join(parts).encode(), hashlib.sha256).hexdigest()
    return "".join(chr(ord("a") + int(c, 16)) for c in digest[:length])


def _contract(bundle: dict) -> str | None:
    item, gold, private = bundle["item"], bundle["gold"], bundle["private"]
    meta, state, loc = item.get("metadata", {}), item.get("state", {}), private.get("locator", {})
    if not all(type(x) is dict for x in (meta, state, loc)):
        return "invalid_contract"
    if (item.get("primitive") != "noul" or item.get("task_type") != "prognosis_outcome"
            or item.get("question") != QUESTION or item.get("criteria") != CRITERIA
            or meta.get("source_family") != "mimic" or private.get("source_family") != "mimic"
            or meta.get("generation_method") != "mimic_deterministic_v4_3"
            or meta.get("gold_grade") != "G2" or gold.get("grade") != "G2"
            or state.get("observation_window_hours") != 24
            or type(state.get("observation_window_hours")) not in (int, float)
            or loc.get("task_type") != "prognosis_outcome"
            or loc.get("scenario") != "in_hospital_death" or loc.get("template_id") != POLICY
            or private.get("observation_window") != WINDOW or private.get("censoring") != CENSORING):
        return "outcome_contract_mismatch"
    if (gold.get("item_id") != item["item_id"] or private.get("item_id") != item["item_id"]
            or meta.get("provenance_ref") != private.get("provenance_ref")):
        return "baseline_identity_mismatch"
    for record in (private, gold):
        if (record.get("policy_id"), record.get("rule_id"), record.get("rule_version")) != (POLICY, RULE, VERSION):
            return "rule_contract_mismatch"
    try:
        digest = _sha(json.dumps(state, sort_keys=True, ensure_ascii=False).encode())
    except (ValueError, TypeError, UnicodeError):
        return "public_state_hash_mismatch"
    if private.get("content_sha256") != digest:
        return "public_state_hash_mismatch"
    answer = gold.get("answer", {})
    rule = private.get("rule_output", {})
    if (type(answer) is not dict or type(rule) is not dict or answer.get("kind") != "noul"
            or type(answer.get("label")) is not bool or type(answer.get("probability")) not in (int, float)
            or answer["probability"] != float(answer["label"])
            or type(rule.get("target")) is not bool or rule.get("ambiguous") is not False
            or rule != gold.get("rule_output") or rule["target"] != answer["label"]):
        return "baseline_label_contract_mismatch"
    if private.get("source_fact_hashes") != [_sha(f"hospital_expire={answer['label']}".encode())]:
        return "source_fact_hash_mismatch"
    return None


def _source_result(bundle: dict, raw: dict[str, str], key: bytes) -> str:
    # Reuse the exact producer parsing behavior, including 0/1-only flags.
    from .mimic.cohort import parse_datetime, parse_hospital_expire
    item, private = bundle["item"], bundle["private"]
    subject, admission = raw["subject_id"].strip(), raw["hadm_id"].strip()
    if not subject or not admission:
        return "source_identity_mismatch"
    meta = item["metadata"]
    if (private.get("source_cluster_id") != "sha256:" + _token(key, "cluster", subject)
            or meta.get("cluster_id") != "mimic-cluster-" + _token(key, subject, length=32)
            or item["item_id"] != "mimic-" + _token(key, subject, admission, "prognosis_outcome", "in_hospital_death", POLICY, length=24)
            or private.get("provenance_ref") != "mimic-prov-" + _token(key, "provenance", admission, "prognosis_outcome", POLICY, "in_hospital_death", length=40)):
        return "source_identity_mismatch"
    admitted, discharged, death = (parse_datetime(raw[name]) for name in ("admittime", "dischtime", "deathtime"))
    # Fail closed on malformed nonempty times even where producer treated them
    # as missing; never certify a negative from an undecodable death timestamp.
    if (admitted is None or discharged is None or (raw["deathtime"].strip() and death is None)
            or any(t is not None and t.tzinfo is not None for t in (admitted, discharged, death))):
        return "source_timestamp_invalid"
    end = admitted + timedelta(hours=24)
    if discharged <= end:
        return "source_window_ineligible"
    expired = parse_hospital_expire(raw["hospital_expire_flag"])
    disposition = raw["discharge_location"].strip().casefold()
    if (expired is None or disposition == "died" and expired is False
            or disposition in {"home", "home health care"} and expired is True
            or death is not None and (expired is False or death <= end or death > discharged)
            or expired is True and death is None):
        return "source_outcome_ineligible"
    valid = (expired is False and death is None and disposition != "died"
             or expired is True and death is not None and end < death <= discharged)
    if not valid:
        return "source_outcome_ineligible"
    if expired is not bundle["gold"]["answer"]["label"]:
        return "source_label_mismatch"
    return "verified_structured_death_outcome"


def verify_mimic_death_outcomes(bundles: Sequence[Mapping[str, Any]], *,
        admissions_path: str | Path, expected_admissions_sha256: str,
        provenance_key: str, expected_dependency_sha256: Mapping[str, str],
        baseline_manifest_sha256: str, allow_scan: bool = False) -> dict[str, Any]:
    """Verify explicitly selected, caller-pinned item/gold/private JSON triplets.

    Caller MUST independently validate baseline files against the manifest before
    passing bundles; baseline_manifest_sha256 is an audit reference, NOT a check
    performed here. expected_admissions_sha256 is an archive checksum pin, NOT
    a claim of historical source provenance. expected_dependency_sha256 must pin
    all DEPENDENCY_PATHS relative to this package (including this implementation).
    Each record result contains only validated baseline item_id/status/reason.
    Missing matches or duplicate matched admissions fail the entire batch closed.
    Configuration, I/O, schema, or before/after pin failures raise fixed-code
    ValueError without source paths/values. Never pass this function real keys
    through command-line arguments; use an authorized local in-memory caller.
    """
    if allow_scan is not True:
        raise ValueError("mimic_source_scan_requires_opt_in")
    if (not _hex(expected_admissions_sha256) or not _hex(baseline_manifest_sha256)
            or type(provenance_key) is not str or len(provenance_key) < 16
            or not isinstance(expected_dependency_sha256, Mapping)
            or set(expected_dependency_sha256) != set(DEPENDENCY_PATHS)
            or any(not _hex(v) for v in expected_dependency_sha256.values())):
        raise ValueError("invalid_verification_configuration")
    try:
        key = provenance_key.encode("utf-8")
        frozen = json.loads(json.dumps(bundles, allow_nan=False))
    except (ValueError, TypeError, UnicodeError, RecursionError):
        raise ValueError("invalid_baseline_bundles") from None
    if type(frozen) is not list or not frozen:
        raise ValueError("invalid_baseline_bundles")
    records = {}
    ids = set()
    contract = {}
    for bundle in frozen:
        if (type(bundle) is not dict or any(type(bundle.get(k)) is not dict for k in ("item", "gold", "private"))
                or type(bundle["item"].get("item_id")) is not str
                or not _ID.fullmatch(bundle["item"]["item_id"])):
            raise ValueError("invalid_baseline_bundles")
        item_id = bundle["item"]["item_id"]
        record_id = bundle["private"].get("source_record_id")
        if type(record_id) is not str or not _RECORD.fullmatch(record_id):
            raise ValueError("invalid_baseline_identity")
        if item_id in ids or record_id in records:
            raise ValueError("duplicate_baseline_identity")
        ids.add(item_id)
        records[record_id] = bundle
        contract[item_id] = _contract(bundle)
    root = Path(__file__).parent
    pins = dict(expected_dependency_sha256)
    path = Path(admissions_path)
    def pins_match():
        return all(_file_sha(root / name) == value for name, value in pins.items())
    try:
        if not pins_match():
            raise ValueError("implementation_pin_mismatch")
        if _file_sha(path) != expected_admissions_sha256:
            raise ValueError("admissions_pin_mismatch")
    except OSError:
        raise ValueError("source_or_implementation_unavailable") from None
    results, seen = {}, set()
    duplicate = False
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            header = reader.fieldnames
            if not header or len(header) != len(set(header)) or not _COLUMNS <= set(header):
                raise ValueError
            for raw in reader:
                if None in raw or any(raw.get(k) is None for k in _COLUMNS):
                    raise ValueError
                record_id = "sha256:" + _token(key, "record", raw["hadm_id"].strip())
                bundle = records.get(record_id)
                if bundle is None:
                    continue
                if record_id in seen:
                    duplicate = True
                    continue
                seen.add(record_id)
                item_id = bundle["item"]["item_id"]
                results[item_id] = contract[item_id] or _source_result(bundle, raw, key)
        if _file_sha(path) != expected_admissions_sha256 or not pins_match():
            raise ValueError
    except Exception:
        raise ValueError("source_scan_or_revalidation_failed") from None
    batch_reason = ("duplicate_matched_source_identity" if duplicate else
                    "incomplete_source_identity_matches" if len(seen) != len(records) else None)
    output = []
    for bundle in frozen:
        item_id = bundle["item"]["item_id"]
        reason = batch_reason or results[item_id]
        output.append({"item_id": item_id,
                       "status": "verified" if reason == "verified_structured_death_outcome" else "source_unavailable",
                       "reason": reason})
    counts = {}
    for row in output:
        counts[row["reason"]] = counts.get(row["reason"], 0) + 1
    return {"version": "mimic-structured-death-verifier-v1", "records": output,
            "requested": len(output), "verified": sum(r["status"] == "verified" for r in output),
            "all_verified": all(r["status"] == "verified" for r in output), "reason_counts": counts,
            "baseline_manifest_sha256": baseline_manifest_sha256,
            "admissions_sha256": expected_admissions_sha256, "dependency_sha256": pins,
            "source_pin_basis": "caller_supplied_archive_checksum_not_historical_producer_pin",
            "scope": "structured_death_outcome_only", "public_observations_verified": False}
