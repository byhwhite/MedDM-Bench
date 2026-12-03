"""Offline, fail-closed source binding groundwork (not a semantic verifier).

No database, network, or credentials. Original-source scanning is opt-in only. The caller
must supply bytes from an immutable source-card artifact and its independently
trusted SHA-256. A hash computed from those same untrusted bytes is NOT a pin.
PMC complete summaries resolve from cards or an explicitly built pinned
original-source subset. Hash equality proves byte/locator consistency, not
correctness of a generated answer.

Diagnostic producers embed source_report; surplus producers normally do not.
Old local PMC spans and MIMIC generator rule_output are not original evidence.
Original structured MIMIC labels require a future local indexed source adapter;
no MIMIC narrative, dates, labels, IDs, or locators leave this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NORMALIZATION = "pmc.parser.parse_pmc_candidate"
_SCOPE = "complete_patient_summary"
_PRIVATE_KEYS = frozenset({
    "schema_version", "item_id", "provenance_ref", "source_family",
    "source_record_id", "source_cluster_id", "source_path", "locator",
    "normalization_audit", "content_sha256", "policy_id", "rule_id",
    "rule_version", "observation_window", "source_fact_hashes", "censoring",
    "rule_output", "source_report", "option_support", "verification_model",
    "verification_model_basis", "verifier"})
_LOCATOR_KEYS = frozenset({
    "source_locator", "source_index", "source_ref_sha256", "paragraph_index",
    "source_start", "source_end", "task_type", "template_id", "scenario",
    "secondary_categories", "card_id", "source_manifest_sha256",
    "source_snapshot_sha256", "source_pool_sha256", "source_content_sha256"})
_RULE_KEYS = frozenset({
    "source_report", "source_content_sha256", "evidence", "source_units",
    "mask_transformations", "diagnosis_link", "public_spans", "reference",
    "screening", "report_linked_diagnostic", "facts", "diagnostic_names",
    "known_diagnosis_labels", "semantic_target", "balance_family", "target",
    "ambiguous", "evidence_sha256", "source_start", "source_end"})


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _hex(value: Any) -> bool:
    return type(value) is str and _HEX.fullmatch(value) is not None


def pmc_report_sha256(report: str) -> str:
    """Hash ALREADY producer-normalized/redacted text, without re-normalizing.

    parse_pmc_candidate normalizes paragraphs, privacy-redacts, then normalizes
    again before SHA-256 of UTF-8. Collapsing paragraph breaks here, stripping,
    Unicode normalization, or hashing raw source text would change that contract.
    This function deliberately does not claim to normalize original source text.
    """
    if type(report) is not str:
        raise ValueError("invalid_report_type")
    try:
        return _sha(report.encode("utf-8"))
    except UnicodeError:
        raise ValueError("invalid_report_encoding") from None


def mimic_public_state_sha256(state: Mapping[str, Any]) -> str:
    """Producer-compatible public-state hash; NEVER evidence of source labels.

    Default JSON separators (including spaces), sorted keys, ensure_ascii=False
    match mimic.templates, not compact canonical JSON used by other producers.
    """
    if not isinstance(state, dict):
        raise ValueError("invalid_public_state")
    try:
        return _sha(json.dumps(state, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError("invalid_public_state") from None


def _private(row: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(row, Mapping):
        return {}
    value = row.get("private", row)
    return value if isinstance(value, Mapping) else {}


def inventory_schema(row: Mapping[str, Any]) -> dict[str, Any]:
    """Allowlisted key inventory only: never emit values or unknown key names.

    Accepts a JSON private record or {'item': ..., 'private': ...} JSON bundle.
    Unknown keys may themselves contain sensitive values, so only count them.
    """
    private = _private(row)
    result = {}
    for name, obj, allowed in (
        ("private", private, _PRIVATE_KEYS),
        ("locator", private.get("locator", {}), _LOCATOR_KEYS),
        ("rule_output", private.get("rule_output", {}), _RULE_KEYS),
    ):
        obj = obj if isinstance(obj, Mapping) else {}
        result[name] = {"known_keys": sorted(k for k in obj if k in allowed),
                        "unknown_key_count": sum(k not in allowed for k in obj)}
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


@dataclass(frozen=True, repr=False)
class PinnedSourceLookup:
    """Immutable artifact snapshot, looked up by content SHA-256 only.

    Constructor verifies exact JSONL bytes against the caller's trusted pin.
    Parsing/card validation happens on lookup so no mutable card dictionaries
    are exposed. Duplicate content keys are rejected rather than guessed.
    This pin binds the source-card artifact, not its original PMC dataset.
    """
    cards_jsonl: bytes = field(repr=False)
    expected_sha256: str
    _by_hash: Mapping[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (type(self.cards_jsonl) is not bytes or not _hex(self.expected_sha256)
                or _sha(self.cards_jsonl) != self.expected_sha256):
            raise ValueError("source_artifact_pin_mismatch")
        index = {}
        try:
            # JSONL records are LF-delimited; Unicode U+2028/U+2029 inside
            # JSON strings are data, not physical record separators.
            for line in self.cards_jsonl.decode("utf-8").split("\n"):
                if not line.strip():
                    continue
                card = json.loads(line, object_pairs_hook=_unique_object)
                if type(card) is not dict or not _hex(card.get("content_sha256")):
                    raise ValueError
                digest = card["content_sha256"]
                if digest in index:
                    raise ValueError
                index[digest] = line
        except (ValueError, TypeError, UnicodeError, RecursionError):
            raise ValueError("invalid_source_card_artifact") from None
        object.__setattr__(self, "_by_hash", MappingProxyType(index))

    def __repr__(self):
        return "PinnedSourceLookup(<restricted artifact>)"


@dataclass(frozen=True)
class ResolvedEvidence:
    status: str
    reason: str
    evidence_kind: str = "generator_assertion_only"
    content_sha256: str | None = None
    source_artifact_sha256: str | None = None
    # Explicit local-only access. Never serialize this object with asdict for a
    # report or outbound payload; use metadata(), which omits all source text.
    source_report: str | None = field(default=None, repr=False, compare=False)

    def metadata(self) -> dict[str, Any]:
        """Safe aggregate/report fields: no narrative, dates, IDs, or locator."""
        return {"status": self.status, "reason": self.reason,
                "evidence_kind": self.evidence_kind,
                "content_sha256": self.content_sha256,
                "source_artifact_sha256": self.source_artifact_sha256}


def _unavailable(reason: str) -> ResolvedEvidence:
    return ResolvedEvidence("source_unavailable", reason)


def resolve_evidence(row: Mapping[str, Any], context: PinnedSourceLookup | OriginalPmcLookup | None = None) -> ResolvedEvidence:
    """Resolve JSON private record/bundle using a pinned card artifact.

    source_bound means the complete normalized PMC summary matches a pinned
    card, private content digest, identity and locator. It does NOT certify
    generated option_support/reference, semantic entailment, or original source
    authenticity. Embedded self-hashes alone never qualify. Public excerpts and
    generator assertions are never promoted to full evidence.
    """
    private = _private(row)
    family = private.get("source_family")
    if family == "mimic":
        return _unavailable("mimic_original_structured_source_required")
    if family != "pmc_patients":
        return _unavailable("unsupported_source_family")
    digest = private.get("content_sha256")
    if not _hex(digest):
        return _unavailable("invalid_content_sha256")
    locator = private.get("locator")
    if not isinstance(locator, Mapping):
        return _unavailable("missing_source_locator")
    source_locator = locator.get("source_locator")
    if not isinstance(source_locator, Mapping):
        if type(context) is OriginalPmcLookup:
            if "private" in row:
                item = row.get("item")
                meta = item.get("metadata", {}) if isinstance(item, Mapping) else {}
                if (not isinstance(item, Mapping) or not isinstance(meta, Mapping)
                        or not private.get("item_id") or item.get("item_id") != private["item_id"]
                        or not private.get("provenance_ref")
                        or meta.get("provenance_ref") != private["provenance_ref"]
                        or meta.get("source_family") != family):
                    return _unavailable("item_private_binding_mismatch")
            return _resolve_original_pmc(private, context)
        return _unavailable("original_pmc_source_required")
    if (source_locator.get("normalization") != _NORMALIZATION
            or source_locator.get("summary_scope") != _SCOPE):
        return _unavailable("unsupported_source_normalization_or_scope")
    if type(context) is not PinnedSourceLookup:
        return _unavailable("pinned_source_card_required")
    raw = context._by_hash.get(digest)
    if raw is None:
        return _unavailable("source_card_not_found")
    card = json.loads(raw, object_pairs_hook=_unique_object)
    report = card.get("summary")
    try:
        valid_report = type(report) is str and bool(report) and pmc_report_sha256(report) == digest
    except ValueError:
        valid_report = False
    if not valid_report or card.get("content_sha256") != digest:
        return _unavailable("source_content_hash_mismatch")
    if (not isinstance(card.get("locator"), dict)
            or card["locator"] != dict(source_locator)
            or type(card.get("source_index")) is not int or card["source_index"] < 0
            or type(locator.get("source_index")) is not int
            or card["source_index"] != locator["source_index"]):
        return _unavailable("source_locator_mismatch")
    for private_key, card_key in (("source_record_id", "source_key"),
                                  ("source_cluster_id", "source_cluster_id")):
        if (type(private.get(private_key)) is not str or not private[private_key]
                or private[private_key] != card.get(card_key)):
            return _unavailable("source_identity_mismatch")
    if not locator.get("card_id") or locator["card_id"] != card.get("card_id"):
        return _unavailable("source_card_id_mismatch")
    if "source_content_sha256" in locator and locator["source_content_sha256"] != digest:
        return _unavailable("source_content_hash_mismatch")
    # Optional bundle validation prevents attaching one private row to another item.
    if "private" in row:
        item = row.get("item")
        meta = item.get("metadata", {}) if isinstance(item, Mapping) else {}
        if (not isinstance(item, Mapping) or not isinstance(meta, Mapping)
                or not private.get("item_id") or item.get("item_id") != private["item_id"]
                or not private.get("provenance_ref")
                or meta.get("provenance_ref") != private["provenance_ref"]
                or meta.get("source_family") != family
                or not card.get("public_cluster_id")
                or meta.get("cluster_id") != card["public_cluster_id"]):
            return _unavailable("item_private_binding_mismatch")
    rule = private.get("rule_output", {})
    if not isinstance(rule, Mapping):
        return _unavailable("invalid_rule_output")
    embedded = False
    for container in (private, rule):
        if "source_report" in container:
            embedded = True
            if type(container["source_report"]) is not str or container["source_report"] != report:
                return _unavailable("embedded_report_mismatch")
    if ("source_report" in rule and rule.get("source_content_sha256") != digest
            or "source_content_sha256" in rule and rule["source_content_sha256"] != digest):
        return _unavailable("embedded_report_hash_mismatch")
    return ResolvedEvidence("source_bound", "verified_embedded_report" if embedded else "verified_source_card",
                            "full_source_bound_report", digest, context.expected_sha256, report)


@dataclass(frozen=True, repr=False)
class OriginalPmcMatch:
    """Restricted local match; no raw source narrative retained."""
    report: str = field(repr=False)
    source_index: int
    source_record_sha256: str
    source_cluster_id: str
    article_title_sha256: str | None

    def __repr__(self):
        return "OriginalPmcMatch(<restricted match>)"


@dataclass(frozen=True, repr=False)
class OriginalPmcLookup:
    """Use build_original_pmc_subset, not direct construction (trusted adapter)."""
    source_sha256: str
    matches: Mapping[str, tuple[OriginalPmcMatch, ...]] = field(repr=False)
    parser_pins: Mapping[str, str] = field(repr=False)

    def __repr__(self):
        return "OriginalPmcLookup(<restricted subset>)"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_original_pmc_subset(path: str | Path, *, expected_source_sha256: str,
                              wanted_content_sha256: set[str],
                              expected_parser_sha256: Mapping[str, str],
                              allow_full_scan: bool = False) -> OriginalPmcLookup:
    """EXPLICIT OPT-IN two hash passes plus one streaming original PMC parse.

    Never invoked by resolve_evidence. Pins are independent trusted input, not
    auto-discovered. expected_parser_sha256 must pin pmc/parser.py, privacy.py,
    pmc/matching.py relative to this package. Uses exact producer normalization,
    including privacy redaction; keeps only requested content hashes. Duplicate
    content matches are retained to disambiguate by hashed source-index locator.
    No persistent output. Caller must provide an immutable source file; before/
    after hashes detect ordinary changes, not malicious concurrent replacement.
    Optional parser dependencies must be installed to use this adapter.
    """
    if allow_full_scan is not True:
        raise ValueError("original_source_scan_requires_opt_in")
    code_names = {"pmc/parser.py", "privacy.py", "pmc/matching.py"}
    if (not _hex(expected_source_sha256) or not isinstance(wanted_content_sha256, set)
            or not wanted_content_sha256 or any(not _hex(h) for h in wanted_content_sha256)
            or not isinstance(expected_parser_sha256, Mapping)
            or set(expected_parser_sha256) != code_names
            or any(not _hex(h) for h in expected_parser_sha256.values())):
        raise ValueError("invalid_original_source_configuration")
    wanted = frozenset(wanted_content_sha256)
    pins = dict(expected_parser_sha256)
    root = Path(__file__).parent
    try:
        source = Path(path)
        if any(_file_sha256(root / name) != value for name, value in pins.items()):
            raise ValueError("parser_pin_mismatch")
        if _file_sha256(source) != expected_source_sha256:
            raise ValueError("original_source_pin_mismatch")
    except OSError:
        raise ValueError("original_source_or_parser_unavailable") from None
    found: dict[str, list[OriginalPmcMatch]] = {}
    raise NotImplementedError("PMC-Patients source is excluded from the public MIMIC-only MedDM-Bench release.")
    return OriginalPmcLookup(expected_source_sha256,
        MappingProxyType({h: tuple(matches) for h, matches in found.items()}), MappingProxyType(pins))


def _resolve_original_pmc(private: Mapping[str, Any], context: OriginalPmcLookup) -> ResolvedEvidence:
    digest = private["content_sha256"]
    locator = private["locator"]
    source_ref = locator.get("source_ref_sha256")
    if not _hex(source_ref):
        return _unavailable("missing_original_source_index_binding")
    matches = [m for m in context.matches.get(digest, ())
               if _sha(f"pmc-source-index:{m.source_index}".encode()) == source_ref]
    if len(matches) != 1:
        return _unavailable("original_source_match_missing_or_ambiguous")
    match = matches[0]
    if (pmc_report_sha256(match.report) != digest
            or private.get("source_record_id") != "sha256:" + match.source_record_sha256
            or private.get("source_cluster_id") != match.source_cluster_id):
        return _unavailable("original_source_identity_or_hash_mismatch")
    start, end = locator.get("source_start"), locator.get("source_end")
    facts = private.get("source_fact_hashes")
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(match.report)
            or type(facts) is not list or not facts or any(not _hex(h) for h in facts)
            or pmc_report_sha256(match.report[start:end]) not in facts):
        return _unavailable("original_source_span_binding_mismatch")
    if "paragraph_index" in locator:
        paragraph_index = locator["paragraph_index"]
        parts = match.report.split("\n\n")
        if type(paragraph_index) is not int or not 0 <= paragraph_index < len(parts):
            return _unavailable("original_source_paragraph_binding_mismatch")
        paragraph_start = sum(len(p) + 2 for p in parts[:paragraph_index])
        if not paragraph_start <= start < end <= paragraph_start + len(parts[paragraph_index]):
            return _unavailable("original_source_paragraph_binding_mismatch")
    return ResolvedEvidence("source_bound", "verified_original_pmc_report",
        "full_source_bound_report", digest, context.source_sha256, match.report)
