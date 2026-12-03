"""Conservative PHI, identifier, and credential scanning for text and records."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping


@dataclass(frozen=True, slots=True)
class PrivacyFinding:
    code: str
    path: str
    match: str
    start: int
    end: int
    severity: str = "error"


_PATTERN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("email", r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    ("phone", r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)", 0),
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b", 0),
    ("ipv4", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0),
    ("url", r"\bhttps?://[^\s<>]+", re.IGNORECASE),
    ("mimic_bracket_phi", r"\[\*\*.+?\*\*\]", re.DOTALL),
    ("mrn", r"\b(?:MRN|medical record(?: number)?|record number)\s*[:#-]?\s*[A-Z0-9-]{4,}\b", re.IGNORECASE),
    ("account_id", r"\b(?:subject_id|hadm_id|stay_id|note_id|provider_id|patient_id)\s*[:=]\s*[A-Z0-9_-]+\b", re.IGNORECASE),
    ("credential", r"\b(?:api[_-]?key|authorization|bearer|secret|token)\s*[:=]\s*[^\s,;]{8,}", re.IGNORECASE),
    ("date", r"\b(?:19|20)\d{2}[-/]?(?:0[1-9]|1[0-2])[-/]?(?:0[1-9]|[12]\d|3[01])\b", 0),
)
PATTERNS = tuple((code, re.compile(pattern, flags)) for code, pattern, flags in _PATTERN_SPECS)

SENSITIVE_KEYS = re.compile(
    r"^(?:(?:subject|hadm|stay|note|provider|patient|person|account|mrn|ssn|name|email|phone|address)(?:_?id|_?number)?|source_(?:id|index))$",
    re.IGNORECASE,
)
_HASH_KEYS = re.compile(
    r"(?:^|_)(?:hash|digest|md5|sha1|sha224|sha256|sha384|sha512)(?:$|_)",
    re.IGNORECASE,
)
_CANONICAL_HEX_DIGEST = re.compile(r"[0-9a-fA-F]{32}|[0-9a-fA-F]{40}|[0-9a-fA-F]{56}|[0-9a-fA-F]{64}|[0-9a-fA-F]{96}|[0-9a-fA-F]{128}")
_PREFIXED_HEX_DIGEST = re.compile(
    r"(?:(?:md5):[0-9a-fA-F]{32}|(?:sha1):[0-9a-fA-F]{40}|(?:sha224):[0-9a-fA-F]{56}|"
    r"(?:sha256):[0-9a-fA-F]{64}|(?:sha384):[0-9a-fA-F]{96}|(?:sha512):[0-9a-fA-F]{128})",
    re.IGNORECASE,
)


def _is_canonical_hex_digest(value: str) -> bool:
    """Return true only when the entire value is a standard hexadecimal digest."""

    return bool(_CANONICAL_HEX_DIGEST.fullmatch(value) or _PREFIXED_HEX_DIGEST.fullmatch(value))


def scan_text(text: str, path: str = "$") -> list[PrivacyFinding]:
    # A digest may contain phone/date-shaped digit runs by chance. Only exempt a
    # complete canonical digest value; the same characters embedded in prose are
    # still scanned normally.
    if _is_canonical_hex_digest(text):
        return []
    findings: list[PrivacyFinding] = []
    for code, pattern in PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                PrivacyFinding(code=code, path=path, match=match.group(0), start=match.start(), end=match.end())
            )
    return findings


def _walk(value: Any, path: str = "$") -> Iterator[tuple[str, str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            yield child_path, str(key), child
            yield from _walk(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


def scan_record(record: Mapping[str, Any]) -> list[PrivacyFinding]:
    findings: list[PrivacyFinding] = []
    for path, key, value in _walk(record):
        if SENSITIVE_KEYS.match(key):
            findings.append(PrivacyFinding("sensitive_key", path, key, 0, len(key)))
        if isinstance(value, str):
            if _HASH_KEYS.search(key) and _is_canonical_hex_digest(value):
                continue
            findings.extend(scan_text(value, path))
    return findings


def assert_private_safe(record: Mapping[str, Any]) -> None:
    findings = scan_record(record)
    if findings:
        sample = "; ".join(f"{item.code}@{item.path}" for item in findings[:10])
        raise ValueError(f"privacy scan failed: {sample}")


def redact_text(text: str, replacement: str = "[REDACTED]") -> str:
    redacted = text
    for _, pattern in PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted
