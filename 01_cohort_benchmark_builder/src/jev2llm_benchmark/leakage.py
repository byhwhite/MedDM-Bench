"""Answer leakage detection based on normalized exact, fuzzy, and n-gram overlap."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping


@dataclass(frozen=True, slots=True)
class LeakageFinding:
    method: str
    answer: str
    field: str
    score: float
    excerpt: str


_SENSITIVE_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("diagnosis_titles", re.compile(r"(?:^|[._])diagnosis_titles?$", re.IGNORECASE)),
    ("discharge_diagnosis", re.compile(r"(?:^|[._])discharge[_ ]diagnos(?:is|es)$", re.IGNORECASE)),
    ("impression", re.compile(r"(?:^|[._])impression$", re.IGNORECASE)),
    ("hospital_expire", re.compile(r"(?:^|[._])hospital_expire(?:_flag)?$", re.IGNORECASE)),
    ("final_diagnosis", re.compile(r"(?:^|[._])final[_ ]diagnos(?:is|es)$", re.IGNORECASE)),
    ("discharge_summary", re.compile(r"(?:^|[._])discharge_summary(?:_excerpt)?$", re.IGNORECASE)),
)


def _flatten_fields(value: Any, prefix: str = "") -> dict[str, str]:
    fields: dict[str, str] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            fields.update(_flatten_fields(child, path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            fields.update(_flatten_fields(child, f"{prefix}[{index}]"))
    elif value not in (None, ""):
        fields[prefix or "value"] = str(value)
    return fields


def detect_structural_leakage(public_state: Mapping[str, Any]) -> list[LeakageFinding]:
    """Detect target-bearing MIMIC fields even when their values differ from gold text."""

    findings: list[LeakageFinding] = []
    for field, raw_text in _flatten_fields(public_state).items():
        normalized_field = re.sub(r"\[\d+\]", "", field).replace(" ", "_")
        for code, pattern in _SENSITIVE_KEY_PATTERNS:
            if pattern.search(normalized_field):
                findings.append(LeakageFinding("forbidden_field", code, field, 1.0, raw_text[:160]))
                break
    return findings


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def _tokens(text: str) -> set[str]:
    return set(normalize_text(text).split())


def _excerpt(text: str, needle: str, width: int = 160) -> str:
    index = text.casefold().find(needle.casefold())
    if index < 0:
        return text[:width]
    start = max(0, index - width // 2)
    return text[start : start + width]


def detect_leakage(
    public_fields: Mapping[str, str],
    answers: Iterable[str],
    *,
    fuzzy_threshold: float = 0.92,
    token_overlap_threshold: float = 0.9,
    min_answer_chars: int = 3,
) -> list[LeakageFinding]:
    findings: list[LeakageFinding] = []
    for raw_answer in answers:
        answer = normalize_text(raw_answer)
        if len(answer) < min_answer_chars:
            continue
        answer_tokens = _tokens(answer)
        for field, raw_text in public_fields.items():
            text = normalize_text(raw_text)
            if answer in text:
                findings.append(LeakageFinding("exact", raw_answer, field, 1.0, _excerpt(raw_text, raw_answer)))
                continue
            if len(text) <= 2000:
                ratio = SequenceMatcher(a=answer, b=text, autojunk=False).quick_ratio()
                if ratio >= fuzzy_threshold:
                    findings.append(LeakageFinding("fuzzy", raw_answer, field, ratio, raw_text[:160]))
                    continue
            if len(answer_tokens) >= 2:
                overlap = len(answer_tokens & _tokens(text)) / len(answer_tokens)
                if overlap >= token_overlap_threshold:
                    findings.append(LeakageFinding("token_overlap", raw_answer, field, overlap, raw_text[:160]))
    return findings
