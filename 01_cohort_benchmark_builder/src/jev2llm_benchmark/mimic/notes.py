"""Conservative extraction of de-identified note slices for public benchmark state."""

from __future__ import annotations

import re
from typing import Iterable

from ..privacy import redact_text, scan_text

_SECTION_RE = re.compile(r"(?im)^\s*([A-Z][A-Z /_-]{2,40}):\s*$")
_ALLOWED_DISCHARGE = {"chief complaint", "history of present illness", "pertinent results"}
_ALLOWED_RADIOLOGY = {"indication", "findings"}


def _sections(text: str) -> dict[str, str]:
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return {}
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = " ".join(match.group(1).casefold().replace("_", " ").split())
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[name] = text[match.end() : end].strip()
    return sections


def _sanitize(text: str, *, max_chars: int) -> str:
    redacted = redact_text(text)
    redacted = re.sub(r"\s+", " ", redacted).strip()
    if len(redacted) > max_chars:
        redacted = redacted[:max_chars].rsplit(" ", 1)[0] + " …"
    # Reject rather than publish if an unhandled detector still fires.
    residual = scan_text(redacted)
    return "" if residual else redacted


def minimal_discharge_slice(
    text: str,
    *,
    max_chars: int = 1600,
    extraction_task: bool = False,
) -> dict[str, str]:
    """Return answer-hidden discharge sections only for explicit extraction tasks."""

    if not extraction_task:
        return {}
    sections = _sections(text)
    output: dict[str, str] = {}
    for name in _ALLOWED_DISCHARGE:
        if name in sections:
            value = _sanitize(sections[name], max_chars=max(160, max_chars // 3))
            if value:
                output[name.replace(" ", "_")] = value
    return output


def minimal_radiology_slice(
    text: str,
    *,
    max_chars: int = 1000,
    extraction_task: bool = False,
) -> dict[str, str]:
    """Return indication/findings only; impression is always an answer section."""

    if not extraction_task:
        return {}
    sections = _sections(text)
    output: dict[str, str] = {}
    for name in _ALLOWED_RADIOLOGY:
        if name in sections:
            value = _sanitize(sections[name], max_chars=max(120, max_chars // 2))
            if value:
                output[name] = value
    return output


def combine_note_slices(values: Iterable[dict[str, str]], *, max_notes: int = 3) -> list[dict[str, str]]:
    return [value for index, value in enumerate(values) if index < max_notes and value]
