"""Protocol rung L1 readout: free-text answer parsing with explicit failure classes.

L1 is the only rung where the model is not held by a response schema, so the readout
*is* a parser and its failure rate is a measured quantity rather than an accident. The
probe on 2026-09-30 showed ``gpt-6-luna`` honours the "answer in prose" instruction
about half the time and returns JSON the rest, so a parser that only understood prose
would have reported a 50% failure rate that is really a 50% *compliance* finding.

Two consequences shape this module:

1. The observed format is **labelled, never normalised away**. An answer recovered
   from JSON is recorded as ``json`` even when prose was requested, because
   "how often does this model obey the format instruction" is a reportable
   per-model quantity (design doc §1.1, §3).
2. Only unambiguous forms are accepted. Widening the accepted surface silently
   redefines that statistic, so where a value has to be *derived* rather than read
   (argmax of a supplied distribution, 0.5 threshold on a supplied probability,
   option resolved by its label text) the readout says so in ``tier``. Callers that
   want the strict reading can filter on ``tier == "exact"``.

This module deliberately returns point answers only: L1 has no probabilities, which
is exactly what makes its accuracy cross-comparable with JEV while its calibration
is not.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from . import _json_compat as orjson

from .composite import CompositeItem
from .prompts import primitive_name
from .schemas import ChoiceCriteria, NoulCriteria, ScoreCriteria

# The prompt asks for a line of exactly this form. Variants are limited to spacing,
# case and markdown emphasis -- anything looser (a bare "Answer:") would count a
# reply as compliant when the model in fact ignored the requested marker.
_MARKER = re.compile(r"FINAL[ _]?ANSWER\s*[:：]\s*(.+)", re.IGNORECASE)
_TRUTHY = {"yes", "y", "true", "t", "1"}
_FALSY = {"no", "n", "false", "f", "0"}

# tier: how the value was obtained.
#   exact   -- read directly from an unambiguous field and already in the allowed set
#   label   -- option resolved by its label text (unique exact match)
#   derived -- produced by a documented rule from a supplied number (argmax / 0.5)
TIERS = ("exact", "label", "derived")
FORMATS = ("json", "marker")


class ReadoutFailure(ValueError):
    """Unparseable L1 reply, carrying a stable code and the format actually seen."""

    def __init__(self, code: str, observed_format: str = "none") -> None:
        super().__init__(code)
        self.code = code
        self.observed_format = observed_format


@dataclass(frozen=True, slots=True)
class FreeTextReadout:
    """A point answer recovered from an unconstrained reply.

    ``value`` is the option id (choice), ``"yes"``/``"no"`` (noul), the integer level
    (score) or a sorted tuple of option ids (multiselect).
    """

    kind: str
    value: Any
    observed_format: str
    tier: str


# ----------------------------------------------------------------------- helpers

def _clean(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip("`*_\"'")).strip().rstrip(".,;:!?")


def _fold(text: str) -> str:
    """Normalised and case-folded -- for label text, which models re-case freely.

    Option ids are compared exactly (with a single-letter case fallback); folding them
    would silently merge ids that differ only by case.
    """
    return _normalise(text).casefold()


def _json_objects(text: str):
    """Yield every decodable JSON object in the reply, outermost-first.

    Models wrap the answer in prose or fences and occasionally emit two objects; a
    whole-string parse would reject both. Scanning is bounded by the reply length.
    """
    cleaned = _clean(text)
    try:
        whole = orjson.loads(cleaned)
    except orjson.JSONDecodeError:
        pass
    else:
        if isinstance(whole, dict):
            yield whole
    for start, char in enumerate(cleaned):
        if char != "{":
            continue
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(cleaned)):
            current = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    try:
                        candidate = orjson.loads(cleaned[start:index + 1])
                    except orjson.JSONDecodeError:
                        break
                    if isinstance(candidate, dict):
                        yield candidate
                    break


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _pick(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _resolve_choice(criteria: ChoiceCriteria, value: Any) -> tuple[str, str] | None:
    """Return (option_id, tier) for a stated choice, resolving labels if unambiguous."""
    if isinstance(value, str):
        normalised = _normalise(value)
        for option in criteria.options:
            if normalised == option.id:
                return option.id, "exact"
        matches = [option.id for option in criteria.options if _fold(value) == _fold(option.label)]
        if len(matches) == 1:
            return matches[0], "label"
        if len(normalised) == 1:
            upper = normalised.upper()
            matches = [option.id for option in criteria.options if option.id.upper() == upper]
            if len(matches) == 1:
                return matches[0], "exact"
    return None


def _resolve_level(criteria: ScoreCriteria, value: Any) -> tuple[int, str] | None:
    allowed = [level.value for level in criteria.levels]
    if isinstance(value, str):
        normalised = _normalise(value)
        for level in criteria.levels:
            if normalised == str(level.value):
                return level.value, "exact"
        matches = [level.value for level in criteria.levels if _fold(value) == _fold(level.label)]
        if len(matches) == 1:
            return matches[0], "label"
        return None
    number = _number(value)
    if number is None or number != int(number):
        return None
    return (int(number), "exact") if int(number) in allowed else None


def _resolve_bool(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        normalised = _normalise(value).lower()
        if normalised in _TRUTHY:
            return "yes"
        if normalised in _FALSY:
            return "no"
    return None


# ------------------------------------------------------------------ per-primitive

def _choice_from_object(criteria: ChoiceCriteria, body: dict[str, Any]) -> tuple[str, str] | None:
    stated = _pick(body, ("option_id", "answer", "choice", "selected", "label"))
    if isinstance(stated, dict):
        stated = _pick(stated, ("option_id", "id", "answer"))
    resolved = _resolve_choice(criteria, stated)
    if resolved is not None:
        return resolved
    probabilities = body.get("probabilities")
    if isinstance(probabilities, dict):
        entries = {key: _number(value) for key, value in probabilities.items()}
        if all(value is not None for value in entries.values()) and len(entries) >= 2:
            ranked = sorted(entries.items(), key=lambda kv: kv[1], reverse=True)
            if ranked[0][1] > ranked[1][1]:
                resolved = _resolve_choice(criteria, ranked[0][0])
                if resolved is not None:
                    return resolved[0], "derived"
    return None


def _noul_from_object(body: dict[str, Any]) -> tuple[str, str] | None:
    stated = _resolve_bool(_pick(body, ("answer", "noul", "verdict", "condition_holds", "holds")))
    if stated is not None:
        return stated, "exact"
    probability = _number(_pick(body, ("probability", "yes_probability", "p_yes", "noul_probability")))
    if probability is not None and 0.0 <= probability <= 1.0:
        return ("yes" if probability >= 0.5 else "no"), "derived"
    return None


def _score_from_object(criteria: ScoreCriteria, body: dict[str, Any]) -> tuple[int, str] | None:
    stated = _pick(body, ("score", "answer", "level", "value", "rating"))
    resolved = _resolve_level(criteria, stated)
    if resolved is not None:
        return resolved
    probabilities = body.get("probabilities")
    if isinstance(probabilities, dict):
        entries = {key: _number(value) for key, value in probabilities.items()}
        if all(value is not None for value in entries.values()) and len(entries) >= 2:
            ranked = sorted(entries.items(), key=lambda kv: kv[1], reverse=True)
            if ranked[0][1] > ranked[1][1]:
                resolved = _resolve_level(criteria, ranked[0][0])
                if resolved is not None:
                    return resolved[0], "derived"
    return None


def _multiselect_from_object(item: CompositeItem, body: dict[str, Any]) -> tuple[tuple[str, ...], str] | None:
    option_ids = [option.id for option in item.criteria.options]
    claims = body.get("claims")
    if isinstance(claims, dict):
        selected, tier = [], "exact"
        for option_id in option_ids:
            claim = claims.get(option_id)
            stated = _resolve_bool(claim) if not isinstance(claim, dict) else _resolve_bool(
                _pick(claim, ("answer", "holds", "supports", "value")))
            if stated is None and isinstance(claim, dict):
                probability = _number(claim.get("probability"))
                if probability is not None and 0.0 <= probability <= 1.0:
                    stated, tier = ("yes" if probability >= 0.5 else "no"), "derived"
            if stated is None:
                return None
            if stated == "yes":
                selected.append(option_id)
        return tuple(sorted(selected)), tier
    stated = _pick(body, ("answer", "selected", "options", "claims", "selected_options", "ids"))
    if isinstance(stated, str):
        stated = [part for part in re.split(r"[,;/|]|\band\b", stated) if part.strip()]
    if isinstance(stated, list):
        resolved, tier = [], "exact"
        for entry in stated:
            if isinstance(entry, bool):
                continue
            if isinstance(entry, dict):
                entry = _pick(entry, ("option_id", "id", "label"))
            outcome = _resolve_choice(item.criteria, entry) if isinstance(entry, str) else None
            if outcome is None:
                return None
            resolved.append(outcome[0])
            tier = "label" if outcome[1] == "label" else tier
        if len(set(resolved)) != len(resolved):
            return None
        return tuple(sorted(resolved)), tier
    if isinstance(body, dict) and body and not (set(body) - set(option_ids)):
        # A bare {"A": true, "B": false, ...} map -- the model answering the claim set directly.
        selected, tier = [], "exact"
        for option_id in option_ids:
            stated = _resolve_bool(body[option_id])
            if stated is None:
                probability = _number(body[option_id])
                if probability is not None and 0.0 <= probability <= 1.0:
                    stated, tier = ("yes" if probability >= 0.5 else "no"), "derived"
            if stated is None:
                return None
            if stated == "yes":
                selected.append(option_id)
        return tuple(sorted(selected)), tier
    return None


def _from_object(item, body: dict[str, Any]):
    if isinstance(item, CompositeItem):
        outcome = _multiselect_from_object(item, body)
        if outcome is None:
            return None
        if not outcome[0]:
            raise ReadoutFailure("multiselect_empty_set", "json")
        return outcome[0], outcome[1]
    criteria = item.criteria
    if isinstance(criteria, ChoiceCriteria):
        return _choice_from_object(criteria, body)
    if isinstance(criteria, NoulCriteria):
        return _noul_from_object(body)
    if isinstance(criteria, ScoreCriteria):
        return _score_from_object(criteria, body)
    return None


def _from_marker(item, raw: str):
    """Read the value out of the requested FINAL_ANSWER line (last occurrence wins)."""
    matches = _MARKER.findall(_clean(raw))
    if not matches:
        return None
    value = _normalise(matches[-1].split("|")[0])
    if not value:
        raise ReadoutFailure("marker_missing_value", "marker")
    if isinstance(item, CompositeItem):
        parts = [part for part in re.split(r"[,;/|]|\band\b", value) if part.strip()]
        resolved, tier = [], "exact"
        for part in parts:
            outcome = _resolve_choice(item.criteria, part)
            if outcome is None:
                raise ReadoutFailure("multiselect_unknown_option", "marker")
            resolved.append(outcome[0])
            tier = "label" if outcome[1] == "label" else tier
        if not resolved:
            raise ReadoutFailure("multiselect_empty_set", "marker")
        return tuple(sorted(set(resolved))), tier
    criteria = item.criteria
    if isinstance(criteria, ChoiceCriteria):
        outcome = _resolve_choice(criteria, value)
        if outcome is None:
            raise ReadoutFailure("choice_not_in_options", "marker")
        return outcome
    if isinstance(criteria, NoulCriteria):
        outcome = _resolve_bool(value)
        if outcome is None:
            raise ReadoutFailure("noul_not_yes_no", "marker")
        return outcome, "exact"
    if isinstance(criteria, ScoreCriteria):
        outcome = _resolve_level(criteria, value)
        if outcome is None:
            raise ReadoutFailure("score_not_a_level", "marker")
        return outcome
    raise ReadoutFailure("unsupported_primitive", "marker")


def parse_free_text(item, content: str) -> FreeTextReadout:
    """Read a point answer out of an unconstrained reply.

    Tries JSON first (the model returns it about half the time regardless of the
    instruction), then the requested marker line. Raises ``ReadoutFailure`` with a
    stable code and the format actually observed, so a caller can report both the
    compliance rate and the reason for every miss.
    """
    if not isinstance(content, str) or not content.strip():
        raise ReadoutFailure("empty_reply", "none")
    saw_marker = bool(_MARKER.search(_clean(content)))
    saw_json = False
    for body in _json_objects(content):
        saw_json = True
        outcome = _from_object(item, body)
        if outcome is not None:
            return FreeTextReadout(primitive_name(item), outcome[0], "json", outcome[1])
    outcome = _from_marker(item, content)
    if outcome is not None:
        return FreeTextReadout(primitive_name(item), outcome[0], "marker", outcome[1])
    raise ReadoutFailure(
        "json_shape_unrecognized" if saw_json else "no_answer_found",
        "marker" if saw_marker else "none",
    )
