"""TypeSafe Jev System One HTTP adapter using the current v1 request contract."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import re
from pathlib import Path
from typing import Any

from .. import _json_compat as orjson
from pydantic import ValidationError

from ..prompts import provider_criteria, question_instructions
from ..schemas import BenchmarkItem, ChoiceResponse, ModelResponse, NoulResponse, ScoreCriteria, ScoreResponse
from .http import ProviderError, RetryPolicy, env_api_key, post_json
from .replay import ReplayStore, request_fingerprint


MAX_TYPESAFE_QUESTIONS = 255
MAX_TYPESAFE_PAYLOAD_BYTES = 1_000_000
RECEIPT_VERSION = "typesafe-answer-receipt-v1"
PARSER_VERSION = "typesafe-strict-v2"
EXACT_NORMALIZATION = "identity-v1"
SCORE_NORMALIZATION = "score-two-decimal-joint-simplex-v1"
_SAFE_MODEL = re.compile(r"jev-[0-9][A-Za-z0-9_.-]{0,58}\Z")
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cached_tokens", "total_tokens")


def safe_typesafe_model(value: Any) -> bool:
    return isinstance(value, str) and _SAFE_MODEL.fullmatch(value) is not None


def _number(value: Any) -> bool:
    if type(value) is int:
        return -(2**63) <= value <= 2**63 - 1
    return type(value) is float and math.isfinite(value)


def _invalid(message: str, code: str = "response_invalid") -> None:
    raise ProviderError(message, error_code=code)


def project_typesafe_receipt(item: BenchmarkItem, envelope: Any) -> dict[str, Any]:
    """Copy only recognized judgments and accounting; never retain arbitrary provider text.

    Invalid fields leave constant flags so sanitizing a value cannot accidentally repair it.
    The projection is deliberately independent of parsing/normalization and keeps original
    finite numeric values, including out-of-range values useful to an offline parser.
    """
    receipt: dict[str, Any] = {"receipt_version": RECEIPT_VERSION, "answers": {}, "errors": []}
    errors: set[str] = set()
    if not isinstance(envelope, Mapping):
        receipt["errors"] = ["response_shape_invalid"]
        return receipt
    if set(envelope) - {"model", "answers", "usage", "legend", "receipt_version", "errors"}:
        errors.add("response_fields_invalid")
    if safe_typesafe_model(envelope.get("model")):
        receipt["model"] = envelope["model"]
    else:
        errors.add("response_model_invalid")
    usage = envelope.get("usage")
    if usage is not None:
        receipt["usage"] = {}
        if not isinstance(usage, Mapping):
            errors.add("usage_invalid")
        else:
            for name in _USAGE_FIELDS:
                if name in usage:
                    value = usage[name]
                    if type(value) is int and 0 <= value <= 2**63 - 1:
                        receipt["usage"][name] = value
                    else:
                        errors.add("usage_invalid")
            if not {"input_tokens", "output_tokens"} <= receipt["usage"].keys():
                errors.add("usage_invalid")
    answers = envelope.get("answers")
    if not isinstance(answers, Mapping) or set(answers) != {"answer"}:
        errors.add("answer_keys_invalid")
    answer = answers.get("answer") if isinstance(answers, Mapping) else None
    if not isinstance(answer, Mapping):
        errors.add("answer_shape_invalid")
    else:
        projected: dict[str, Any] = {}
        receipt["answers"]["answer"] = projected
        allowed = {
            "choice": {"type", "choice", "probabilities", "confidence", "legend"},
            "noul": {"type", "noul", "confidence", "legend"},
            "score": {"type", "score", "probabilities", "confidence", "legend"},
        }[item.primitive.value]
        if set(answer) - allowed:
            errors.add("answer_fields_invalid")
        if isinstance(answer.get("type"), str) and answer["type"] in {"choice", "noul", "score"}:
            projected["type"] = answer["type"]
        else:
            errors.add("answer_type_invalid")
        if item.primitive.value == "choice":
            option_ids = {option.id for option in item.criteria.options}
            if isinstance(answer.get("choice"), str) and answer["choice"] in option_ids:
                projected["choice"] = answer["choice"]
            else:
                errors.add("choice_invalid")
        elif item.primitive.value == "score":
            option_ids = {str(index) for index in range(len(item.criteria.levels))}
        else:
            option_ids = set()
        for name in ("score", "noul", "confidence"):
            if name in answer:
                value = answer[name]
                if value is None and name == "confidence":
                    projected[name] = None
                elif _number(value):
                    projected[name] = value
                else:
                    errors.add("numeric_value_invalid")
        if item.primitive.value in {"choice", "score"}:
            probabilities = answer.get("probabilities")
            projected["probabilities"] = {}
            if not isinstance(probabilities, Mapping) or set(probabilities) != option_ids:
                errors.add("probability_keys_invalid")
            if isinstance(probabilities, Mapping):
                for key in sorted(option_ids):
                    if key in probabilities:
                        value = probabilities[key]
                        if _number(value):
                            projected["probabilities"][key] = value
                        else:
                            errors.add("numeric_value_invalid")
    receipt["errors"] = sorted(errors)
    return receipt


def _strict_probability(value: Any, message: str) -> float:
    if not _number(value) or not 0 <= value <= 1:
        _invalid(message)
    return float(value)


def normalize_score_probabilities(score: Any, probabilities: Mapping[str, Any], size: int) -> tuple[dict[str, float], str]:
    """Validate a Score jointly, admitting only feasible two-decimal rounding.

    Individual ±.005 intervals must intersect both the probability simplex and
    the reported expectation interval. Separate sum/residual bounds are not enough.
    Neither the provider mapping nor the receipt is ever modified.
    """
    if not _number(score) or not 0 <= score <= size - 1:
        _invalid("TypeSafe score answer has no valid numeric score")
    if set(probabilities) != {str(index) for index in range(size)}:
        _invalid("TypeSafe score probability keys do not match criteria")
    values = [_strict_probability(probabilities[str(index)], "TypeSafe score probabilities must be numeric in [0, 1]")
              for index in range(size)]
    total = sum(values)
    mean = sum(index * value for index, value in enumerate(values))
    if abs(total - 1) <= 1e-5 and abs(float(score) - mean) <= 1e-5:
        return {str(index): value for index, value in enumerate(values)}, EXACT_NORMALIZATION
    message = "TypeSafe score is inconsistent with probabilities"
    if total <= 0 or any(abs(value * 100 - round(value * 100)) >= 1e-7 for value in [float(score), *values]):
        _invalid(message, "score_expectation_mismatch")
    lower = [max(0.0, value - 0.005) for value in values]
    upper = [min(1.0, value + 0.005) for value in values]
    if sum(lower) > 1 + 1e-9 or sum(upper) < 1 - 1e-9:
        _invalid(message, "score_expectation_mismatch")

    def extreme(reverse: bool) -> float:
        feasible = lower.copy()
        remaining = 1 - sum(feasible)
        for index in sorted(range(size), reverse=reverse):
            extra = min(max(0.0, remaining), upper[index] - feasible[index])
            feasible[index] += extra
            remaining -= extra
        return sum(index * value for index, value in enumerate(feasible))

    if extreme(False) > float(score) + 0.005 + 1e-9 or extreme(True) < float(score) - 0.005 - 1e-9:
        _invalid(message, "score_expectation_mismatch")
    return {str(index): value / total for index, value in enumerate(values)}, SCORE_NORMALIZATION


def parse_typesafe_envelope(item: BenchmarkItem, envelope: Mapping[str, Any], *, expected_model: str | None = None) -> tuple[ModelResponse, str]:
    """Strict shared parser; no string/bool coercion and no schema-error rescue."""
    if not isinstance(envelope, Mapping):
        _invalid("TypeSafe response must be an object")
    validate_typesafe_usage(envelope)
    if expected_model is not None and envelope.get("model") != expected_model:
        _invalid("TypeSafe response model does not match request", "response_model_mismatch")
    answers = envelope.get("answers")
    if not isinstance(answers, Mapping) or set(answers) != {"answer"} or not isinstance(answers.get("answer"), Mapping):
        _invalid("TypeSafe response has no answers.answer object")
    answer = answers["answer"]
    if answer.get("type") != item.primitive.value:
        _invalid("TypeSafe answer type does not match question type")
    confidence = answer.get("confidence")
    if confidence is not None:
        _strict_probability(confidence, "TypeSafe confidence must be numeric in [0, 1]")
    try:
        if item.primitive.value == "noul":
            value = _strict_probability(answer.get("noul"), "TypeSafe noul must be numeric in [0, 1]")
            return NoulResponse(probability=value), EXACT_NORMALIZATION
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, Mapping):
            _invalid("TypeSafe probabilities must be an object")
        if item.primitive.value == "choice":
            options = {option.id for option in item.criteria.options}
            if set(probabilities) != options:
                _invalid("TypeSafe choice probability keys do not match criteria")
            choice = answer.get("choice")
            if not isinstance(choice, str) or choice not in options:
                _invalid("TypeSafe choice is not in criteria")
            values = {key: _strict_probability(value, "TypeSafe choice probabilities must be numeric in [0, 1]")
                      for key, value in probabilities.items()}
            if abs(sum(values.values()) - 1) > 1e-5 or values[choice] < max(values.values()) - 1e-8:
                _invalid("TypeSafe choice is inconsistent with probabilities")
            return ChoiceResponse(option_id=choice, probabilities=values, confidence=confidence), EXACT_NORMALIZATION
        criteria = item.criteria
        if not isinstance(criteria, ScoreCriteria):
            _invalid("score item has non-score criteria")
        values = [level.value for level in criteria.levels]
        normalized, version = normalize_score_probabilities(answer.get("score"), probabilities, len(values))
        mapped = {str(value): normalized[str(index)] for index, value in enumerate(values)}
        weighted = sum(normalized[str(index)] * value for index, value in enumerate(values))
        return ScoreResponse(score=weighted, probabilities=mapped, confidence=confidence), version
    except ValidationError:
        _invalid("TypeSafe answer failed response schema", "typed_response_validation")


def parse_typesafe_receipt(item: BenchmarkItem, receipt: Mapping[str, Any], *, expected_model: str) -> tuple[ModelResponse, str]:
    """Offline: parse a minimal receipt, never consult a credential or transport."""
    if receipt.get("receipt_version") != RECEIPT_VERSION or receipt.get("errors") != []:
        _invalid("TypeSafe receipt contains invalid fields", "receipt_invalid")
    if project_typesafe_receipt(item, receipt) != receipt:
        _invalid("TypeSafe receipt is not a minimal projection", "receipt_invalid")
    return parse_typesafe_envelope(item, receipt, expected_model=expected_model)


def _question_key(index: int) -> str:
    return "answer" if index == 0 else f"answer_{index + 1}"


def _validate_question(question: Mapping[str, Any]) -> None:
    question_type = question.get("type")
    instructions = question.get("instructions")
    criteria = question.get("criteria")
    if question_type not in {"choice", "noul", "score"}:
        raise ValueError("TypeSafe question type must be choice, noul, or score")
    if not isinstance(instructions, (str, dict, list)) or not instructions:
        raise ValueError("TypeSafe question instructions must be non-empty JSON content")
    if question_type == "choice":
        if not isinstance(criteria, dict) or not 2 <= len(criteria) <= 255:
            raise ValueError("TypeSafe Choice criteria must contain 2-255 options")
    elif question_type == "noul":
        if not isinstance(criteria, dict) or set(criteria) != {"true", "false"}:
            raise ValueError("TypeSafe Noul criteria must define true and false")
    elif not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
        raise ValueError("TypeSafe Score criteria must contain 2-10 levels")


def validate_typesafe_payload(payload: Mapping[str, Any]) -> None:
    """Fail locally on malformed or unexpectedly large requests before any transport call."""

    if set(payload) != {"state", "model", "questions"}:
        raise ValueError("TypeSafe payload fields must be exactly state, model, and questions")
    if not isinstance(payload.get("state"), (str, dict, list)):
        raise ValueError("TypeSafe state must be a string, object, or array")
    if not isinstance(payload.get("model"), str) or not payload["model"].strip():
        raise ValueError("TypeSafe model must be a non-empty string")
    questions = payload.get("questions")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= MAX_TYPESAFE_QUESTIONS:
        raise ValueError(f"TypeSafe questions must contain 1-{MAX_TYPESAFE_QUESTIONS} entries")
    for question_id, question in questions.items():
        if not isinstance(question_id, str) or not question_id or not isinstance(question, Mapping):
            raise ValueError("TypeSafe questions must map non-empty IDs to question objects")
        _validate_question(question)
    try:
        payload_bytes = len(orjson.dumps(payload))
    except (TypeError, orjson.JSONEncodeError) as exc:
        raise ValueError("TypeSafe payload must be JSON serializable") from exc
    if payload_bytes > MAX_TYPESAFE_PAYLOAD_BYTES:
        raise ValueError(
            f"TypeSafe payload is {payload_bytes} bytes; local safety limit is {MAX_TYPESAFE_PAYLOAD_BYTES}"
        )


def validate_typesafe_usage(envelope: Mapping[str, Any]) -> None:
    """Validate documented token accounting when the provider includes usage."""

    usage = envelope.get("usage")
    if usage is None:
        return
    if not isinstance(usage, Mapping) or not {"input_tokens", "output_tokens"} <= set(usage):
        raise ProviderError("TypeSafe usage must contain input_tokens and output_tokens")
    for name in ("input_tokens", "output_tokens"):
        if not isinstance(usage[name], int) or isinstance(usage[name], bool) or usage[name] < 0:
            raise ProviderError("TypeSafe token usage values must be non-negative integers")


class TypeSafeJevAdapter:
    def __init__(
        self,
        *,
        base_url: str = "https://api.typesafe.ai",
        model: str = "jev-1.13.0",
        api_key_env: str = "TYPESAFE_API_KEY",
        timeout: float = 60.0,
        retry: RetryPolicy | None = None,
        replay_path: str | Path | None = None,
        mock: bool = False,
        transport: Callable[..., dict[str, Any]] = post_json,
    ) -> None:
        self.url = base_url.rstrip("/") + "/v1/systemone"
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retry = retry or RetryPolicy()
        self.replay = ReplayStore(replay_path)
        self.mock = mock
        self.transport = transport

    @staticmethod
    def _question(item: BenchmarkItem) -> dict[str, Any]:
        return {
            "type": item.primitive.value,
            "instructions": question_instructions(item),
            "criteria": provider_criteria(item),
        }

    def request_payload(self, item: BenchmarkItem) -> dict[str, Any]:
        """Construct the correct single-question path before any optional batching."""

        return self.request_payload_batch([item])

    def request_payload_batch(self, items: Sequence[BenchmarkItem]) -> dict[str, Any]:
        """Batch independent questions only when they share exactly the same evidence state."""

        if not items:
            raise ValueError("TypeSafe batch must contain at least one item")
        first_state = items[0].state
        if any(item.state != first_state for item in items[1:]):
            raise ValueError("TypeSafe batching requires identical state for every independent question")
        payload = {
            "state": first_state,
            "model": self.model,
            "questions": {_question_key(index): self._question(item) for index, item in enumerate(items)},
        }
        validate_typesafe_payload(payload)
        return payload

    @staticmethod
    def _parse_envelope(item: BenchmarkItem, envelope: Mapping[str, Any]) -> ModelResponse:
        return parse_typesafe_envelope(item, envelope)[0]

    def infer(self, item: BenchmarkItem) -> ModelResponse:
        payload = self.request_payload(item)
        request_id = request_fingerprint("typesafe", payload)
        envelope = self.replay.get(request_id)
        if envelope is None:
            if self.mock:
                raise ProviderError(f"mock replay miss: {request_id}")
            envelope = self.transport(
                self.url,
                payload,
                headers={"Authorization": f"Bearer {env_api_key(self.api_key_env)}"},
                timeout=self.timeout,
                retry=self.retry,
            )
            self.replay.append("typesafe", request_id, envelope)
        return self._parse_envelope(item, envelope)

    def infer_batch(self, items: Sequence[BenchmarkItem]) -> list[ModelResponse]:
        """Infer independent same-state questions in one request while preserving item order."""

        if len(items) == 1:
            return [self.infer(items[0])]
        payload = self.request_payload_batch(items)
        request_id = request_fingerprint("typesafe", payload)
        envelope = self.replay.get(request_id)
        if envelope is None:
            if self.mock:
                raise ProviderError(f"mock replay miss: {request_id}")
            envelope = self.transport(
                self.url,
                payload,
                headers={"Authorization": f"Bearer {env_api_key(self.api_key_env)}"},
                timeout=self.timeout,
                retry=self.retry,
            )
            self.replay.append("typesafe", request_id, envelope)
        validate_typesafe_usage(envelope)
        answers = envelope.get("answers")
        if not isinstance(answers, Mapping):
            raise ProviderError("TypeSafe response has no answers object")
        responses: list[ModelResponse] = []
        for index, item in enumerate(items):
            key = _question_key(index)
            answer = answers.get(key)
            if not isinstance(answer, Mapping):
                raise ProviderError(f"TypeSafe response has no answers.{key} object")
            responses.append(self._parse_envelope(item, {"answers": {"answer": answer}}))
        return responses
