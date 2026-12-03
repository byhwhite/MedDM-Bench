"""Gold-free multi-Noul adapter with persist-before-parse research receipts.

Technical basis: https://docs.typesafe.ai/primitives/noul.md explicitly supports
one Noul per independent condition, together over shared state (also /api.md).
Caller owns durable attempts/transactions: send once, project, COMMIT, then parse.
Receipts are not identity attestations: bind item/options and exact request hash
externally, including model and parser version. No ledger lives in this adapter.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
import math
from typing import Any

from ..composite import CompositeItem, validate_probabilities
from .http import ProviderError, RetryPolicy, env_api_key, post_json
from .typesafe import safe_typesafe_model, validate_typesafe_payload

RECEIPT_VERSION = "composite-noul-receipt-v2"
PARSER_VERSION = "composite-noul-strict-v2"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cached_tokens", "total_tokens")


def composite_request(item: CompositeItem, *, model: str = MODEL) -> dict[str, Any]:
    """One whole question, one HTTP request, N independent Noul judgments.

    Only public state and instructions are sent. Never accepts gold/provenance.
    The generator owns masking/leakage review of public state and claim text.
    """
    if not isinstance(item, CompositeItem):
        raise ValueError("composite_item_required")
    if not safe_typesafe_model(model):
        raise ValueError("composite_pinned_model_required")
    if item.research_kind == "report_linked_diagnostic":
        criteria = {
            "true": "The source report explicitly links this claim, as specified by the question.",
            "false": "The source report does not explicitly link this claim, as specified by the question.",
        }
    else:
        criteria = {"true": "The supplied evidence supports this claim.",
                    "false": "The supplied evidence does not support this claim."}
    payload = {
        "state": deepcopy(item.state),
        "model": model,
        "questions": {
            option.id: {
                "type": "noul",
                "instructions": {
                    "question": item.question,
                    "instructions": item.criteria.instructions,
                    "condition": option.label,
                    "independence": "Judge this claim independently; other claims may also hold.",
                },
                "criteria": dict(criteria),
            }
            for option in item.criteria.options
        },
    }
    validate_typesafe_payload(payload)
    return payload


def _number(value: Any) -> bool:
    return (type(value) is int and -(2**63) <= value <= 2**63 - 1
            or type(value) is float and math.isfinite(value))


def project_composite_receipt(item: CompositeItem, envelope: Any) -> dict[str, Any]:
    """Project BEFORE semantic parsing, even on malformed/partial responses.

    Retain known-option finite numbers (including out-of-range values), safe model,
    integer usage, recognized primitive tags and constant error flags only. Never
    retain unknown keys, provider text or secrets. Flags prevent sanitization from
    repairing an invalid response. This function never calls either strict parser.
    """
    receipt: dict[str, Any] = {"receipt_version": RECEIPT_VERSION, "answers": {}, "errors": []}
    errors: set[str] = set()
    if not isinstance(envelope, Mapping):
        receipt["errors"] = ["response_shape_invalid"]
        return receipt
    if set(envelope) - {"model", "answers", "usage", "legend"}:
        errors.add("response_fields_invalid")
    if safe_typesafe_model(envelope.get("model")):
        receipt["model"] = envelope["model"]
    else:
        errors.add("response_model_invalid")
    if "usage" in envelope:
        usage = envelope["usage"]
        receipt["usage"] = {}
        if not isinstance(usage, Mapping):
            errors.add("usage_invalid")
        else:
            if set(usage) - set(_USAGE_FIELDS):
                errors.add("usage_fields_invalid")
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
    option_ids = {o.id for o in item.criteria.options}
    if not isinstance(answers, Mapping) or set(answers) != option_ids:
        errors.add("answer_keys_invalid")
    for option in item.criteria.options:
        answer = answers.get(option.id) if isinstance(answers, Mapping) else None
        if not isinstance(answer, Mapping):
            errors.add("answer_shape_invalid")
            continue
        projected: dict[str, Any] = {}
        receipt["answers"][option.id] = projected
        if set(answer) - {"type", "noul", "legend"}:
            errors.add("answer_fields_invalid")
        kind = answer.get("type")
        if isinstance(kind, str) and kind in {"choice", "noul", "score"}:
            projected["type"] = kind
        else:
            errors.add("answer_type_invalid")
        value = answer.get("noul")
        if _number(value):
            projected["noul"] = value
        else:
            errors.add("numeric_value_invalid")
    receipt["errors"] = sorted(errors)
    return receipt


def parse_composite_receipt(
    item: CompositeItem, receipt: Any, *, expected_model: str = MODEL,
) -> dict[str, float]:
    """Offline strict parsing AFTER caller commits receipt and external identity bind.

    The receipt cannot prove which item/option meanings were requested, even if its
    option IDs match. Caller MUST check frozen item/options and exact request hash.
    """
    if (not isinstance(receipt, Mapping)
            or receipt.get("receipt_version") != RECEIPT_VERSION
            or receipt.get("errors") != []
            or set(receipt) - {"receipt_version", "answers", "errors", "model", "usage"}):
        raise ProviderError("composite_receipt_invalid", error_code="receipt_invalid")
    raw = {key: value for key, value in receipt.items() if key not in {"receipt_version", "errors"}}
    if project_composite_receipt(item, raw) != receipt:
        raise ProviderError("composite_receipt_invalid", error_code="receipt_invalid")
    if not safe_typesafe_model(expected_model) or receipt.get("model") != expected_model:
        raise ProviderError("composite_response_model_mismatch", error_code="response_model_mismatch")
    answers = receipt["answers"]
    if any(answer.get("type") != "noul" for answer in answers.values()):
        raise ProviderError("composite_answer_primitive_invalid", error_code="response_invalid")
    try:
        return validate_probabilities(item, {key: answer.get("noul") for key, answer in answers.items()})
    except ValueError:
        raise ProviderError("composite_probability_invalid", error_code="response_invalid") from None


def parse_composite_envelope(
    item: CompositeItem, envelope: Any, *, expected_model: str | None = None,
) -> dict[str, float]:
    """Convenience strict parser; durable callers instead project, COMMIT, parse."""
    return parse_composite_receipt(item, project_composite_receipt(item, envelope),
                                   expected_model=MODEL if expected_model is None else expected_model)


class CompositeTypeSafeAdapter:
    def __init__(
        self, *, model: str = MODEL, base_url: str = "https://api.typesafe.ai",
        api_key_env: str = "TYPESAFE_API_KEY", timeout: float = 60.0,
        retry: RetryPolicy | None = None, transport: Callable[..., dict[str, Any]] = post_json,
    ) -> None:
        if base_url.rstrip("/") != "https://api.typesafe.ai":
            raise ValueError("composite_endpoint_must_be_pinned_https")
        if not safe_typesafe_model(model):
            raise ValueError("composite_pinned_model_required")
        self.model, self.api_key_env, self.timeout = model, api_key_env, timeout
        self.url = ENDPOINT
        self.retry, self.transport = retry or RetryPolicy(max_attempts=1), transport

    def request_payload(self, item: CompositeItem) -> dict[str, Any]:
        return composite_request(item, model=self.model)

    def infer(self, item: CompositeItem) -> dict[str, float]:
        """Non-durable convenience API, NOT a recoverable execution transaction.

        Durable runners own attempt/receipt persistence and call transport directly
        using request_payload, then project_composite_receipt, commit, and parse.
        """
        payload = self.request_payload(item)
        envelope = self.transport(
            self.url, payload, headers={"Authorization": f"Bearer {env_api_key(self.api_key_env)}"},
            timeout=self.timeout, retry=self.retry,
        )
        return parse_composite_envelope(item, envelope, expected_model=self.model)
