"""Small standard-library JSON HTTP client with bounded retry and jitter."""

from __future__ import annotations

import os
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import json

from .. import _json_compat as orjson

from ..safety import safe_validation_errors


class ProviderError(RuntimeError):
    """Provider failure carrying only safe metadata, never request/response bodies.

    ``retryable`` means one specific thing: **the request provably did not reach the
    model**. That is true of a 429, of a 5xx, and of a transport exception, and it is
    what makes re-sending the same bytes safe -- no answer was produced, so no answer
    is being selected among. It is false when a response was received, including a
    deterministic 4xx refusal and an undecodable body: those are observations, and
    sending again would be a second draw rather than a retry.

    Callers that commit one attempt per item (the research runners) key their retry
    policy on this flag rather than on the status code, so a 429 cannot silently
    consume an item's single attempt.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        validation_errors: Any = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.validation_errors = safe_validation_errors(validation_errors)
        self.retryable = retryable

    @property
    def is_structured_output_schema_error(self) -> bool:
        return self.status_code == 400 and self.error_code == "structured_output_schema_incompatible"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: float = 0.25

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if min(self.base_delay, self.max_delay, self.jitter) < 0:
            raise ValueError("retry delays must be non-negative")


def env_api_key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ProviderError(f"missing API key environment variable: {name}")
    return value


def _retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _http_error_code(
    status: int,
    headers: Mapping[str, Any] | None,
    raw_body: bytes = b"",
) -> str | None:
    """Classify explicit schema/refusal codes without retaining or exposing bodies."""

    if status != 400:
        return None
    for name in ("X-Error-Code", "OpenAI-Error-Code"):
        value = headers.get(name) if headers is not None else None
        if isinstance(value, str) and value.strip():
            normalized = value.strip().lower().replace("-", "_")
            if normalized in {
                "invalid_json_schema",
                "json_schema_not_supported",
                "response_format_json_schema_not_supported",
                "structured_output_schema_incompatible",
                "unsupported_json_schema",
            }:
                return "structured_output_schema_incompatible"
    if not raw_body:
        return None
    try:
        decoded = orjson.loads(raw_body)
    except orjson.JSONDecodeError:
        return None
    fragments: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, str):
            fragments.append(value.lower())
        elif isinstance(value, Mapping):
            for key, child in value.items():
                if str(key).lower() in {"code", "message", "param", "type", "error"}:
                    collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(decoded)
    provider_detail = None
    if isinstance(decoded, Mapping) and isinstance(decoded.get("detailMessage"), str):
        # Some OpenAI-compatible gateways wrap JSON in a string followed by metadata.
        # Inspect only structured error codes; never expose arbitrary body text.
        try:
            provider_detail, _ = json.JSONDecoder().raw_decode(decoded["detailMessage"].lstrip())
        except ValueError:
            provider_detail = None
        collect(provider_detail)
    for body in (decoded, provider_detail):
        error = body.get("error") if isinstance(body, Mapping) else None
        if isinstance(error, Mapping) and error.get("code") == "content_policy_violation":
            return "content_policy_violation"
    text = " ".join(fragments)
    mentions_schema = any(token in text for token in ("json_schema", "json schema", "structured output"))
    mentions_response_format = "response_format" in text or "response format" in text
    incompatible = any(token in text for token in ("unsupported", "not supported", "invalid", "incompatible"))
    if incompatible and (mentions_schema or mentions_response_format):
        return "structured_output_schema_incompatible"
    return None


def post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str],
    timeout: float,
    retry: RetryPolicy,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    random_value: Callable[[], float] = random.random,
) -> dict[str, Any]:
    """POST JSON and strictly decode one JSON object; never include the body in errors."""

    if timeout <= 0:
        raise ValueError("timeout must be positive")
    body = orjson.dumps(payload)
    request = urllib.request.Request(url, data=body, method="POST")
    for key, value in headers.items():
        request.add_header(key, value)
    request.add_header("Content-Type", "application/json")
    request.add_header("Accept", "application/json")

    for attempt in range(1, retry.max_attempts + 1):
        try:
            with opener(request, timeout=timeout) as response:
                status_value = getattr(response, "status", None)
                status = int(status_value if status_value is not None else response.getcode())
                raw = response.read()
            if not 200 <= status < 300:
                raise ProviderError(f"HTTP {status}", status_code=status,
                                    retryable=_retryable_status(status))
            try:
                decoded = orjson.loads(raw)
            except orjson.JSONDecodeError:
                raise ProviderError("provider returned invalid JSON", error_code="response_decode_failure") from None
            if not isinstance(decoded, dict):
                raise ProviderError("provider response must be a JSON object", error_code="response_decode_failure")
            return decoded
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if not _retryable_status(status) or attempt >= retry.max_attempts:
                error_body = exc.read() if status == 400 and exc.fp is not None else b""
                error_code = _http_error_code(status, exc.headers, error_body)
                raise ProviderError(
                    f"HTTP {status}",
                    status_code=status,
                    error_code=error_code,
                    retryable=_retryable_status(status),
                ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt >= retry.max_attempts:
                raise ProviderError(f"transport failure: {type(exc).__name__}",
                                    error_code="transport_failure", retryable=True) from None
        if attempt < retry.max_attempts:
            delay = min(retry.max_delay, retry.base_delay * (2 ** (attempt - 1)))
            delay += retry.jitter * random_value()
            sleep(delay)
    raise ProviderError("request attempts exhausted", error_code="attempts_exhausted", retryable=True)
