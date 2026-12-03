"""Generic OpenAI-compatible HTTP chat-completions adapter with offline replay."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .._json_compat import loads as json_loads, dumps as json_dumps, JSONDecodeError
from ..prompts import build_messages
from ..schemas import BenchmarkItem, ModelResponse
from .http import ProviderError, RetryPolicy, env_api_key, post_json
from .replay import ReplayStore, request_fingerprint


class OpenAICompatAdapter:
    """Adapter for any OpenAI-compatible ``/chat/completions`` JSON endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        retry: RetryPolicy | None = None,
        replay_path: str | Path | None = None,
        mock: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retry = retry or RetryPolicy()
        self.replay = ReplayStore(replay_path) if replay_path else None
        self.mock = mock

    def infer(self, item: BenchmarkItem) -> ModelResponse:
        messages = build_messages(item)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        fp = request_fingerprint({"url": self.base_url, "payload": payload})
        if self.replay is not None:
            cached = self.replay.get(fp)
            if cached is not None:
                return ModelResponse.model_validate(cached)
        if self.mock:
            raise ProviderError(f"Offline replay miss for item {item.item_id}", error_code="replay_miss")

        api_key = env_api_key(self.api_key_env)
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        envelope = post_json(
            url,
            payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
            retry=self.retry,
        )
        content = _extract_content(envelope)
        parsed = ModelResponse.model_validate(content)
        if self.replay is not None:
            self.replay.put(fp, parsed.model_dump(mode="json"))
        return parsed


class OpenAICompatStructuringAdapter(OpenAICompatAdapter):
    """Generic structuring adapter compatible with OpenAI-style endpoints."""

    def structure(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = {
            "model": self.model,
            "temperature": 0.0,
            "messages": list(payload.get("messages", ())),
            "response_format": {"type": "json_object"},
        }
        fp = request_fingerprint({"url": self.base_url, "payload": req})
        if self.replay is not None:
            cached = self.replay.get(fp)
            if isinstance(cached, dict):
                return cached
        if self.mock:
            raise ProviderError("Offline replay miss", error_code="replay_miss")
        api_key = env_api_key(self.api_key_env)
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        envelope = post_json(
            url,
            req,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=self.timeout,
            retry=self.retry,
        )
        parsed = _extract_content(envelope)
        if self.replay is not None:
            self.replay.put(fp, parsed)
        return parsed


def _extract_content(envelope: Any) -> dict[str, Any]:
    if not isinstance(envelope, Mapping):
        raise ProviderError("Response envelope must be a JSON object", error_code="response_invalid")
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("Missing choices in response", error_code="response_invalid")
    msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    content = msg.get("content") if isinstance(msg, Mapping) else None
    if isinstance(content, Mapping):
        return dict(content)
    if not isinstance(content, str):
        raise ProviderError("Missing string message content", error_code="response_invalid")
    try:
        obj = json_loads(content)
    except JSONDecodeError as exc:
        raise ProviderError("Assistant content is not valid JSON", error_code="response_invalid") from exc
    if not isinstance(obj, Mapping):
        raise ProviderError("Parsed content is not a JSON object", error_code="response_invalid")
    return dict(obj)


__all__ = ["OpenAICompatAdapter", "OpenAICompatStructuringAdapter"]
