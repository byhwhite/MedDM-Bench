"""Request fingerprinting and offline mock/replay storage."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import _json_compat as orjson

from ..io import AppendOnlyJsonlWriter, iter_jsonl


def request_fingerprint(provider: str, payload: Mapping[str, Any]) -> str:
    canonical = orjson.dumps({"provider": provider, "payload": payload}, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha256(canonical).hexdigest()


class ReplayStore:
    """Read existing responses by request hash and append newly obtained responses."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self._records: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            for value in iter_jsonl(self.path):
                if isinstance(value, dict) and isinstance(value.get("request_id"), str):
                    self._records[value["request_id"]] = value

    def get(self, request_id: str) -> dict[str, Any] | None:
        record = self._records.get(request_id)
        response = record.get("response") if record else None
        return dict(response) if isinstance(response, dict) else None

    def append(self, provider: str, request_id: str, response: Mapping[str, Any]) -> bool:
        if self.path is None or request_id in self._records:
            return False
        record = {"request_id": request_id, "provider": provider, "response": dict(response)}
        with AppendOnlyJsonlWriter(self.path, id_field="request_id", resume=True, fsync_every=1) as writer:
            written = writer.append(record)
        if written:
            self._records[request_id] = record
        return written
