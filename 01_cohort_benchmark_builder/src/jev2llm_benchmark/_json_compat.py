"""Optional orjson compatibility wrapper with stdlib json fallback."""

from __future__ import annotations

import json as _json
from typing import Any

try:
    import orjson as _orjson  # type: ignore[import-not-found]
    OPT_SORT_KEYS = _orjson.OPT_SORT_KEYS
    JSONDecodeError = _orjson.JSONDecodeError
    JSONEncodeError = _orjson.JSONEncodeError

    def dumps(obj: Any, *, option: int = 0) -> bytes:
        return _orjson.dumps(obj, option=option)

    def loads(data: bytes | str) -> Any:
        return _orjson.loads(data)

except ImportError:  # pragma: no cover - fallback when orjson is absent
    OPT_SORT_KEYS = 1

    class JSONDecodeError(ValueError):
        pass

    class JSONEncodeError(TypeError):
        pass

    def dumps(obj: Any, *, option: int = 0) -> bytes:
        try:
            return _json.dumps(
                obj,
                ensure_ascii=False,
                sort_keys=bool(option & OPT_SORT_KEYS),
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise JSONEncodeError(str(exc)) from exc

    def loads(data: bytes | str) -> Any:
        try:
            return _json.loads(data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data)
        except Exception as exc:
            raise JSONDecodeError(str(exc)) from exc
