"""Central safe error metadata and finite audit-code helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_SAFE_CODE = re.compile(r"^[a-z][a-z0-9_.-]{0,199}$")


def safe_code(value: Any, *, default: str = "error.unspecified") -> str:
    """Return a bounded machine code, never free text."""

    if isinstance(value, str):
        normalized = value.strip().lower().replace(" ", "_")
        if _SAFE_CODE.fullmatch(normalized):
            return normalized
    return default


def safe_validation_errors(errors: Any) -> tuple[dict[str, Any], ...]:
    """Keep only loc/type/code from validation errors.

    Pydantic input values, context, messages, URLs, exception strings, source
    text, and provider bodies are deliberately discarded.
    """

    if hasattr(errors, "errors"):
        try:
            errors = errors.errors(include_url=False, include_context=False, include_input=False)
        except Exception:
            return ()
    if not isinstance(errors, (list, tuple)):
        return ()
    safe: list[dict[str, Any]] = []
    for error in errors[:50]:
        if not isinstance(error, Mapping):
            continue
        raw_loc = error.get("loc", ())
        loc = [part for part in raw_loc if isinstance(part, (str, int))][:20] if isinstance(raw_loc, (list, tuple)) else []
        error_type = safe_code(error.get("type"), default="validation_error")
        code = safe_code(error.get("code"), default=error_type)
        safe.append({"loc": loc, "type": error_type, "code": code})
    return tuple(safe)


def safe_exception_code(exc: BaseException) -> str:
    """Map exceptions to a finite code suitable for CLI stderr."""

    explicit = getattr(exc, "error_code", None)
    if explicit:
        return safe_code(explicit, default="error.provider")
    if isinstance(exc, FileNotFoundError):
        return "io.file_not_found"
    if isinstance(exc, FileExistsError):
        return "io.file_exists"
    if isinstance(exc, PermissionError):
        return "io.permission_denied"
    if isinstance(exc, OSError):
        return "io.error"
    if isinstance(exc, ValueError):
        return "validation.error"
    return "error.internal"
