"""Reproducible run manifests for git and non-git source trees."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io import sha256_file

_EXCLUDED_PARTS = {".git", ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache"}
_EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def source_tree_hash(root: str | Path) -> dict[str, Any]:
    """Hash source paths and bytes deterministically, without requiring git."""

    source_root = Path(root).resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(source_root)
    entries: list[dict[str, Any]] = []
    for path in sorted(source_root.rglob("*")):
        relative = path.relative_to(source_root)
        if not path.is_file() or any(part in _EXCLUDED_PARTS for part in relative.parts):
            continue
        if path.suffix in _EXCLUDED_SUFFIXES:
            continue
        entries.append(
            {
                "path": relative.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "method": "source_tree_sha256",
        "root": str(source_root),
        "file_count": len(entries),
        "tree_sha256": canonical_hash(entries),
    }


def _file_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return records


def _source_manifest_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "source_name": payload.get("source_name"),
                "declared_manifest_sha256": payload.get("manifest_sha256"),
            }
        )
    return records


def build_run_manifest(
    *,
    code_root: str | Path,
    config_paths: Iterable[str | Path] = (),
    schema_paths: Iterable[str | Path] = (),
    prompt_paths: Iterable[str | Path] = (),
    source_manifest_paths: Iterable[str | Path] = (),
    model: str,
    seed: int,
    command: Sequence[str] | str,
    inline_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    command_value: list[str] | str = list(command) if not isinstance(command, str) else command
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "code_tree": source_tree_hash(code_root),
        "configs": _file_records(config_paths),
        "schemas": _file_records(schema_paths),
        "prompts": _file_records(prompt_paths),
        "source_manifests": _source_manifest_records(source_manifest_paths),
        "model": model,
        "seed": seed,
        "command": command_value,
    }
    if inline_config is not None:
        payload = dict(inline_config)
        manifest["inline_config"] = {"value": payload, "sha256": canonical_hash(payload)}
    manifest["manifest_sha256"] = canonical_hash({key: value for key, value in manifest.items() if key != "generated_at"})
    return manifest


def write_run_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
        os.chmod(destination, 0o600)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
