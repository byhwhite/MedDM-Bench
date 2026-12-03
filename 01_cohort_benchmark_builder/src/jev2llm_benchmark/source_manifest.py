"""Source inventory manifests without copying or modifying source data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from .io import sha256_file


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    relative_path: str
    size_bytes: int
    mtime_ns: int
    sha256: str | None


@dataclass(frozen=True, slots=True)
class SourceManifest:
    schema_version: str
    generated_at: str
    source_name: str
    source_root: str
    file_count: int
    total_bytes: int
    entries: tuple[ManifestEntry, ...]
    manifest_sha256: str


def _iter_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def parse_checksum_manifest(path: str | Path) -> dict[str, str]:
    """Parse official SHA-256 checksum files in common '<hash>  <path>' form."""

    checksums: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        digest, relative = parts
        relative = relative.lstrip("*./")
        if all(character in "0123456789abcdefABCDEF" for character in digest):
            checksums[Path(relative).as_posix()] = digest.lower()
    return checksums


def build_source_manifest(
    source_root: str | Path,
    *,
    source_name: str,
    hash_files: bool = True,
    checksums: Mapping[str, str] | None = None,
) -> SourceManifest:
    root = Path(source_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    entries: list[ManifestEntry] = []
    total_bytes = 0
    for path in _iter_files(root):
        stat = path.stat()
        total_bytes += stat.st_size
        relative_path = path.relative_to(root).as_posix()
        official = checksums.get(relative_path) if checksums is not None else None
        entries.append(
            ManifestEntry(
                relative_path=relative_path,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                sha256=official or (sha256_file(path) if hash_files else None),
            )
        )
    canonical = json.dumps([asdict(entry) for entry in entries], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return SourceManifest(
        schema_version="1.0.0",
        generated_at=datetime.now(timezone.utc).isoformat(),
        source_name=source_name,
        source_root=str(root),
        file_count=len(entries),
        total_bytes=total_bytes,
        entries=tuple(entries),
        manifest_sha256=digest,
    )


def write_manifest(path: str | Path, manifest: SourceManifest) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(manifest)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
