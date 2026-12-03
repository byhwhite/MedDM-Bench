"""Streaming JSONL/GZ I/O, append-only resume, and atomic sharded publication."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, TextIO, TypeVar

from . import _json_compat as orjson
from pydantic import BaseModel, ValidationError

from .safety import safe_validation_errors

T = TypeVar("T")


def _open_binary_reader(path: Path) -> BinaryIO:
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def _open_binary_writer(path: Path, mode: str) -> BinaryIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode)  # type: ignore[return-value]
    return path.open(mode)


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    """Yield one decoded JSON value at a time without loading the file."""

    source = Path(path)
    with _open_binary_reader(source) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield orjson.loads(line)
            except orjson.JSONDecodeError:
                raise ValueError(f"io.invalid_json line={line_number}") from None


def iter_models(path: str | Path, model: type[T]) -> Iterator[T]:
    for line_number, value in enumerate(iter_jsonl(path), 1):
        try:
            if not issubclass(model, BaseModel):
                raise TypeError("model must be a pydantic BaseModel type")
            yield model.model_validate(value)  # type: ignore[attr-defined]
        except ValidationError as exc:
            errors = safe_validation_errors(exc)
            codes = ",".join(error["code"] for error in errors) or "validation_error"
            raise ValueError(f"schema.validation_failed line={line_number} codes={codes}") from None
        except (TypeError, ValueError):
            raise ValueError(f"schema.validation_failed line={line_number}") from None


def _json_bytes(record: Any) -> bytes:
    if isinstance(record, BaseModel):
        record = record.model_dump(mode="json")
    return orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE | orjson.OPT_SORT_KEYS)


class AppendOnlyJsonlWriter:
    """Append records durably; optionally skip item IDs already present after resume."""

    def __init__(
        self,
        path: str | Path,
        *,
        id_field: str = "item_id",
        resume: bool = True,
        fsync_every: int = 1000,
    ) -> None:
        self.path = Path(path)
        self.id_field = id_field
        self.resume = resume
        self.fsync_every = max(1, fsync_every)
        self._seen: set[str] = set()
        self._handle: BinaryIO | None = None
        self._pending = 0

    def __enter__(self) -> AppendOnlyJsonlWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.resume and self.path.exists():
            for record in iter_jsonl(self.path):
                if isinstance(record, dict) and self.id_field in record:
                    self._seen.add(str(record[self.id_field]))
        mode = "ab"
        self._handle = _open_binary_writer(self.path, mode)
        return self

    def append(self, record: Any) -> bool:
        if self._handle is None:
            raise RuntimeError("writer is not open")
        value = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
        if not isinstance(value, dict):
            raise TypeError("append-only records must be JSON objects")
        record_id = value.get(self.id_field)
        if record_id is not None and str(record_id) in self._seen:
            return False
        self._handle.write(_json_bytes(value))
        if record_id is not None:
            self._seen.add(str(record_id))
        self._pending += 1
        if self._pending >= self.fsync_every:
            self.flush()
        return True

    def flush(self) -> None:
        if self._handle is None:
            return
        self._handle.flush()
        raw = getattr(self._handle, "fileobj", self._handle)
        fileno = getattr(raw, "fileno", None)
        if callable(fileno):
            os.fsync(fileno())
        self._pending = 0

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._handle is not None:
            self.flush()
            self._handle.close()
            self._handle = None


def write_jsonl_atomic(path: str | Path, records: Iterable[Any]) -> int:
    """Write a complete file in staging and replace the destination atomically."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp.{os.getpid()}{''.join(destination.suffixes)}")
    count = 0
    try:
        with _open_binary_writer(temporary, "wb") as handle:
            for record in records:
                handle.write(_json_bytes(record))
                count += 1
            handle.flush()
            raw = getattr(handle, "fileobj", handle)
            fileno = getattr(raw, "fileno", None)
            if callable(fileno):
                os.fsync(fileno())
        os.replace(temporary, destination)
        return count
    finally:
        temporary.unlink(missing_ok=True)


def write_shards_atomic(
    output_dir: str | Path,
    records: Iterable[Any],
    *,
    prefix: str = "benchmark",
    records_per_shard: int = 5000,
    gzip_output: bool = True,
) -> list[Path]:
    """Publish a small number of large shards using an atomic directory rename."""

    if records_per_shard <= 0:
        raise ValueError("records_per_shard must be positive")
    destination = Path(output_dir)
    staging = destination.with_name(destination.name + f".staging.{os.getpid()}")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    shard_paths: list[Path] = []
    try:
        iterator = iter(records)
        shard_index = 0
        while True:
            batch: list[Any] = []
            try:
                for _ in range(records_per_shard):
                    batch.append(next(iterator))
            except StopIteration:
                pass
            if not batch:
                break
            suffix = ".jsonl.gz" if gzip_output else ".jsonl"
            shard = staging / f"{prefix}-{shard_index:05d}{suffix}"
            write_jsonl_atomic(shard, batch)
            shard_paths.append(shard)
            shard_index += 1
        if destination.exists():
            raise FileExistsError(f"refusing to replace existing release directory: {destination}")
        os.replace(staging, destination)
        return [destination / path.name for path in shard_paths]
    except Exception:
        for path in staging.glob("*") if staging.exists() else ():
            path.unlink(missing_ok=True)
        staging.rmdir() if staging.exists() else None
        raise


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
