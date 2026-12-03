"""Bounded, streaming readers for plain or gzip-compressed MIMIC CSV tables."""

from __future__ import annotations

import csv
import gzip
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path


def _open_csv(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", newline="", errors="replace") if path.suffix == ".gz" else path.open(
        "r", encoding="utf-8", newline="", errors="replace"
    )


def iter_csv_rows(
    path: str | Path,
    *,
    columns: Collection[str] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, str]]:
    """Yield rows without loading the table; ``limit`` is an explicit smoke guard."""

    source = Path(path)
    if limit is not None and limit < 1:
        return
    wanted = set(columns) if columns is not None else None
    with _open_csv(source) as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if wanted is not None:
            missing = wanted.difference(fieldnames)
            if missing:
                raise ValueError(f"{source} is missing columns: {sorted(missing)}")
        for index, row in enumerate(reader):
            if limit is not None and index >= limit:
                break
            if wanted is None:
                yield {key: value or "" for key, value in row.items() if key is not None}
            else:
                yield {key: row.get(key, "") or "" for key in wanted}


def iter_matching_rows(
    path: str | Path,
    *,
    key: str,
    values: Collection[str],
    columns: Collection[str] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, str]]:
    """Stream a table and retain rows whose key is in a small in-memory cohort."""

    wanted_values = {str(value) for value in values}
    requested = set(columns or ()) | {key}
    for row in iter_csv_rows(path, columns=requested if columns is not None else None, limit=limit):
        if row.get(key, "") in wanted_values:
            yield row


def group_rows(rows: Iterable[Mapping[str, str]], key: str) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        value = str(row.get(key, ""))
        if value:
            grouped.setdefault(value, []).append(dict(row))
    return grouped
