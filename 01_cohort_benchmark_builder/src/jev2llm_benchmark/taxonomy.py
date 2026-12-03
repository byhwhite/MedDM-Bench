"""Taxonomy loading and 16 by 9 coverage checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

from .schemas import OrganSystem, TaskType


@dataclass(frozen=True, slots=True)
class TaxonomyAxis:
    id: str
    label: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TaxonomyCell:
    organ: TaxonomyAxis
    task_type: TaxonomyAxis

    @property
    def key(self) -> tuple[str, str]:
        return self.organ.id, self.task_type.id


@dataclass(frozen=True, slots=True)
class Taxonomy:
    version: str
    organs: tuple[TaxonomyAxis, ...]
    task_types: tuple[TaxonomyAxis, ...]

    def __post_init__(self) -> None:
        if len(self.organs) != 16:
            raise ValueError(f"taxonomy must define exactly 16 organs, got {len(self.organs)}")
        if len(self.task_types) != 9:
            raise ValueError(f"taxonomy must define exactly 9 task types, got {len(self.task_types)}")
        for name, axes in (("organ", self.organs), ("task type", self.task_types)):
            ids = [axis.id for axis in axes]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {name} ids")
        expected_organs = {value.value for value in OrganSystem}
        expected_tasks = {value.value for value in TaskType}
        actual_organs = {axis.id for axis in self.organs}
        actual_tasks = {axis.id for axis in self.task_types}
        if actual_organs != expected_organs:
            raise ValueError(f"taxonomy organs must exactly match approved set; missing={sorted(expected_organs - actual_organs)}, extra={sorted(actual_organs - expected_organs)}")
        if actual_tasks != expected_tasks:
            raise ValueError(f"taxonomy task types must exactly match approved set; missing={sorted(expected_tasks - actual_tasks)}, extra={sorted(actual_tasks - expected_tasks)}")

    def cells(self) -> Iterator[TaxonomyCell]:
        for organ in self.organs:
            for task_type in self.task_types:
                yield TaxonomyCell(organ=organ, task_type=task_type)

    def validate_cell(self, organ: str, task_type: str) -> None:
        if organ not in {axis.id for axis in self.organs}:
            raise ValueError(f"unknown organ: {organ}")
        if task_type not in {axis.id for axis in self.task_types}:
            raise ValueError(f"unknown task type: {task_type}")


def _parse_axes(raw: Any, name: str) -> tuple[TaxonomyAxis, ...]:
    if not isinstance(raw, list):
        raise ValueError(f"{name} must be a list")
    axes: list[TaxonomyAxis] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError(f"each {name} entry must be a mapping")
        axis_id = entry.get("id")
        label = entry.get("label")
        aliases = entry.get("aliases", [])
        if not isinstance(axis_id, str) or not isinstance(label, str):
            raise ValueError(f"{name} id and label must be strings")
        if not isinstance(aliases, list) or not all(isinstance(value, str) for value in aliases):
            raise ValueError(f"{name} aliases must be strings")
        axes.append(TaxonomyAxis(axis_id, label, tuple(aliases)))
    return tuple(axes)


def load_taxonomy(path: str | Path) -> Taxonomy:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("taxonomy root must be a mapping")
    return Taxonomy(
        version=str(raw.get("version", "1")),
        organs=_parse_axes(raw.get("organs"), "organs"),
        task_types=_parse_axes(raw.get("task_types"), "task_types"),
    )
