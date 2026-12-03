"""Build configuration parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .quota import Cell, QuotaConfig
from .schemas import Difficulty, OrganSystem, Primitive, TaskType


class BuildConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taxonomy_path: str
    default_cell_target: int = Field(default=100, ge=0, le=300)
    max_cell_target: int = Field(default=300, ge=1, le=300)
    max_per_cluster: int = Field(default=3, ge=1)
    records_per_shard: int = Field(default=5000, ge=100)
    gzip_output: bool = True
    seed: int = 1729
    primitive_ratios: dict[Primitive, float]
    difficulty_ratios: dict[Difficulty, float]
    source_mix: dict[str, float] = Field(default_factory=lambda: {"mimic": 0.60, "pmc_patients": 0.40})
    priority_cells: dict[str, int] = Field(default_factory=dict)

    def quota_config(self) -> QuotaConfig:
        cells: dict[Cell, int] = {}
        for key, value in self.priority_cells.items():
            parts = key.split("/", 1)
            if len(parts) != 2:
                raise ValueError(f"invalid priority cell key: {key}; expected organ/task_type")
            try:
                organ = OrganSystem(parts[0]).value
                task_type = TaskType(parts[1]).value
            except ValueError as exc:
                raise ValueError(f"invalid priority cell taxonomy coordinate: {key}") from exc
            cells[(organ, task_type)] = value
        return QuotaConfig(
            default_target=self.default_cell_target,
            max_per_cell=self.max_cell_target,
            priority_cells=cells,
            primitive_ratios=self.primitive_ratios,
            difficulty_ratios=self.difficulty_ratios,
            source_mix=self.source_mix,
            max_per_cluster=self.max_per_cluster,
            seed=self.seed,
        )


def load_build_config(path: str | Path) -> BuildConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)
    config = BuildConfig.model_validate(raw)
    taxonomy = Path(config.taxonomy_path)
    if not taxonomy.is_absolute():
        config.taxonomy_path = str((config_path.parent / taxonomy).resolve())
    return config
