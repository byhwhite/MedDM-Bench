"""MIMIC-IV source layout configuration.

Only paths are configured here.  The pipeline opens source files read-only and never
copies or mutates source data.
"""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TABLES: dict[str, tuple[str, ...]] = {
    "patients": ("hosp/patients.csv.gz", "patients.csv.gz"),
    "admissions": ("hosp/admissions.csv.gz", "admissions.csv.gz"),
    "diagnoses_icd": ("hosp/diagnoses_icd.csv.gz", "diagnoses_icd.csv.gz"),
    "d_icd_diagnoses": ("hosp/d_icd_diagnoses.csv.gz", "d_icd_diagnoses.csv.gz"),
    "labevents": ("hosp/labevents.csv.gz", "labevents.csv.gz"),
    "d_labitems": ("hosp/d_labitems.csv.gz", "d_labitems.csv.gz"),
    "prescriptions": ("hosp/prescriptions.csv.gz", "prescriptions.csv.gz"),
    "procedures_icd": ("hosp/procedures_icd.csv.gz", "procedures_icd.csv.gz"),
    "d_icd_procedures": ("hosp/d_icd_procedures.csv.gz", "d_icd_procedures.csv.gz"),
    "transfers": ("hosp/transfers.csv.gz", "transfers.csv.gz"),
    "icustays": ("icu/icustays.csv.gz", "icustays.csv.gz"),
    "chartevents": ("icu/chartevents.csv.gz", "chartevents.csv.gz"),
    "discharge": ("note/discharge.csv.gz", "discharge.csv.gz"),
    "radiology": ("note/radiology.csv.gz", "radiology.csv.gz"),
}


class MimicSourceConfig(BaseModel):
    """Locations and bounded-read settings for a MIMIC-IV installation."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    root: Path
    hosp_subdir: str = "hosp"
    icu_subdir: str = "icu"
    note_subdir: str = "note"
    early_window_hours: int = Field(default=24, ge=1, le=168)
    readmission_days: tuple[int, ...] = (30,)
    max_rows_per_table: int | None = Field(default=None, ge=1)
    provenance_key: str | None = Field(default=None, min_length=16, exclude=True)
    unsafe_provenance_salt: str | None = Field(default=None, min_length=8, exclude=True, validation_alias="provenance_salt")

    def provenance_secret(self) -> str:
        """Return the formal HMAC key, or an explicitly unsafe smoke-only salt."""

        if self.provenance_key:
            return self.provenance_key
        if self.unsafe_provenance_salt:
            return self.unsafe_provenance_salt
        raise ValueError("mimic.provenance_key_required")

    @field_validator("readmission_days", mode="before")
    @classmethod
    def normalize_readmission_days(cls, value: object) -> tuple[int, ...]:
        raw = (value,) if isinstance(value, int) else tuple(value) if isinstance(value, (list, tuple, set)) else ()
        horizons = tuple(sorted({int(days) for days in raw}))
        if not horizons or any(days not in {30, 90, 365} for days in horizons):
            raise ValueError("readmission_days must contain one or more of 30, 90, 365")
        return horizons

    @model_validator(mode="after")
    def normalize_root(self) -> "MimicSourceConfig":
        self.root = self.root.expanduser().resolve()
        return self

    def table_path(self, table: str, *, required: bool = False) -> Path | None:
        """Resolve a known table without walking the whole source tree."""

        candidates = TABLES.get(table)
        if candidates is None:
            raise KeyError(f"unknown MIMIC table: {table}")
        for relative in candidates:
            path = self.root / relative
            if path.is_file():
                return path
        if required:
            expected = ", ".join(str(self.root / value) for value in candidates)
            raise FileNotFoundError(f"missing MIMIC table {table}; tried {expected}")
        return None

    def available_tables(self) -> dict[str, Path]:
        return {name: path for name in TABLES if (path := self.table_path(name)) is not None}
