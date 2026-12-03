"""ICD title normalization, approved-organ mapping, and secondary/scenario detection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True, slots=True)
class DiagnosisLabel:
    code: str
    version: str
    title: str
    organ: str
    secondary_categories: tuple[str, ...]
    scenarios: tuple[str, ...]


ORGAN_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pancreatic", (r"pancrea", r"pancreatitis", r"islet cell")),
    ("cardiovascular", (r"myocard", r"coronary", r"angina", r"cardiac", r"heart", r"aortic", r"vascular")),
    ("neurologic", (r"stroke", r"cerebr", r"intracran", r"brain", r"seizure", r"neurolog")),
    ("respiratory", (r"pneum", r"pulmon", r"respirat", r"bronch", r"pleura", r"lung")),
    ("urinary", (r"bladder", r"ureter", r"urethra", r"urinary tract", r"cystitis")),
    ("renal", (r"renal", r"kidney", r"neph", r"glomerul")),
    ("hepatobiliary", (r"liver", r"hepatic", r"cirrhos", r"biliar", r"gallbladder", r"cholang")),
    ("gastrointestinal", (r"gastric", r"stomach", r"intestin", r"colon", r"rect", r"gastro", r"esophag")),
    ("hematologic", (r"anemia", r"leuk", r"lymph", r"coag", r"thrombocyt", r"hematolog")),
    ("endocrine_metabolic", (r"diabet", r"thyroid", r"adrenal", r"pituitar", r"endocr", r"metabolic")),
    ("immune_rheumatologic", (r"autoimmune", r"rheumat", r"lupus", r"vasculitis", r"immun")),
    ("musculoskeletal", (r"fracture", r"bone", r"joint", r"arthr", r"muscle", r"orthopedic")),
    ("dermatologic", (r"skin", r"dermat", r"cutaneous", r"rash", r"cellulitis")),
    ("reproductive_obstetric", (r"uter", r"ovary", r"prostate", r"testic", r"pregnan", r"obstetric", r"cervix", r"breast")),
    ("ophthalmic", (r"eye", r"retina", r"ocular", r"ophthalm")),
    ("otolaryngologic_oral", (r"ear", r"nasal", r"sinus", r"laryn", r"pharyn", r"oral", r"dental", r"tongue", r"tonsil")),
)

# Secondary labels are deliberately conservative. Patterns must identify a clinical
# category, not merely share a common stem (for example, "depression of skull" is
# not psychiatric and "malignant hypertension" is not oncology).
SECONDARY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "infection",
        (
            r"\bsepsis\b",
            r"\bseptic (?:shock|emia|arthritis|embol(?:us|ism)|endocarditis)\b",
            r"\bbacter(?:emia|aemia)\b",
            r"\binfect(?:ion|ious)\b",
            r"\b(?:viral|fungal|bacterial) (?:infection|disease|pneumonia|meningitis|encephalitis)\b",
        ),
    ),
    (
        "oncology",
        (
            r"\bcancer\b",
            r"\bcarcinoma\b",
            r"\bmalignant (?:neoplasm|tumou?r)\b",
            r"\bneoplasm\b",
            r"\btumou?r\b",
            r"\bleukemia\b",
            r"\blymphoma\b",
            r"\bmetastatic\b",
        ),
    ),
    (
        "psychiatric",
        (
            r"\bpsychiatric\b",
            r"\bmajor depressive disorder\b",
            r"\bdepressive (?:disorder|episode)\b",
            r"\bpsychosis\b",
            r"\bpsychotic disorder\b",
            r"\bbipolar (?:disorder|affective disorder)\b",
            r"\banxiety disorder\b",
            r"\bsuicid(?:al ideation|e attempt|ality)\b",
            r"\bschizophren(?:ia|ic)\b",
        ),
    ),
    (
        "icu",
        (
            r"\bcritical care\b",
            r"\bintensive care\b",
            r"\bmechanical(?:ly)? ventilat(?:ed|ion)\b",
            r"\bvasopressor (?:support|dependence|requirement)\b",
            r"\bmultiple organ (?:dysfunction|failure)\b",
        ),
    ),
)

SCENARIO_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("acs", (r"acute myocardial infarction", r"myocardial infarction", r"acute coronary", r"unstable angina", r"stemi", r"nstemi")),
    ("stroke", (r"cerebral infarction", r"ischemic stroke", r"intracerebral hemorrhage", r"subarachnoid hemorrhage", r"stroke")),
    ("sepsis", (r"sepsis", r"septic shock", r"severe sepsis")),
    ("adverse_drug_event", (r"adverse effect", r"poisoning by", r"underdosing", r"drug-induced")),
)


def normalize_icd_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", code.upper())


def infer_organ(title: str, code: str = "", version: str = "") -> str:
    text = f"{title} {normalize_icd_code(code)}".casefold()
    for organ, patterns in ORGAN_PATTERNS:
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
            return organ
    normalized = normalize_icd_code(code)
    if str(version) == "10" and normalized:
        chapter = normalized[0]
        return {
            "I": "cardiovascular",
            "G": "neurologic",
            "J": "respiratory",
            "K": "gastrointestinal",
            "N": "renal",
            "E": "endocrine_metabolic",
            "D": "hematologic",
            "L": "dermatologic",
            "M": "musculoskeletal",
            "H": "ophthalmic",
        }.get(chapter, "")
    return ""


def infer_secondary_categories(title: str, code: str = "") -> tuple[str, ...]:
    text = f"{title} {normalize_icd_code(code)}"
    return tuple(name for name, patterns in SECONDARY_PATTERNS if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns))


def infer_scenarios(title: str, code: str = "") -> tuple[str, ...]:
    text = f"{title} {normalize_icd_code(code)}"
    return tuple(name for name, patterns in SCENARIO_PATTERNS if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns))


def build_title_index(rows: Iterable[Mapping[str, str]]) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    for row in rows:
        code = normalize_icd_code(row.get("icd_code", ""))
        version = str(row.get("icd_version", ""))
        title = str(row.get("long_title", "")).strip()
        if code and title:
            index[(code, version)] = title
    return index


def label_diagnoses(rows: Iterable[Mapping[str, str]], title_index: Mapping[tuple[str, str], str]) -> list[DiagnosisLabel]:
    labels: list[DiagnosisLabel] = []
    for row in rows:
        code = normalize_icd_code(row.get("icd_code", ""))
        version = str(row.get("icd_version", ""))
        title = title_index.get((code, version), "Unspecified diagnosis")
        labels.append(
            DiagnosisLabel(
                code,
                version,
                title,
                infer_organ(title, code, version),
                infer_secondary_categories(title, code),
                infer_scenarios(title, code),
            )
        )
    return labels
