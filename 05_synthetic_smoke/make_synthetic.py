#!/usr/bin/env python3
"""Deterministically generate fully synthetic smoke cases and chest-X-ray-like images.

No real patient data is used or referenced. Run: python3 make_synthetic.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases"
IMAGES = HERE / "images"


def synthetic_cxr(path: Path, opacity: bool, seed: int) -> None:
    rng = np.random.default_rng(seed)
    size = 512
    yy, xx = np.mgrid[0:size, 0:size]
    body = ((xx - 256) / 210.0) ** 2 + ((yy - 270) / 240.0) ** 2 < 1.0
    left_lung = ((xx - 165) / 78.0) ** 2 + ((yy - 250) / 130.0) ** 2 < 1.0
    right_lung = ((xx - 347) / 78.0) ** 2 + ((yy - 250) / 130.0) ** 2 < 1.0
    base = np.full((size, size), 10.0)
    base[body] = 70.0
    base[left_lung | right_lung] = 35.0
    heart = ((xx - 280) / 70.0) ** 2 + ((yy - 330) / 85.0) ** 2 < 1.0
    base[heart] = 110.0
    spine = (np.abs(xx - 256) < 22) & (yy > 90) & (yy < 470)
    base[spine] = 120.0
    for k in range(7):
        cy = 150 + k * 42
        rib = (np.abs(np.sqrt(((xx - 256) / 190.0) ** 2 + ((yy - cy) / 60.0) ** 2) - 1.0) < 0.035)
        base[rib & body & ~spine] = 100.0
    if opacity:
        patch = ((xx - 340) / 45.0) ** 2 + ((yy - 300) / 55.0) ** 2 < 1.0
        base[patch & right_lung] = 150.0
    base += rng.normal(0, 3.0, base.shape)
    arr = np.clip(base, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(img)
    draw.text((8, 8), "SYNTHETIC - NOT A REAL PATIENT", fill=255)
    img.save(path)


def metadata(idx: int) -> dict:
    return {
        "source_family": "other",
        "difficulty": "easy",
        "gold_grade": "G2",
        "provenance_ref": f"synthetic-smoke-provenance-{idx:04d}",
        "cluster_id": f"synthetic-smoke-cluster-{idx:04d}",
        "tags": ["synthetic", "smoke"],
        "generation_method": "synthetic-smoke",
        "reviewed": False,
        "quality_score": 1.0,
    }


def case_001() -> dict:
    return {
        "item": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0001",
            "primitive": "noul",
            "organ": "respiratory",
            "task_type": "prognosis_outcome",
            "question": "Will this synthetic patient die during the hospital admission?",
            "state": {
                "note": "Fully synthetic example, not derived from any real record.",
                "age_band": "60-69",
                "vitals": {"heart_rate": 112, "systolic_bp": 88, "spo2": 89, "temperature_c": 38.4},
                "labs": {"lactate_mmol_l": 4.8, "creatinine_mg_dl": 2.1, "wbc_k_ul": 19.5},
                "image": "images/synthetic_cxr_001.png",
            },
            "criteria": {
                "kind": "noul",
                "instructions": "Answer Yes or No using only the supplied early evidence.",
                "condition": "In-hospital death before discharge.",
                "yes_means": "The patient dies during this admission.",
                "no_means": "The patient survives to discharge.",
            },
            "metadata": metadata(1),
        },
        "gold": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0001",
            "answer": {"kind": "noul", "probability": 1.0, "label": True},
            "grade": "G2",
            "rule_id": "synthetic-smoke-rule",
        },
        "synthetic_prediction": {"probability": 0.82},
    }


def case_002() -> dict:
    return {
        "item": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0002",
            "primitive": "choice",
            "organ": "cardiovascular",
            "task_type": "treatment_procedure",
            "question": "What is the most likely ED disposition for this synthetic patient?",
            "state": {
                "note": "Fully synthetic example, not derived from any real record.",
                "age_band": "70-79",
                "chief_complaint": "Synthetic chest discomfort",
                "vitals": {"heart_rate": 98, "systolic_bp": 150, "spo2": 97},
                "image": "images/synthetic_cxr_002.png",
            },
            "criteria": {
                "kind": "choice",
                "instructions": "Select the single best answer.",
                "options": [
                    {"id": "home", "label": "Discharged home"},
                    {"id": "admitted", "label": "Admitted to hospital"},
                    {"id": "transferred", "label": "Transferred to another facility"},
                    {"id": "left", "label": "Left without being seen"},
                ],
            },
            "metadata": metadata(2),
        },
        "gold": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0002",
            "answer": {"kind": "choice", "option_id": "admitted"},
            "grade": "G2",
            "rule_id": "synthetic-smoke-rule",
        },
        "synthetic_prediction": {"probabilities": {"home": 0.15, "admitted": 0.65, "transferred": 0.15, "left": 0.05}},
    }


def case_003() -> dict:
    levels = [
        {"value": 1, "label": "ESI 1", "description": "Immediate life-saving intervention"},
        {"value": 2, "label": "ESI 2", "description": "High risk / emergent"},
        {"value": 3, "label": "ESI 3", "description": "Urgent, multiple resources"},
        {"value": 4, "label": "ESI 4", "description": "Less urgent, one resource"},
        {"value": 5, "label": "ESI 5", "description": "Non-urgent, no resources"},
    ]
    return {
        "item": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0003",
            "primitive": "score",
            "organ": "respiratory",
            "task_type": "screening_risk",
            "question": "Assign the ED acuity (ESI 1-5) for this synthetic patient.",
            "state": {
                "note": "Fully synthetic example, not derived from any real record.",
                "age_band": "40-49",
                "vitals": {"heart_rate": 105, "systolic_bp": 118, "spo2": 93, "temperature_c": 37.8},
                "image": "images/synthetic_cxr_003.png",
            },
            "criteria": {
                "kind": "score",
                "instructions": "Return exactly one ordinal level.",
                "levels": levels,
            },
            "metadata": metadata(3),
        },
        "gold": {
            "schema_version": "1.0.0",
            "item_id": "synthetic-smoke-item-0003",
            "answer": {"kind": "score", "value": 2.0, "tolerance": 0.0},
            "grade": "G2",
            "rule_id": "synthetic-smoke-rule",
        },
        "synthetic_prediction": {"value": 2.0, "level_probabilities": {"1": 0.1, "2": 0.6, "3": 0.25, "4": 0.04, "5": 0.01}},
    }


def main() -> None:
    CASES.mkdir(exist_ok=True)
    IMAGES.mkdir(exist_ok=True)
    synthetic_cxr(IMAGES / "synthetic_cxr_001.png", opacity=True, seed=101)
    synthetic_cxr(IMAGES / "synthetic_cxr_002.png", opacity=False, seed=202)
    synthetic_cxr(IMAGES / "synthetic_cxr_003.png", opacity=False, seed=303)
    for idx, case in enumerate((case_001(), case_002(), case_003()), start=1):
        path = CASES / f"synthetic_case_{idx:03d}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n")
        print("wrote", path)
    print("wrote 3 synthetic images to", IMAGES)


if __name__ == "__main__":
    main()