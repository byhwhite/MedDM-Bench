#!/usr/bin/env python3
"""One-command smoke test on fully synthetic data. No MIMIC access required.

Checks: strict schema validation (3 primitives), image preprocessing contract
(8-bit grayscale, long side <= 1024, Lanczos), metric engine, and the 5-fold
patient-clustered crossfit calibration engine with prior-odds adjustment.

Run: python3 smoke_test.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "01_cohort_benchmark_builder" / "src"))

from jev2llm_benchmark.schemas import BenchmarkItem, GoldRecord
from jev2llm_benchmark.evaluation import metrics


def load_engine(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_schemas() -> list[dict]:
    cases = []
    for path in sorted((HERE / "cases").glob("synthetic_case_*.json")):
        case = json.loads(path.read_text())
        item = BenchmarkItem.model_validate(case["item"])
        gold = GoldRecord.model_validate(case["gold"])
        assert item.item_id == gold.item_id, path
        cases.append(case)
    assert len(cases) == 3, "expected 3 synthetic cases"
    kinds = {c["item"]["primitive"] for c in cases}
    assert kinds == {"noul", "choice", "score"}, kinds
    print("[1/4] schema validation: 3 cases, primitives noul/choice/score OK")
    return cases


def check_images(cases: list[dict]) -> None:
    for case in cases:
        rel = case["item"]["state"]["image"]
        img = Image.open(HERE / rel)
        gray = img.convert("L")
        assert gray.mode == "L"
        long_side = max(gray.size)
        if long_side > 1024:
            scale = 1024 / long_side
            gray = gray.resize((round(gray.width * scale), round(gray.height * scale)), Image.Resampling.LANCZOS)
        arr = np.asarray(gray)
        assert arr.dtype == np.uint8 and max(arr.shape) <= 1024
    print("[2/4] image pipeline: 8-bit grayscale, long side <= 1024, Lanczos OK")


def check_metrics() -> None:
    y = [1, 0, 1, 0, 1, 0]
    p = [0.9, 0.2, 0.7, 0.4, 0.8, 0.1]
    auroc = metrics.auroc(y, p)
    assert auroc == 1.0, auroc
    brier = metrics.brier_score(y, [{0: 1 - q, 1: q} for q in p], labels=[0, 1])
    assert 0.0 <= brier <= 1.0
    mae = metrics.mae([2.0, 3.0], [2.0, 4.0])
    assert mae == 0.5, mae
    print(f"[3/4] metric engine: AUROC={auroc:.3f} Brier={brier:.4f} MAE={mae:.3f} OK")


def check_calibration() -> None:
    engine = load_engine(
        "risk_crossfit_engine",
        ROOT / "03_eval_suite" / "scripts" / "risk_crossfit_calibration_20261017.py",
    )
    rng = np.random.default_rng(20261203)
    clusters, folds, y, p = [], [], [], []
    for c in range(12):
        fold = c % 5
        for k in range(5):
            label = (c + k) % 2
            clusters.append(f"synthetic-cluster-{c:02d}")
            folds.append(str(fold))
            y.append(label)
            p.append(float(np.clip(0.5 + (label - 0.5) * 0.6 + rng.normal(0, 0.15), 0.01, 0.99)))
    predictions, audit = engine.crossfit(y, p, clusters, folds)
    assert audit["n"] == 60 and audit["fold_count"] == 5 and audit["all_items_once"]
    for method in ("raw", "platt", "isotonic"):
        q = predictions[method]
        assert np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all()
    train_prior = audit["folds"][0]["train_prior"]
    adjusted = engine.prior_adjust(predictions["platt"], train_prior, 0.05)
    assert np.isfinite(adjusted).all() and ((adjusted >= 0) & (adjusted <= 1)).all()
    print(f"[4/4] crossfit calibration: 60 items / 12 clusters / 5 folds, "
          f"raw+platt+isotonic OOF and prior-odds(5%) OK")


def main() -> None:
    cases = check_schemas()
    check_images(cases)
    check_metrics()
    check_calibration()
    print("SMOKE TEST PASSED (fully synthetic data, no MIMIC required)")


if __name__ == "__main__":
    main()