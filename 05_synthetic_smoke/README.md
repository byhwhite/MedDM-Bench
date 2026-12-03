# Synthetic smoke test

Fully synthetic example cases and test images. **Nothing here is derived from any
real patient or any MIMIC record.** You can run the full check immediately after
cloning, without PhysioNet credentials or API budget.

```bash
python3 make_synthetic.py   # deterministic regeneration (fixed seeds)
python3 smoke_test.py       # 4 checks, prints SMOKE TEST PASSED
```

Contents:
- `cases/synthetic_case_00{1,2,3}.json` — one case per task primitive:
  binary probability (noul), 4-way ED disposition (choice), 5-level ESI (score).
  Each file pairs a public `item` with its `gold` record and a fixed synthetic
  model prediction, matching the strict schemas in
  `../01_cohort_benchmark_builder/src/jev2llm_benchmark/schemas.py`.
- `images/synthetic_cxr_00{1,2,3}.png` — programmatically drawn chest-X-ray-like
  grayscale phantoms (case 001 contains a synthetic opacity patch), watermarked
  "SYNTHETIC - NOT A REAL PATIENT".
- `smoke_test.py` — validates schemas, the image preprocessing contract
  (8-bit grayscale, long side <= 1024, Lanczos), the metric engine
  (AUROC / Brier / MAE), and the 5-fold patient-clustered crossfit calibration
  engine with prior-odds adjustment on 60 synthetic records / 12 clusters.
- `builder_smoke/test_mimic_smoke.py` — the builder's synthetic-fixture
  end-to-end test (tiny fake MIMIC tables written to a temp dir; run with pytest
  and `PYTHONPATH=../01_cohort_benchmark_builder/src`).

Requirements: `numpy`, `Pillow`, `pydantic>=2`, `scikit-learn`.