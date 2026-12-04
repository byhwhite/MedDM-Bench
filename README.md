<div align="center">

# MedDM-Bench

### Multimodal Evaluation of Decision Models in Medicine

[![arXiv](https://img.shields.io/badge/arXiv-2612.05872-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2612.05872)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2563EB.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Dataset: PhysioNet MIMIC](https://img.shields.io/badge/Data-PhysioNet_DUA_Compliant-0D9488.svg?style=flat-square)](LICENSES/DATA_USAGE.md)
[![Tasks: 14 Clinical Tasks](https://img.shields.io/badge/Benchmark-14_Tasks_%C2%B7_10%2C021_Records-7C3AED.svg?style=flat-square)](#benchmark-composition)

[Paper](https://arxiv.org/abs/2612.05872) •
[Overview](#overview) •
[Key Findings](#key-findings) •
[Benchmark Composition](#benchmark-composition) •
[Local Reconstruction](#reconstructing-the-full-benchmark) •
[Quick Start](#quick-start) •
[Repository Structure](#repository-structure) •
[Citation](#citation)

<br/>

<img src="assets/overview.png" width="96%" alt="MedDM-Bench Overview"/>

</div>

> [!IMPORTANT]
> **PhysioNet DUA Compliance (Pure MIMIC Primary-Key Index):**  
> This repository redistributes **no raw MIMIC clinical records, radiology notes, chest radiographs, or per-record ground-truth labels (`y`)**. Instead, [`01_cohort_benchmark_builder/indexes/`](01_cohort_benchmark_builder/indexes/README.md) provides the exact **10,021-record Pure MIMIC Primary-Key index** (`subject_id`, `hadm_id`, `stay_id`, `study_id`, `dicom_id`, patient-grouped `fold`) and the **212 excluded pilot `subject_id`s** so authorized PhysioNet users can reconstruct the identical benchmark locally from their official MIMIC downloads. See [`LICENSES/DATA_USAGE.md`](LICENSES/DATA_USAGE.md).

---

## Overview

Single-pass **decision models (DMs)** map clinical inputs and candidate answers directly to calibrated probabilities in a single forward step, offering sub-second responses for time-critical emergency and inpatient workflows. Existing medical benchmarks largely evaluate disconnected tasks on isolated exam text or single-modality radiographs, leaving open how decision models behave across longitudinally linked multimodal encounters.

**MedDM-Bench** links frontal chest radiographs with strictly time-windowed emergency and inpatient EHR records across **7,515 encounters** (**6,601 patients**, **7,379 radiographs**, **10,021 task records**) spanning **14 clinical finding, prognosis risk, and visit-attribute tasks**.

---

## Key Findings

1. **Deployed Latency & Raw Scale vs. Calibrated Discrimination:** Under official APIs, the leading decision model delivers **~10× lower latency** (`0.53s` vs. `5.42s`), highest AUROC point estimates on **6/8** radiographic findings, and lower raw Brier error on all **4/4** balanced risk cohorts—whereas the top generative VLM attains higher risk AUROC and lower Brier error after patient-grouped calibration (holding under `1%–50%` prior-odds shifts).
2. **Modular Reader vs. Downstream Variance Decomposition (`4 × 3` Grid):** Image readers explain `80%–96%` of variance in chest radiograph finding detection (where direct native-image encoding still leads **7/8** tasks), while downstream LLM/DM choice—largely constant logit-scale offsets—drives `54%–94%` of variance in downstream clinical prognosis.
3. **Active Perturbations & Selective Filtering (`E1`–`E3`):** Replacing radiographs with blank gray images (`E1`) triggers opposite certainty shifts (`-0.23` vs. `+0.10`), unmarked conflicting reports (`E3`) invert non-device finding AUROC below `0.50` (`0.02–0.21`), and answer confidence filters review errors far more reliably than stated evidence sufficiency (selective `AURC: 0.40 → 0.21`).

---

## Benchmark Composition

All `10,021` formal records in [`mimic_primary_key_index.csv`](01_cohort_benchmark_builder/indexes/mimic_primary_key_index.csv) strictly enforce **patient-grouped 5-fold cross-validation** (`0` patients cross folds; `212` pilot patients in [`excluded_pilot_subjects.csv`](01_cohort_benchmark_builder/indexes/excluded_pilot_subjects.csv) globally excluded):

| Group | Task ID | Primitive | Clinical Scope | Records (`n`) | Encounter Link |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Radiographic Findings** | `cxr_atelectasis` | `noul` | Chest radiograph finding verification | 272 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_cardiomegaly` | `noul` | Chest radiograph finding verification | 265 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_consolidation` | `noul` | Chest radiograph finding verification | 234 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_edema` | `noul` | Chest radiograph finding verification | 278 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_lung_opacity` | `noul` | Chest radiograph finding verification | 270 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_pleural_effusion` | `noul` | Chest radiograph finding verification | 251 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_pneumothorax` | `noul` | Chest radiograph finding verification | 52 | `hadm_id` / `stay_id` + `study_id` |
| **Radiographic Findings** | `cxr_support_devices` | `noul` | Chest radiograph finding verification | 275 | `hadm_id` / `stay_id` + `study_id` |
| **Clinical Prognosis** | `ed_critical` | `noul` | ICU admission within 12 h or in-hospital mortality | 2,088 | ED (`stay_id`) |
| **Clinical Prognosis** | `ed_return_72h` | `noul` | Unplanned 72-hour ED revisit | 1,053 | ED (`stay_id`) |
| **Clinical Prognosis** | `inp_death` | `noul` | In-hospital mortality from 24 h landmark | 817 | Inpatient (`hadm_id`) |
| **Clinical Prognosis** | `inp_icu_after_24h` | `noul` | Unplanned ICU transfer after 24 h landmark | 808 | Inpatient (`hadm_id`) |
| **Visit Attributes** | `ed_disposition` | `choice` | 4-way ED disposition (`HOME`, `ADMITTED`, `TRANSFER`, `OTHER`) | 1,675 | ED (`stay_id`) |
| **Visit Attributes** | `ed_acuity` | `score` | Emergency Severity Index (`1`–`5`) | 1,683 | ED (`stay_id`) |
| **Total Formal Cohort** | **14 Tasks** | `noul`/`choice`/`score` | **6,601 Patients · 7,515 Encounters · 7,379 CXRs** | **10,021** | **5-Fold Patient-Grouped** |

<details>
<summary><b>Fold & Encounter Breakdown (Verified from <code>mimic_primary_key_index.csv</code>)</b></summary>

- **Patient-Grouped 5-Fold Sizes:** Fold 0 (`2,013`), Fold 1 (`2,126`), Fold 2 (`1,974`), Fold 3 (`1,953`), Fold 4 (`1,955`).
- **Unique Encounters (`7,515`):** `1,580` inpatient admissions (`hadm_id`) and `5,935` ED stays (`stay_id`).
- **Source Cutoff Policy:** ED episodes observe `[intime, outtime]` before disposition/discharge; inpatient episodes observe a strict `[-12h, +24h]` / `[0h, +24h]` window prior to outcome horizons.

</details>

---

## Quick Start

Verify schemas, image preprocessing, metrics, and patient-grouped calibration immediately **without MIMIC downloads or API keys**:

```bash
git clone https://github.com/byhwhite/MedDM-Bench.git
cd MedDM-Bench

# Requires Python >= 3.10
pip install -e .

# Run zero-dependency synthetic smoke test
cd 05_synthetic_smoke
python3 make_synthetic.py
python3 smoke_test.py
```

---

## Reconstructing the Full Benchmark

```mermaid
flowchart LR
    A["Official PhysioNet Downloads<br/>MIMIC-IV v3.1 · ED v2.2 · Note v2.2 · CXR-JPG v2.0.0"] --> C
    B["Public Key Indexes<br/>mimic_primary_key_index.csv (10,021)<br/>excluded_pilot_subjects.csv (212)"] --> C
    C["Local Cohort Builder<br/>jev2llm_benchmark.mimic.v3_mm<br/>(Time Windows & Cutoff Guards)"] --> D["Reconstructed Local Benchmark<br/>6,601 Patients · 7,515 Encounters · 10,021 Tasks"]
```

### 1. Required PhysioNet Databases
Credentialed PhysioNet users ([PhysioNet Credentialed Health Data License 1.5.0](LICENSES/MIMIC_LICENSE.txt)) should download:
- **MIMIC-IV v3.1** (`hosp/`, `icu/`)
- **MIMIC-IV-ED v2.2** (`ed/` or `mimic-iv-ed/`)
- **MIMIC-IV-Note v2.2** (`note/` or `mimic-iv-note/`)
- **MIMIC-CXR-JPG v2.0.0** (`files/`, `mimic-cxr-2.0.0-metadata.csv.gz`, `mimic-cxr-2.0.0-chexpert.csv.gz`, `mimic-cxr-2.0.0-negbio.csv.gz`)

### 2. Local Reconstruction Command

```bash
export MEDDM_MIMIC_ROOT=/path/to/mimic       # containing hosp/, icu/, mimic-iv-ed/, mimic-iv-note/
export MEDDM_CXR_META=/path/to/mimic-cxr-jpg # containing mimic-cxr-2.0.0-metadata.csv.gz & chexpert/negbio CSVs

python3 -m jev2llm_benchmark.mimic.v3_mm \
  --mode full \
  --image-root /path/to/mimic-cxr-jpg/files \
  --index-csv 01_cohort_benchmark_builder/indexes/mimic_primary_key_index.csv \
  --exclude-subjects-csv 01_cohort_benchmark_builder/indexes/excluded_pilot_subjects.csv \
  --out ./work/meddm_reconstructed
```

Optional integrity check for all release files:
```bash
shasum -a 256 -c SHA256SUMS.txt
```

---

## Repository Structure

| Module | Path | Contents |
| :--- | :--- | :--- |
| **Cohort Builder & Indexes** | [`01_cohort_benchmark_builder/`](01_cohort_benchmark_builder/) | Four-DB MIMIC linkage (`mimic/v3.py`, `mimic/v3_mm.py`), temporal leakage guards (`audit_temporal_cutoffs_20261101.py`, `apply_report_charttime_filter_20261102.py`), JSON Schemas, unit tests, and Pure MIMIC Primary-Key CSVs (`indexes/`) |
| **Inference & Single-Pass Scorer** | [`02_inference_framework/`](02_inference_framework/) | Single-pass `Yes`/`No` logits vs. JSON ablation (`b1/`), portable 8-bit grayscale Lanczos `<=1024px` VLM runner (`image_pipeline/`), open-weight medical VLM runners (`local_vlm/`), and 4–5 step structured review workflow (`workflow/`) |
| **Evaluation Suite & Tables** | [`03_eval_suite/`](03_eval_suite/) | 5-fold Platt/isotonic calibration (`eval_calibration_reliability.py`), 4×3 variance decomposition (`eval_variance_decomposition.py`), E1–E3 counterfactual builders (`build_visual_counterfactual_20261017.py`), selective uncertainty (`bootstrap_jev_selective_uncertainty_v1.py`), and all paper CSVs (`summary_tables/`, `calibration_cache/`) |
| **Supervised Baselines** | [`04_baselines/`](04_baselines/) | Patient-grouped 5-fold Logistic Regression, CatBoost, CART triage baselines (`run_traditional_tabular.py`), CheXpert DenseNet121 (`run_traditional_cxr.py`), BiomedCLIP linear probe (`run_biomedclip_linear_probe.py`), and result tables (`supplement/`) |
| **Synthetic Smoke Suite** | [`05_synthetic_smoke/`](05_synthetic_smoke/) | Self-contained 3-case (`noul`, `choice`, `score`) verification pipeline runnable offline |
| **Licenses & Compliance** | [`LICENSES/`](LICENSES/) | [Apache-2.0 License](LICENSE), [DATA_USAGE.md](LICENSES/DATA_USAGE.md), [MIMIC License](LICENSES/MIMIC_LICENSE.txt), and machine-readable `license-manifest.json` |

<details>
<summary><b>Key Scripts & Configuration Reference</b></summary>

- **OpenAI-Compatible Inference:** Configure `OPENAI_BASE_URL` and `OPENAI_API_KEY` (or `--provider openai-compat`) when calling the portable runners in `02_inference_framework/image_pipeline/portable_runner.py` or `jev2llm_benchmark.providers.openai_compat`.
- **Single-Pass Logits Ablation (`02_inference_framework/b1/`):** Run `run.py --model MODEL --checkpoint CHECKPOINT --smoke` followed by `score.py --shards N` (or `run_local_subset.py` for the balanced 12-task patient subset). Summary tables are stored under `03_eval_suite/b1_summary/`.
- **Aggregate Calibration & Mechanism Tables:** Pre-computed paper tables, reliability bins, and Platt fits are directly inspectable under `03_eval_suite/summary_tables/` and `03_eval_suite/calibration_cache/`.

</details>

---

## Licensing

- **Code, Prompts, Schemas & Aggregate Summary Tables:** Released under the [**Apache License 2.0**](LICENSE).
- **Underlying Clinical Data:** Governed strictly by the [**PhysioNet Credentialed Health Data License 1.5.0**](LICENSES/MIMIC_LICENSE.txt). Use of `mimic_primary_key_index.csv` to materialize data requires valid PhysioNet credentialing.

---

## Citation

If you find **MedDM-Bench** useful in your research, please consider citing:

```bibtex
@misc{bai2026meddmbench,
  title         = {MedDM-Bench: Multimodal Evaluation of Decision Models in Medicine},
  author        = {Yunhao Bai and Zhongwei Qiu and Guangyu Guo and Wenqi Zhong and Juntao Jiang and Qinji Yu and Tony C. W. Mok and Ling Zhang and Yan Wang},
  year          = {2026},
  eprint        = {2612.05872},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.05872}
}
```
