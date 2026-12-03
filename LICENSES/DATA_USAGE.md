# Data Usage & Licensing Policy

## Code License

All source code, prompt templates, JSON schemas, evaluation scripts, synthetic smoke fixtures, and aggregate summary tables in this repository are released under the **Apache License 2.0** (`LICENSE`).

## MIMIC Source Data & PhysioNet Compliance

MedDM-Bench is constructed by linking four credentialed PhysioNet databases:

- **MIMIC-IV** (v3.1)
- **MIMIC-IV-ED** (v2.2)
- **MIMIC-IV-Note** (v2.2)
- **MIMIC-CXR-JPG** (v2.0.0)

In strict compliance with the **PhysioNet Credentialed Health Data License 1.5.0** (`LICENSES/MIMIC_LICENSE.txt`):

1. **No raw MIMIC records, radiology reports, clinical text, chest radiographs, or per-record ground-truth labels (`y`) are redistributed in this repository.**
2. The index files in `01_cohort_benchmark_builder/indexes/` contain **only** MIMIC primary-key identifiers (`subject_id`, `hadm_id`, `stay_id`, `study_id`, `dicom_id`), task/primitive identifiers, and patient-grouped 5-fold assignments (`fold`).
3. To reconstruct the benchmark items and targets locally, users must independently obtain credentialed PhysioNet access, complete CITI training, accept the MIMIC Data Use Agreement, and run the builder scripts against their own local PhysioNet downloads.
4. Any reconstructed clinical items, ground-truth labels, and images produced locally remain governed by the PhysioNet Credentialed Health Data License and must not be publicly redistributed or used for re-identification.
5. Aggregate audit tables and reliability bin statistics in `03_eval_suite/summary_tables/` and `04_baselines/supplement/results/` contain zero patient-level text, images, or re-identifiable record mappings.
