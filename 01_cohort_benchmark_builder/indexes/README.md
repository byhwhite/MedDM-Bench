# MedDM-Bench Pure MIMIC Primary-Key Indexes

This directory holds **pure MIMIC primary-key index specifications and CSV templates** (no clinical text, no radiology reports, no radiographs, and no per-record ground-truth labels `y`).

Under the PhysioNet Credentialed Health Data License 1.5.0, raw MIMIC clinical records and images cannot be redistributed on public GitHub. Authorized PhysioNet users reconstruct the exact formal MedDM-Bench cohort locally from their own MIMIC-IV v3.1, MIMIC-IV-ED v2.2, MIMIC-IV-Note v2.2, and MIMIC-CXR-JPG v2.0.0 downloads.

## Index Schema

1. `mimic_primary_key_index.csv` (10,021 formal task records across 7,515 encounters / 6,601 patients):
   - `record_id`: Opaque benchmark record identifier
   - `task`: One of the 14 MedDM-Bench task IDs (`cxr_*`, `ed_critical`, `ed_return_72h`, `inp_death`, `inp_icu_after_24h`, `ed_disposition`, `ed_acuity`)
   - `primitive`: `noul`, `choice`, or `score`
   - `subject_id`: MIMIC patient primary key
   - `hadm_id`: MIMIC hospital admission ID (empty for pure ED visits without linked admission)
   - `stay_id`: MIMIC ED stay ID (empty for inpatient-only records)
   - `study_id`: MIMIC-CXR study ID
   - `dicom_id`: MIMIC-CXR frontal radiograph DICOM ID
   - `fold`: Deterministic patient-grouped 5-fold CV index (`0`–`4`)

2. `excluded_pilot_subjects.csv` (212 pilot-development patients excluded globally):
   - `subject_id`: MIMIC patient primary key excluded prior to formal sampling

3. `perturbation_donor_map.csv` (optional cross-modal E2/E3 donor pairing keys):
   - `record_id`, `task`, `donor_e2_dicom_id`, `donor_e3_study_id`

## Generating the CSVs from Private Build Artifacts

Maintainers with access to the private staging artifacts (`private.jsonl.gz`, `cases_private.jsonl.gz`, `selection_registry.json`, `excluded_pilot_clusters.json`) can export these DUA-safe primary-key CSVs in one step using:

```bash
python3 01_cohort_benchmark_builder/scripts/export_public_key_index.py \
  --selection-registry /path/to/selection_registry.json \
  --private-jsonl /path/to/private.jsonl.gz \
  --cases-private-jsonl /path/to/cases_private.jsonl.gz \
  --excluded-pilot /path/to/excluded_pilot_clusters.json \
  --out-dir 01_cohort_benchmark_builder/indexes
```

The script enforces a strict column allowlist and aborts if any clinical text, note, or outcome label field is present.
