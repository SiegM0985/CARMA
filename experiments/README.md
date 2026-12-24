# Experiment drivers (non-plotting)

These scripts are the authors' experiment drivers used to produce the numbers
behind the paper's main tables (baseline comparisons, metrics, feature/label
permutation tests, abstention analysis and diagnostic measurements). They are
**not** figure-rendering or LaTeX-table-generation scripts; some of them write
intermediate CSV metric files.

The scripts were copied from the authors' working directory, where they relied
on the cache files produced by the pipeline in `src/trainers/`. Absolute paths
(`D:\Coding\pythonCode\FLiDA_Net\...`, `D:\deepseekdsh\...`) must be updated
before running.

## `baselines/`

- `run_comparison_new.py` — runs CSP+SVM, FBCSP+LDA, EEGNet and ShallowConvNet
  baselines on the three datasets and writes per-subject metric CSV files.
- `run_two_full.py` — ATCNet and FBCSP + Riemannian TSM baseline for all three
  datasets.
- `run_two_new_2ds.py` — ATCNet/TSM baseline runners for WBCIC-SHU and HB-EEG.
- `rerun_classic_baselines.py` — re-run of the classic baselines.
- `run_cascade_baseline.py`, `run_cascade_3ds.py` — channel-cascade baseline.
- `ext_metrics.py`, `cascade_metrics.py` — additional metrics (AUC / F1 /
  recall / kappa) for the baseline rows.

## `analysis/`

- `exp_metrics.py` — per-subject metrics and summary statistics for the
  teacher/student/arbitrator operating points.
- `redo_featperm.py` — feature-permutation null test of the six arbitrator
  descriptors.
- `redo_permutation.py` — label-permutation null test (fixed-ask-rate).
- `extract_c1.py` — abstention-signal analysis (student confidence vs.
  arbitration score; AUC and selective accuracy).
- `redo_diag_lambda.py` — diagnostic measurements (error correlation,
  confidence AUCs, teacher-to-student prediction) and the λ rescan.

Run scripts from a directory where `src/trainers/...` is reachable and after
producing the required caches (`cache_predictions_fix.py`, `wbcic_dgaf.py`,
`eegfmri_cache.py`). Edit the default paths in each file first.
