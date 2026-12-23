# CARMA — open-source code for the three-dataset experiments

This repository contains the research code for the paper
**CARMA: Resource-Efficient Channel-Adaptive Routing with Montage Asymmetry**
(teacher–student routing with a disagreement-gated arbitrator and a reused
arbitration score for conformal abstention).

The code covers the three datasets used in the paper:

- **OpenBMI** (54 subjects, 62-channel teacher → 2-channel student)
- **WBCIC-SHU** (51 subjects, 58-channel teacher → 2-channel student)
- **HB-EEG** (17 subjects, 63-channel teacher → 2-channel student)

The files are copies of the authors' working code, grouped for release. No
data, checkpoints, caches, or result files are included. **Figure-generation
and paper-table-generation scripts (matplotlib figures, LaTeX/CSV table
builders, plotting utilities) are intentionally not included.** Some
analysis/experiment scripts are included because they compute the numbers
reported in the paper; they may write intermediate CSV metric files.

> ⚠️ The scripts still contain the authors' original Windows absolute paths
> (`DATA_ROOT`, checkpoint/output directories, `sys.path` entries such as
> `D:\Coding\pythonCode\FLiDA_Net\...`). Change these to your local paths
> before running. No code logic was changed during the copy.

## Directory layout

```
git/
├── README.md
├── requirements.txt
├── data_preprocessing/
│   ├── README.md
│   └── openbmi_preprocess.py          # OpenBMI raw .mat -> processed .npy
├── src/
│   ├── trainers/
│   │   ├── OpenBMI_2ch/               # OpenBMI main 2ch pipeline + shared fusion/eval
│   │   ├── OpenBMI/                   # earlier OpenBMI version (utilities/models)
│   │   ├── OpenBMI_8ch/               # earlier 8-channel OpenBMI variant
│   │   ├── WBCIC/                     # WBCIC-SHU loader + teacher (used by cache)
│   │   ├── WBCIC1/                    # WBCIC-SHU rev2 teacher/student scripts
│   │   ├── WBCIC_rev2/                # WBCIC-SHU per-trial cache builder
│   │   ├── EEG-fMRI/                  # HB-EEG loader + teacher class
│   │   ├── EEGfMRI_rev2/              # HB-EEG adapter / cache / teacher retrain
│   │   ├── EEGfMRI/                   # identical copy of EEG-fMRI (import compatibility)
│   │   └── ablation_common.py         # shared ablation driver
│   ├── ablation_study/                # student-level ablation drivers (older + new_final)
│   └── contrast_study/                # external-baseline training scripts
└── experiments/
    ├── README.md
    ├── baselines/                     # current baseline-comparison training drivers
    └── analysis/                      # metric/permutation/abstention/diagnostic drivers
```

### Where the main pipeline lives

**Shared (all datasets)**

- `src/trainers/OpenBMI_2ch/fusion_dgaf.py` — disagreement-gated arbitrator:
  six descriptors, pooled leave-one-subject-out logistic gate, threshold
  selection on calibCP, ablation flags, and per-subject evaluation. It is used
  for all three datasets via `--tag` (`cache2ch_fix`, `wbcic2ch`,
  `eegfmri2ch`) and `NCH_TEACHER`.
- `src/trainers/OpenBMI_2ch/gate_controls.py` — random / student-confidence /
  oracle controls at the same channel budget.
- `src/trainers/OpenBMI_2ch/compare_all.py`, `analyze_54.py`, `dgaf_eval.py` —
  evaluation and summary utilities.
- `src/trainers/ablation_common.py` — shared ablation runner (new_final
  wrappers in `OpenBMI_2ch/ablation_openbmi.py` and
  `WBCIC1/ablation_WBCIC.py` import it from the parent `trainers` directory).

**OpenBMI**

- `src/trainers/OpenBMI_2ch/teacher_single_binary_openbmi_mix_session_new_backbone.py`
  — full-montage teacher (Inception + Conformer + tangent-space branch).
- `src/trainers/OpenBMI_2ch/student_single_binary_openbmi_mix_session_new_backbone.py`
  — dual-channel FBCSPLiteNet student; also contains geometry/distillation
  variants and the conformal rejection utilities used in the project.
- `src/trainers/OpenBMI_2ch/cache_predictions_fix.py` — trains the 2-channel
  student (plain CE, band-passed input) against the frozen teacher and writes
  per-trial `z_te`, `z_st`, `y_te`, `z_te_cp`, `z_st_cp`, `y_cp` caches used by
  the arbitrator and rejection experiments.
- `src/trainers/OpenBMI_2ch/bmi_utils_mix_session.py` — data loading, block
  splits, Riemannian utilities, conformal rejectors, metrics, diagnostics.

**WBCIC-SHU**

- `src/trainers/WBCIC/wbcic_utils_new_backbone.py` — data loading (58 channels,
  three sessions) and the dataset utilities.
- `src/trainers/WBCIC/teacher_single_binary_new_backbone.py`,
  `src/trainers/WBCIC/student_single_binary_new_backbone_wo_EA.py` — teacher
  and student scripts used with the original teacher directory.
- `src/trainers/WBCIC1/` — rev2 teacher/student scripts, utilities, ablation
  and KD-diagnostic scripts.
- `src/trainers/WBCIC_rev2/wbcic_dgaf.py` — builds the per-trial WBCIC cache
  (uses the 2-channel student class from `OpenBMI_2ch`).

**HB-EEG**

- `src/trainers/EEG-fMRI/eegfmri_utils_new_backbone.py` — BrainVision loader
  (7–30 Hz filter, 0–3 s epochs, 63 channels) and related utilities.
- `src/trainers/EEG-fMRI/teacher_eeg_fmri_new_backbone.py` — teacher model
  used by the cache/retraining scripts.
- `src/trainers/EEGfMRI_rev2/eegfmri_teacher_retrain.py` — teacher retraining.
- `src/trainers/EEGfMRI_rev2/eegfmri_cache.py` — per-trial cache builder.
- `src/trainers/EEGfMRI_rev2/eegfmri_adapter.py` — rev2 student-training
  adapter; reuses the OpenBMI student implementation with the HB-EEG loader.

**Baselines and analysis**

- `experiments/baselines/` — current baseline trainers used for the external
  comparison rows (CSP/FBCSP/EEGNet/ShallowConvNet/ATCNet/TSM/channel cascade).
- `experiments/analysis/` — metric computation (`exp_metrics.py`), feature /
  label permutation tests (`redo_featperm.py`, `redo_permutation.py`),
  abstention analysis (`extract_c1.py`), and diagnostic table computation
  (`redo_diag_lambda.py`).
- `src/contrast_study/` and `src/ablation_study/` additionally keep the
  project's earlier baseline and ablation drivers (only non-plot scripts were
  copied).

**Preprocessing**

- `data_preprocessing/openbmi_preprocess.py` is the OpenBMI preprocessing
  script (4–40 Hz, 250 Hz resampling, 0–4 s epochs, artifact rejection, saved
  as per-subject `X_all.npy` / `y_all.npy` / `run_id_all.npy`).
- WBCIC-SHU and HB-EEG are distributed as preprocessed recordings; their
  loading/filtering/epoching is implemented in their `*_utils_new_backbone.py`
  files (copied under `src/trainers/`). See `data_preprocessing/README.md` for
  the expected data layouts.

### Notes

- Original directory names are preserved (`OpenBMI_2ch`, `WBCIC_rev2`,
  `EEGfMRI_rev2`, etc.) because many scripts import modules by those names.
- Old/alternative variants (`OpenBMI/`, `OpenBMI_8ch/`, `WBCIC1/`,
  `EEGfMRI/`, old `ablation_study/` and `contrast_study/` files) are kept for
  completeness; the files under `OpenBMI_2ch/`, `WBCIC/`, `WBCIC_rev2/`,
  `EEGfMRI_rev2/`, and `experiments/` are the primary runnable paths for the
  reported pipeline.
- The duplicated `EEGfMRI/` directory is identical to `EEG-fMRI/`; it is kept
  because older ablation scripts import `src.trainers.EEGfMRI.*`.
- Please add a license of your choice before publishing the repository.
