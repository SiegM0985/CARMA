# Data and preprocessing

No raw or processed EEG data are included in this repository. Please obtain the
three public datasets from their original sources and follow their licenses:

- **OpenBMI** (Lee et al., 2019): 54 subjects, 62 EEG channels, left/right
  motor imagery. Raw files used by the preprocessing script are
  `sess01_subj01_EEG_MI.mat`, `sess01_subj02_EEG_MI.mat`, ... (2 sessions per
  subject, 54 subjects).
- **WBCIC-SHU** (Yang et al., 2025): 51 subjects, 58 channels, three sessions.
- **HB-EEG** (Bondi et al., 2025): 17 subjects, 63 channels, simultaneous
  EEG–fMRI; motor-imagery trials (left/right) in the same subject-specific
  scheme.

## OpenBMI (script included)

`openbmi_preprocess.py` is the preprocessing script used for OpenBMI:

- band-pass 4–40 Hz, resample to 250 Hz, epochs 0–4 s (1000 samples),
- rejection of bad trials (amplitude/variance thresholds),
- outputs, per subject `S001`, `S002`, ..., under the output root:
  - `X_all.npy` shape `(trials, 62, 1000)` float32
  - `y_all.npy` binary labels
  - `run_id_all.npy` run identifiers (session × train/test)
- edit `DATA_ROOT` and `OUTPUT_ROOT` at the top of the script;
- the current OpenBMI trainer scripts expect the processed root
  `...\FLiDA_Net\data\processed\OpenBMI` (set `DATA_ROOT` accordingly).

## WBCIC-SHU (preprocessing inside the loader)

There is no separate preprocessing script in this repository. The public
dataset is distributed as preprocessed `.mat` files; the loader in
`src/trainers/WBCIC/wbcic_utils_new_backbone.py` (and its rev2 counterpart in
`src/trainers/WBCIC1/`) expects the layout

```
<DATA_ROOT>/sub-XXX/ses-0Y/eeg/sub-<judge>_ses-0Y_task-motorimagery_eeg.mat
```

with three sessions (`ses-01..03`) and 2-channel/58-channel recordings. Note
the dataset's own naming rule in the loader: for subject numbers >= 11, the
file's subject number (`judge`) is `subject + 1`. The expected constants are
`N_SESSIONS = 3`, `N_BLOCKS_PER_SESSION = 5`, `TRIALS_PER_BLOCK_2C = 40`,
and `WBCIC_CHANNEL_NAMES_58` in the utility file.

## HB-EEG (preprocessing inside the loader)

The HB-EEG data used here are preprocessed BrainVision recordings:

```
<DATA_ROOT>/SubjectXX_taskY_preproc.vhdr   (+ .eeg and .vmrk)
```

for subjects 01–17 and tasks `task1`, `task2`, `task3`. The loaders
`src/trainers/EEG-fMRI/eegfmri_utils_new_backbone.py` and
`src/trainers/EEGfMRI_rev2/eegfmri_adapter.py` read the BrainVision files,
drop the ECG channel, apply the band-pass (7–30 Hz in the utils loader) and
cut 0–3 s epochs (250 Hz, 63 EEG channels). See the loader code for the exact
class labels and filtering settings.

## Notes

- All paths in the copied scripts are the original authors' Windows paths; they
  must be changed to your local data/checkpoint locations.
- No selection of bad subjects/trials was applied in this copy step; the
  code's own guards (per-class minimum trial counts, teacher self-check on the
  training split, etc.) remain in place.
