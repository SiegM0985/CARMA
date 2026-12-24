#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通道级联基线（三数据集）：C3/C4 先分类，置信度低则扩充电极子集重分类。
按 CARMA 的平均通道预算选择每档的目标升级率：(budget-2)/(k-2)。
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = ((8., 13.), (13., 20.), (20., 26.), (26., 30.))
KS = [8, 16, 22, 32, 60]
BUDGET = {"OpenBMI": 21.8, "WBCIC": 15.8, "HB": 7.7}


def bandpower(X, fs=250.0):
    f, p = welch(X, fs=fs, nperseg=256, axis=-1)
    return np.concatenate(
        [np.log(np.clip(p[:, :, (f >= lo) & (f <= hi)].mean(-1), 1e-12, None))
         for lo, hi in BANDS], 1)


def order_channels(names, montage="standard_1020"):
    import mne
    m = mne.channels.make_standard_montage(montage)
    pos = m.get_positions()["ch_pos"]
    i3, i4 = names.index("C3"), names.index("C4")
    mid = (np.array(pos["C3"][:2]) + np.array(pos["C4"][:2])) / 2
    d = np.array([np.linalg.norm(np.array(pos[c][:2]) - mid) if c in pos else 9.9
                  for c in names])
    return [i3, i4] + [i for i in np.argsort(d) if i not in (i3, i4)]


def fit_predict(Xtr, ytr, Xte):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    if Xtr.ndim != 2 or Xte.ndim != 2:
        raise ValueError(f"bad shape {Xtr.shape} {Xte.shape}")
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)


def pick_threshold(conf, target_frac):
    """选使升级比例最接近目标值的阈值"""
    best_t, best = 0.0, 9e9
    for t in np.linspace(0.30, 0.995, 40):
        frac = float((conf < t).mean())
        if abs(frac - target_frac) < best:
            best, best_t = abs(frac - target_frac), t
    return best_t


def run_openbmi():
    sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
    import student_single_binary_openbmi_mix_session_new_backbone as S
    import bmi_utils_mix_session as U
    names = list(U.OPENBMI_CHANNEL_NAMES_62)
    out = []
    for si in range(1, 55):
        subj = "%03d" % si
        X, y, run = U.load_subject_data(S.DATA_ROOT, subj)
        if X is None:
            continue
        y = U.map_labels_to_binary(y)
        sp = os.path.join(S.TEACHER_CKPT_DIR, f"split_S{subj}.npz")
        if not os.path.exists(sp):
            sp = os.path.join(S.LEGACY_TEACHER_DIR, f"split_S{subj}.npz")
        if not os.path.exists(sp):
            continue
        masks, _, _ = U.load_or_make_split(sp, y, run, verbose=False)
        tr, ca, te = masks["train"], masks.get("calibration", masks.get("val")), masks["test"]
        R = U.compute_reference_covariance([X[tr]])
        bp = bandpower(U.apply_alignment(X.astype(np.float32), R))
        if bp.ndim != 2:
            print(f"  [skip] S{subj} bandpower shape {bp.shape}")
            continue
        out.append((f"S{subj}", y, tr, ca, te, bp, names))
    return out


def run_wbcic():
    sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC")
    from wbcic_utils_new_backbone import (WBCIC_CHANNEL_NAMES_58, apply_alignment,
                                          compute_reference_covariance, load_split_4way_from_teacher,
                                          load_subject_data, map_labels_to_binary)
    names = list(WBCIC_CHANNEL_NAMES_58)
    ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
    out = []
    for f in sorted(os.listdir(r"D:\Coding\WBCIC")):
        if not f.startswith("sub-"):
            continue
        subj = f.split("-")[1]
        X, y, blk = load_subject_data(r"D:\Coding\WBCIC", subj)
        if X is None:
            continue
        y = map_labels_to_binary(y)
        sp = os.path.join(ck, f"split_sub-{subj}.npz")
        if not os.path.exists(sp):
            continue
        btr, bva, bca, bte = load_split_4way_from_teacher(sp)
        blk = np.asarray(blk)
        tr = np.isin(blk, btr)
        te = np.isin(blk, bte)
        ca = np.isin(blk, list(bca) + list(bva))
        if ca.sum() < 10:
            ca = np.isin(blk, bva)
        R = compute_reference_covariance([X[tr]])
        bp = bandpower(apply_alignment(X.astype(np.float32), R))
        out.append((f"sub-{subj}", y, tr, ca, te, bp, names))
    return out


def run_hb():
    sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI")
    import re as _re
    from eegfmri_utils_new_backbone import (apply_alignment, compute_reference_covariance,
                                            load_split_4way_from_teacher, load_subject_data,
                                            map_labels_to_binary)
    ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
    out = []
    for fn in sorted(os.listdir(ck)):
        m = _re.match(r"split_(Subject\d+)\.npz", fn)
        if not m:
            continue
        subj = m.group(1)
        X, y, blk, names = load_subject_data(r"D:\Coding\EEG-fMRI", subj.replace("Subject", ""))
        if X is None:
            print(f"  [skip] {subj} 数据为空")
            continue
        names = list(names)
        if "C3" not in names or "C4" not in names:
            print(f"  [skip] {subj} 无 C3/C4: {names[:8]}")
            continue
        y = map_labels_to_binary(y)
        btr, bva, bca, bte = load_split_4way_from_teacher(os.path.join(ck, fn))
        blk = np.asarray(blk)
        tr, te = np.isin(blk, btr), np.isin(blk, bte)
        ca = np.isin(blk, list(bca) + list(bva))
        if ca.sum() < 10:
            ca = np.isin(blk, bva)
        R = compute_reference_covariance([X[tr]])
        bp = bandpower(apply_alignment(X.astype(np.float32), R))
        if bp.ndim != 2:
            continue
        out.append((subj, y, tr, ca, te, bp, names))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="OpenBMI", choices=["OpenBMI", "WBCIC", "HB"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    data = (run_openbmi() if a.dataset == "OpenBMI"
            else (run_wbcic() if a.dataset == "WBCIC" else run_hb()))
    if a.limit:
        data = data[:a.limit]
    print(f"{a.dataset}: {len(data)} 名被试")

    order = order_channels(data[0][6])
    budget = BUDGET[a.dataset]
    rows = []
    for name, y, tr, ca, te, bp, names in data:
      try:
        c2 = [names.index("C3"), names.index("C4")]
        p1 = fit_predict(bp[tr][:, c2], y[tr], bp[te][:, c2])
        p1c = fit_predict(bp[tr][:, c2], y[tr], bp[ca][:, c2])
        rec = dict(subject=name, n=int(te.sum()),
                   acc_2ch=float((p1.argmax(1) == y[te]).mean()))
        for k in KS:
            ci = order[:k]
            p2 = fit_predict(bp[tr][:, ci], y[tr], bp[te][:, ci])
            frac = float(np.clip((budget - 2.0) / (k - 2.0), 0.02, 1.0))
            t = pick_threshold(p1c.max(1), frac)
            ask = p1.max(1) < t
            pred = np.where(ask[:, None], p2, p1)
            rec[f"acc_k{k}"] = float((pred.argmax(1) == y[te]).mean())
            rec[f"ch_k{k}"] = float(k * ask.mean() + 2 * (1 - ask.mean()))
            rec[f"ask_k{k}"] = float(ask.mean())
        rows.append(rec)
        print(f"  {name} 2ch {rec['acc_2ch']*100:.1f} " +
              " ".join(f"k{k}:{rec[f'acc_k{k}']*100:.1f}/{rec[f'ch_k{k}']:.1f}" for k in KS),
              flush=True)
      except Exception as e:
        print(f"  [skip] {name}: {type(e).__name__} {e}", flush=True)

    OUT = rf"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new\{a.dataset}_cascade"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "per_subject.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {OUT} n={len(rows)}")
    for k in KS:
        acc = np.array([r[f"acc_k{k}"] for r in rows]) * 100
        ch = np.array([r[f"ch_k{k}"] for r in rows])
        print(f"  k={k:2d}: acc {acc.mean():6.2f} ± {acc.std(ddof=1)/np.sqrt(len(acc)):.2f}"
              f"  channels {ch.mean():5.2f}")


if __name__ == "__main__":
    main()
