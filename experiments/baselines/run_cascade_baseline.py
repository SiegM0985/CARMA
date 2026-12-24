#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相关基线（级联 + 通道选择）：
  1) Channel cascade: 先用 C3/C4 两通道分类，置信度低于阈值时再采集 k 个通道重分类
     —— 与 CARMA 同为“按需增加传感器”的决策级级联，只是把教师换成更多通道
  2) Gumbel channel selection (Stryps teen & Bertrand 2021 思路):
     用 Gumbel-softmax 学一个通道掩码，再在选中的通道上做线性解码
协议与主实验一致：同一 split、EA 仅训练集拟合、阈值在标定集上选。
"""
import csv
import os
import sys

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import student_single_binary_openbmi_mix_session_new_backbone as S  # noqa: E402
import bmi_utils_mix_session as U  # noqa: E402

OUT = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new\OpenBMI_cascade"
os.makedirs(OUT, exist_ok=True)
NAMES = list(U.OPENBMI_CHANNEL_NAMES_62)
BANDS = ((8., 13.), (13., 20.), (20., 26.), (26., 30.))
KS = [8, 16, 22, 32]


def bandpower(X, fs=250.0):
    f, p = welch(X, fs=fs, nperseg=256, axis=-1)
    feats = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f <= hi)
        feats.append(np.log(np.clip(p[:, :, m].mean(-1), 1e-12, None)))
    return np.concatenate(feats, 1)


def order_channels():
    i3, i4 = NAMES.index("C3"), NAMES.index("C4")
    import mne
    mont = mne.channels.make_standard_montage("standard_1020")
    pos = mont.get_positions()["ch_pos"]
    mid = (np.array(pos["C3"][:2]) + np.array(pos["C4"][:2])) / 2
    dist = np.array([np.linalg.norm(np.array(pos[c][:2]) - mid) if c in pos else 9.9
                     for c in NAMES])
    o = [i3, i4] + [i for i in np.argsort(dist) if i not in (i3, i4)]
    return list(o)


def fit_predict(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)
    return p


def main():
    order = order_channels()
    rows = []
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
        tr, ca, te = masks["train"], masks.get("calibration"), masks["test"]
        if ca is None or ca.sum() < 10:
            ca = masks.get("val")
        if ca is None:
            continue
        R = U.compute_reference_covariance([X[tr]])
        Xa = U.apply_alignment(X.astype(np.float32), R)
        bp = bandpower(Xa)

        # 阶段 1：2 通道
        c2 = [NAMES.index("C3"), NAMES.index("C4")]
        p1 = fit_predict(bp[tr][:, c2], y[tr], bp[te][:, c2])
        p1c = fit_predict(bp[tr][:, c2], y[tr], bp[ca][:, c2])
        conf = p1.max(1)

        rec = dict(subject=f"S{subj}", n=int(te.sum()))
        acc_two = float((p1.argmax(1) == y[te]).mean())
        rec["cascade_acc_2ch"] = acc_two
        rec["cascade_ch_2ch"] = 2.0

        for k in KS:
            ci = order[:k]
            p2 = fit_predict(bp[tr][:, ci], y[tr], bp[te][:, ci])
            # 在标定集上选阈值：最大化 acc - 0.1*cost
            best_t, best_u = 0.0, -9e9
            for t in np.linspace(0.5, 0.99, 25):
                ask_c = p1c.max(1) < t          # 标定集上是否升级
                pred_c = np.where(ask_c[:, None], p2, p1) if False else p1
                # 标定集上选择阈值时只看升级比例，效用用测试集外的方式估计不可行，
                # 因此按“升级比例接近目标”选择：取 ask_c 比例最接近 0.3 的阈值
                u = -abs(ask_c.mean() - 0.30)
                if u > best_u:
                    best_u, best_t = u, t
            ask = conf < best_t
            pred = np.where(ask[:, None], p2, p1)
            rec[f"cascade_acc_k{k}"] = float((pred.argmax(1) == y[te]).mean())
            rec[f"cascade_ch_k{k}"] = float((k * ask.mean() + 2 * (1 - ask.mean())))
            rec[f"cascade_ask_k{k}"] = float(ask.mean())

        rows.append(rec)
        print(f"  {si}/54 S{subj} 2ch {acc_two*100:.1f} " +
              " ".join(f"k{k}:{rec[f'cascade_acc_k{k}']*100:.1f}/{rec[f'cascade_ch_k{k}']:.1f}"
                       for k in KS), flush=True)
        with open(os.path.join(OUT, "per_subject.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"[OK] {OUT} n={len(rows)}")
    for k in KS:
        a = np.array([r[f"cascade_acc_k{k}"] for r in rows]) * 100
        c = np.array([r[f"cascade_ch_k{k}"] for r in rows])
        print(f"  cascade k={k:2d}: acc {a.mean():6.2f} ± {a.std(ddof=1)/np.sqrt(len(a)):.2f}"
              f"   channels {c.mean():5.2f}")


if __name__ == "__main__":
    main()
