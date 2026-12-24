# -*- coding: utf-8 -*-
"""
③ 重算诊断表   ⑤ 用主流水线重扫 λ

全部走 fusion_dgaf.py 的同一条路径（pooled=True, λ 默认 0.10），
这样 ③⑤ 与 TABLE I 的口径完全一致。结果落盘为 CSV。
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import fusion_dgaf as G  # noqa: E402

CK = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
DS = {"OpenBMI": "cache2ch_fix", "WBCIC-SHU": "wbcic2ch", "HB-EEG": "eegfmri2ch"}

sm = G.softmax_np


def auc(score, label):
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((pos[:, None] > neg[None, :]).mean()
                 + 0.5 * (pos[:, None] == neg[None, :]).mean())


# ======================================================================
# ③ 诊断
# ======================================================================
print("=" * 78)
print("③ 诊断表（标定划分，主流水线同款缓存）")
print("=" * 78)
rows = []
for name, tag in DS.items():
    files = sorted(glob.glob(os.path.join(CK, f"pred_{tag}_*.npz")))
    pt, ps, y = [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        pt.append(sm(d["z_te_cp"]))
        ps.append(sm(d["z_st_cp"]))
        y.append(d["y_cp"])
    pt, ps, y = np.vstack(pt), np.vstack(ps), np.concatenate(y)
    et = (pt.argmax(1) != y).astype(float)
    es = (ps.argmax(1) != y).astype(float)
    r = float(np.corrcoef(et, es)[0, 1])
    ct, cs = pt.max(1), ps.max(1)
    corr_t = (pt.argmax(1) == y).astype(int)
    corr_s = (ps.argmax(1) == y).astype(int)

    a_ts = auc(ct, corr_s)
    from scipy import stats
    p_ts = float(stats.mannwhitneyu(ct[corr_s == 1], ct[corr_s == 0]).pvalue)
    a_tt = auc(ct, corr_t)
    a_ss = auc(cs, corr_s)

    rows.append(dict(dataset=name, n_subjects=len(files), n_trials=len(y),
                     r_errors=r,
                     auc_teacher_to_student=a_ts, p_teacher_to_student=p_ts,
                     auc_teacher_own=a_tt, auc_student_own=a_ss))
    print(f"  {name:<10} r={r:+.4f}  T→S AUC={a_ts:.3f} (p={p_ts:.4f})  "
          f"T→own={a_tt:.3f}  S→own={a_ss:.3f}")

out = os.path.join(CK, "diag_table.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print(f"  → 已保存 {out}")

# ======================================================================
# ⑤ λ 重扫（与主结果同一函数）
# ======================================================================
print()
print("=" * 78)
print("⑤ λ 重扫（pooled_deferral，与 TABLE I 同一条路径）")
print("=" * 78)
LAMS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60]
sweep = []
for name, tag in DS.items():
    files = sorted(glob.glob(os.path.join(CK, f"pred_{tag}_*.npz")))
    bank = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        F, _ = G._deferral_features(d["z_te_cp"], d["z_st_cp"])
        a, b = sm(d["z_te_cp"]), sm(d["z_st_cp"])
        ycp = d["y_cp"]
        bank.append(dict(file=f, F=F,
                         rescue=((a.argmax(1) == ycp) & (b.argmax(1) != ycp)).astype(int)))
    from fusion_dgaf import NCH_TEACHER
    NCH = NCH_TEACHER.get(tag, 62)
    print(f"\n  {name}  (教师通道 {NCH}, n={len(files)})")
    for lam in LAMS:
        accs, chs, asks = [], [], []
        for f in files:
            d = np.load(f, allow_pickle=True)
            ptc, psc = sm(d["z_te_cp"]), sm(d["z_st_cp"])
            pt, ps = sm(d["z_te"]), sm(d["z_st"])
            F_cp, _ = G._deferral_features(d["z_te_cp"], d["z_st_cp"])
            F_te, _ = G._deferral_features(d["z_te"], d["z_st"])
            ask, pred, ch = G._pooled_deferral(
                bank, f, F_cp, d["y_cp"], psc, ptc, F_te, ps, pt,
                use_gate=True, lam_budget=lam, nch=NCH)
            accs.append(float((pred == d["y_te"]).mean()))
            chs.append(float(ch.mean()))
            asks.append(float(ask.mean()))
        sweep.append(dict(dataset=name, lam=lam,
                          acc=np.mean(accs) * 100,
                          ch=np.mean(chs), ask=np.mean(asks)))
        print(f"    λ={lam:<5} acc={np.mean(accs)*100:6.2f}%  "
              f"ch={np.mean(chs):5.2f}  ask={np.mean(asks):.3f}")

out2 = os.path.join(CK, "dgaf_budget_curve_fusion.csv")
pd.DataFrame(sweep).to_csv(out2, index=False)
print(f"\n  → 已保存 {out2}")
