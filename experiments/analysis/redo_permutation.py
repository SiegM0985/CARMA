# -*- coding: utf-8 -*-
"""
④ 等预算置换零假设检验（与 TABLE I 同一流水线，λ=0.10）

真实情形：池化仲裁器按自身阈值求助 -> (ask, acc)
每次置换：打乱训练集的 rescue 标签 -> 重训仲裁器 ->
          在本人 calibCP 上把阈值调到**恰好等于真实 ask 率**（top-k）-> 测测试集
p = 置换精度 >= 真实精度 的比例
结果落盘 permutation_<tag>.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import fusion_dgaf as G  # noqa: E402

CK = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
OUT = os.path.join(CK, "permutation_results")
os.makedirs(OUT, exist_ok=True)

DS = {"OpenBMI": "cache2ch_fix", "WBCIC-SHU": "wbcic2ch", "HB-EEG": "eegfmri2ch"}
LAM = 0.10
NPERM = 40
sm = G.softmax_np


def load(tag):
    files = sorted(glob.glob(os.path.join(CK, f"pred_{tag}_*.npz")))
    out = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        F_cp, _ = G._deferral_features(d["z_te_cp"], d["z_st_cp"])
        F_te, _ = G._deferral_features(d["z_te"], d["z_st"])
        ptc, psc = sm(d["z_te_cp"]), sm(d["z_st_cp"])
        ycp = d["y_cp"]
        out.append(dict(
            file=f,
            F=F_cp,
            F_te=F_te,
            y_cp=ycp,
            y_te=d["y_te"],
            pt_cp=ptc, ps_cp=psc,
            pt_te=sm(d["z_te"]), ps_te=sm(d["z_st"]),
            rescue=((ptc.argmax(1) == ycp) & (psc.argmax(1) != ycp)).astype(int)))
    return out


def run(subj, bank, lam=LAM, real_ask=None, nch=62):
    """nch 用于成本归一；real_ask 非空时把 ask 率钉死"""
    X = np.vstack([b["F"] for b in bank if b["file"] != subj["file"]])
    yv = np.concatenate([b["rescue"] for b in bank if b["file"] != subj["file"]])
    if yv.sum() < 3:
        return None
    clf = LogisticRegression(max_iter=3000, C=0.5,
                             class_weight="balanced").fit(X, yv)
    s_cp = clf.predict_proba(subj["F"])[:, 1]
    s_te = clf.predict_proba(subj["F_te"])[:, 1]

    if real_ask is None:
        best_t, best_u = 1.0, -1e9
        for t in np.linspace(0.02, 0.98, 49):
            ask = s_cp >= t
            pred = np.where(ask, subj["pt_cp"].argmax(1), subj["ps_cp"].argmax(1))
            a = float((pred == subj["y_cp"]).mean())
            cost = (nch * ask.mean() + 2.0 * (1 - ask.mean())) / nch
            u = a - lam * cost
            if u > best_u:
                best_u, best_t = u, t
        ask_te = s_te >= best_t
    else:
        k = int(round(real_ask * len(s_te)))
        ask_te = np.zeros(len(s_te), dtype=bool)
        if k > 0:
            ask_te[np.argsort(-s_te)[:k]] = True
    pred = np.where(ask_te, subj["pt_te"].argmax(1), subj["ps_te"].argmax(1))
    return float((pred == subj["y_te"]).mean()), float(ask_te.mean())


for name, tag in DS.items():
    data = load(tag)
    nch = G.NCH_TEACHER.get(tag, 62)
    print("=" * 74)
    print(f"{name}  n={len(data)}  NCH={nch}")
    print("=" * 74, flush=True)

    # 真实
    real = [run(d, data, nch=nch) for d in data]
    real = [r for r in real if r]
    real_acc = np.mean([r[0] for r in real]) * 100
    real_ask = [r[1] for r in real]
    print(f"  真实: acc={real_acc:.2f}%  ask={np.mean(real_ask):.3f}", flush=True)

    rows = []
    for seed in range(NPERM):
        rs = np.random.RandomState(seed)
        perm = [dict(d, rescue=rs.permutation(d["rescue"])) for d in data]
        res = [run(d, perm, real_ask=a, nch=nch)
               for d, a in zip(data, real_ask)]
        res = [r for r in res if r]
        if not res:
            continue
        acc = np.mean([r[0] for r in res]) * 100
        rows.append(dict(seed=seed, acc=acc, p=100.0))
        print(f"    perm {seed+1:>2}/{NPERM}: {acc:6.2f}%", flush=True)

    pa = np.array([r["acc"] for r in rows])
    ge = int((pa >= real_acc).sum())
    df = pd.DataFrame(rows)
    df["real_acc"] = real_acc
    df["real_ask"] = np.mean(real_ask)
    df["gain"] = real_acc - df["acc"]
    fp = os.path.join(OUT, f"permutation_{tag}.csv")
    df.to_csv(fp, index=False)
    print(f"  置换 {pa.mean():.2f} ± {pa.std(ddof=1):.2f}   "
          f"增益 {real_acc - pa.mean():+.2f}   "
          f"p = {(ge + 1) / (len(pa) + 1):.4f}")
    print(f"  → {fp}\n", flush=True)
