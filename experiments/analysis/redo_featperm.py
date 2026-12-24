# -*- coding: utf-8 -*-
"""
④b 特征置换测试：打乱仲裁器输入特征的各列（保留标签），
在真实 ask 率下评估 —— 验证六维描述子是否携带真实信息

结果追加写入 permutation_results/feature_permutation.csv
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
NREP = 10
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
        out.append(dict(file=f, F=F_cp, F_te=F_te, y_cp=ycp, y_te=d["y_te"],
                        pt_cp=ptc, ps_cp=psc,
                        pt_te=sm(d["z_te"]), ps_te=sm(d["z_st"]),
                        rescue=((ptc.argmax(1) == ycp) &
                                (psc.argmax(1) != ycp)).astype(int)))
    return out


def eval_at_rate(subj, bank, real_ask, use_permuted_features):
    X = np.vstack([b["Fp"] if use_permuted_features else b["F"]
                   for b in bank if b["file"] != subj["file"]])
    yv = np.concatenate([b["rescue"] for b in bank if b["file"] != subj["file"]])
    if yv.sum() < 3:
        return None
    clf = LogisticRegression(max_iter=3000, C=0.5,
                             class_weight="balanced").fit(X, yv)
    Fte = subj["Fp_te"] if use_permuted_features else subj["F_te"]
    s_te = clf.predict_proba(Fte)[:, 1]
    k = int(round(real_ask * len(s_te)))
    ask = np.zeros(len(s_te), dtype=bool)
    if k > 0:
        ask[np.argsort(-s_te)[:k]] = True
    pred = np.where(ask, subj["pt_te"].argmax(1), subj["ps_te"].argmax(1))
    return float((pred == subj["y_te"]).mean())


for name, tag in DS.items():
    data = load(tag)
    nch = G.NCH_TEACHER.get(tag, 62)
    print("=" * 70)
    print(name, flush=True)

    # 真实 ask 率（与主结果同一阈值搜索）
    real_ask = []
    for d in data:
        X = np.vstack([b["F"] for b in data if b["file"] != d["file"]])
        yv = np.concatenate([b["rescue"] for b in data if b["file"] != d["file"]])
        clf = LogisticRegression(max_iter=3000, C=0.5,
                                 class_weight="balanced").fit(X, yv)
        s_cp = clf.predict_proba(d["F"])[:, 1]
        best_t, best_u = 1.0, -1e9
        for t in np.linspace(0.02, 0.98, 49):
            ask = s_cp >= t
            pred = np.where(ask, d["pt_cp"].argmax(1), d["ps_cp"].argmax(1))
            a = float((pred == d["y_cp"]).mean())
            cost = (nch * ask.mean() + 2.0 * (1 - ask.mean())) / nch
            u = a - 0.10 * cost
            if u > best_u:
                best_u, best_t = u, t
        real_ask.append(float((s_cp >= best_t).mean()))

    base = [eval_at_rate(d, data, a, False) for d, a in zip(data, real_ask)]
    base = [x for x in base if x]
    real_acc = np.mean(base) * 100

    accs = []
    for rep in range(NREP):
        rs = np.random.RandomState(rep)
        perm = []
        for d in data:
            Fp = d["F"].copy()
            Fp_te = d["F_te"].copy()
            for j in range(Fp.shape[1]):
                Fp[:, j] = rs.permutation(Fp[:, j])
                Fp_te[:, j] = rs.permutation(Fp_te[:, j])
            perm.append(dict(d, Fp=Fp, Fp_te=Fp_te))
        r = [eval_at_rate(d, perm, a, True) for d, a in zip(perm, real_ask)]
        r = [x for x in r if x]
        accs.append(np.mean(r) * 100)
    accs = np.array(accs)
    print(f"  真实 {real_acc:.2f}%   特征置换 {accs.mean():.2f} ± {accs.std(ddof=1):.2f}"
          f"   下降 {real_acc - accs.mean():.2f} pp", flush=True)
    pd.DataFrame(dict(dataset=name, real=real_acc,
                      feat_perm_mean=accs.mean(),
                      feat_perm_sd=accs.std(ddof=1),
                      drop=real_acc - accs.mean()),
                 index=[0]).to_csv(
        os.path.join(OUT, f"feature_permutation_{tag}.csv"), index=False)
