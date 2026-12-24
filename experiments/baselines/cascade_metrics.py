#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为通道级联（表 II 中每个数据集选定的 k）补齐 AUC / F1 / Recall / kappa。
   复用 run_cascade_3ds 的加载与特征函数，结果写到新文件 cascade_metrics.csv。"""
import argparse
import csv
import os
import sys

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"D:\deepseekdsh")
import run_cascade_3ds as C  # noqa: E402

K_SEL = {"OpenBMI": 32, "WBCIC": 16, "HB": 22}
OUT = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new"


def fit_pred(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)


def run(ds):
    data = {"OpenBMI": C.run_openbmi, "WBCIC": C.run_wbcic, "HB": C.run_hb}[ds]()
    if not data:
        print(ds, "无数据")
        return
    order = C.order_channels(data[0][6])
    k = K_SEL[ds]
    budget = C.BUDGET[ds]
    rows = []
    for name, y, tr, ca, te, bp, names in data:
        try:
            c2 = [names.index("C3"), names.index("C4")]
            p1 = fit_pred(bp[tr][:, c2], y[tr], bp[te][:, c2])
            p1c = fit_pred(bp[tr][:, c2], y[tr], bp[ca][:, c2])
            ci = order[:k]
            p2 = fit_pred(bp[tr][:, ci], y[tr], bp[te][:, ci])
            frac = float(np.clip((budget - 2.0) / (k - 2.0), 0.02, 1.0))
            t = C.pick_threshold(p1c.max(1), frac)
            ask = p1.max(1) < t
            pred = np.where(ask[:, None], p2, p1)
            yt = y[te]
            lab = pred.argmax(1)
            correct = (lab == yt).astype(int)
            conf = pred.max(1)
            rows.append(dict(
                subject=name, n=int(te.sum()),
                acc=float(correct.mean()),
                auc=float(roc_auc_score(correct, conf)) if 0 < correct.sum() < len(correct) else np.nan,
                f1=float(f1_score(yt, lab, average="macro", zero_division=0)),
                recall=float(recall_score(yt, lab, average="macro", zero_division=0)),
                kappa=float(cohen_kappa_score(yt, lab)),
                ch=float(k * ask.mean() + 2 * (1 - ask.mean())),
            ))
        except Exception as e:
            print("  skip", name, type(e).__name__, e)
    p = os.path.join(OUT, ds + "_cascade", "cascade_metrics.csv")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    a = np.array([r["acc"] for r in rows]) * 100
    print(f"== {ds} k={k} n={len(rows)}")
    print(f"   acc {a.mean():6.2f} ± {a.std(ddof=1)/np.sqrt(len(a)):.2f}  "
          f"auc {np.nanmean([r['auc'] for r in rows])*100:6.2f}  "
          f"f1 {np.mean([r['f1'] for r in rows])*100:6.2f}  "
          f"recall {np.mean([r['recall'] for r in rows])*100:6.2f}  "
          f"kappa {np.mean([r['kappa'] for r in rows]):.3f}  "
          f"ch {np.mean([r['ch'] for r in rows]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["OpenBMI", "WBCIC", "HB"])
    a = ap.parse_args()
    run(a.dataset)
