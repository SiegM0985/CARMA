#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
主对比所需的分类指标：accuracy / recall(macro) / F1(macro) / Cohen's kappa
外加与教师的配对 Wilcoxon 检验。

配置：teacher、student、CARMA、disagreement-only、student-confidence、
random、oracle —— 与实验 B 的预算匹配约定一致（每被试求助 k 个试次）。

输出：exp_metrics.csv（逐被试）、exp_metrics_summary.csv（汇总 + p 值）
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import fusion_dgaf as FG  # noqa: E402

CK = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
OUT = r"D:\deepseekdsh\exp_results"
DATASETS = [("OpenBMI", "pred_cache2ch_fix_*.npz", "cache2ch_fix"),
            ("WBCIC-SHU", "pred_wbcic2ch_*.npz", "wbcic2ch"),
            ("HB-EEG", "pred_eegfmri2ch_*.npz", "eegfmri2ch")]


def softmax(z):
    return FG.softmax_np(z)


def topk(score, k, largest=True):
    m = np.zeros(len(score), bool)
    if k <= 0:
        return m
    o = np.argsort(-score if largest else score, kind="stable")
    m[o[:k]] = True
    return m


def metrics(y, pred):
    return dict(acc=float((pred == y).mean()),
                recall=float(recall_score(y, pred, average="macro", zero_division=0)),
                f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                kappa=float(cohen_kappa_score(y, pred)))


def run(name, pattern, tag):
    files = sorted(glob.glob(os.path.join(CK, pattern)))
    nch = FG.NCH_TEACHER[tag]
    bank = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        F, _ = FG._deferral_features(d["z_te_cp"], d["z_st_cp"], True, True)
        pt_cp, ps_cp = softmax(d["z_te_cp"]), softmax(d["z_st_cp"])
        ycp = d["y_cp"]
        rescue = ((pt_cp.argmax(1) == ycp) & (ps_cp.argmax(1) != ycp)).astype(int)
        bank.append(dict(file=f, F=F, rescue=rescue))

    rng = np.random.default_rng(20261028)
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        y = d["y_te"]
        n = len(y)
        pt, ps = softmax(d["z_te"]), softmax(d["z_st"])
        pt_cp, ps_cp = softmax(d["z_te_cp"]), softmax(d["z_st_cp"])
        y_cp = d["y_cp"]
        pred_t, pred_s = pt.argmax(1), ps.argmax(1)
        subj = os.path.basename(f).split("_")[-1].replace(".npz", "")

        F_cp, _ = FG._deferral_features(d["z_te_cp"], d["z_st_cp"], True, True)
        F_te, _ = FG._deferral_features(d["z_te"], d["z_st"], True, True)
        ask_c, pred_c, ch_c = FG._pooled_deferral(
            bank, f, F_cp, y_cp, ps_cp, pt_cp, F_te, ps, pt, nch=nch)
        k = int(round(ask_c.mean() * n))

        L1 = np.abs(pt - ps).sum(1)
        configs = {
            "teacher": pred_t,
            "student": pred_s,
            "carma": pred_c,
            "disagreement": np.where(topk(L1, k, True), pred_t, pred_s),
            "student_conf": np.where(topk(ps.max(1), k, False), pred_t, pred_s),
        }
        # random：200 次平均指标
        vals = {m: [] for m in ["acc", "recall", "f1", "kappa"]}
        for _ in range(200):
            m = np.zeros(n, bool)
            m[rng.choice(n, size=min(k, n), replace=False)] = True
            mt = metrics(y, np.where(m, pred_t, pred_s))
            for kk in vals:
                vals[kk].append(mt[kk])
        rec = {"dataset": name, "subject": subj, "n": n, "ch": float(ch_c.mean()),
               "ask": float(ask_c.mean())}
        for cfg, pred in configs.items():
            for kk, v in metrics(y, pred).items():
                rec[f"{cfg}_{kk}"] = v
        for kk in vals:
            rec[f"random_{kk}"] = float(np.mean(vals[kk]))
        rows.append(rec)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    dfs = [run(*ds) for ds in DATASETS]
    d = pd.concat(dfs, ignore_index=True)
    d.to_csv(os.path.join(OUT, "exp_metrics.csv"), index=False)

    CFG = ["teacher", "student", "carma", "disagreement", "student_conf", "random"]
    summ = []
    for ds in d["dataset"].unique():
        s = d[d["dataset"] == ds]
        ref = s["teacher_acc"].values
        for cfg in CFG:
            r = dict(dataset=ds, config=cfg,
                     acc=s[f"{cfg}_acc"].mean() * 100,
                     recall=s[f"{cfg}_recall"].mean() * 100,
                     f1=s[f"{cfg}_f1"].mean() * 100,
                     kappa=s[f"{cfg}_kappa"].mean())
            if cfg != "teacher":
                diff = s[f"{cfg}_acc"].values - ref
                try:
                    p = wilcoxon(diff).pvalue
                except Exception:
                    p = float("nan")
                r["p_vs_teacher"] = float(p)
                r["delta_pp"] = float(diff.mean() * 100)
            else:
                r["p_vs_teacher"] = float("nan")
                r["delta_pp"] = 0.0
            # 指标的 SEM
            for kk in ["acc", "recall", "f1", "kappa"]:
                v = s[f"{cfg}_{kk}"].values
                r[f"{kk}_sem"] = float(v.std(ddof=1) / np.sqrt(len(v)))
            summ.append(r)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "exp_metrics_summary.csv"), index=False)
    print(pd.DataFrame(summ).to_string(index=False,
                                       float_format=lambda x: f"{x:.3f}"))
