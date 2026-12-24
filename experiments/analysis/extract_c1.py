"""提取论文所需的 C1（弃权信号）与 B5（门控信号源）实验数据"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import sys

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import fusion_dgaf as G

C = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"


def auc(score, label):
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def c1(tag, subjects):
    files = sorted(glob.glob(os.path.join(C, f"pred_{tag}_*.npz")))
    if not files:
        return
    bank = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        a, b = G.softmax_np(d['z_te_cp']), G.softmax_np(d['z_st_cp'])
        y = d['y_cp']
        F, _ = G._deferral_features(d['z_te_cp'], d['z_st_cp'])
        bank.append(dict(file=f, F=F,
                         rescue=((a.argmax(1) == y) & (b.argmax(1) != y)).astype(int)))
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        ps = G.softmax_np(d['z_st'])
        y = d['y_te']
        X = np.vstack([b['F'] for b in bank if b['file'] != f])
        yv = np.concatenate([b['rescue'] for b in bank if b['file'] != f])
        if yv.sum() < 2:
            continue
        Fte, _ = G._deferral_features(d['z_te'], d['z_st'])
        clf = G.LogisticRegression(max_iter=3000, C=0.5,
                                   class_weight='balanced').fit(X, yv)
        s = clf.predict_proba(Fte)[:, 1]
        corr = (ps.argmax(1) == y).astype(int)
        sig_conf, sig_arb = ps.max(1), 1.0 - s

        def sel(sig, cov):
            k = max(1, int(round(cov * len(y))))
            o = np.argsort(-sig)[:k]
            return float((ps.argmax(1)[o] == y[o]).mean())

        r = dict(subject=os.path.basename(f).split('_')[-1].replace('.npz', ''),
                 auc_conf=auc(sig_conf, corr), auc_arb=auc(sig_arb, corr))
        for cov in (0.8, 0.9):
            r[f'conf@{cov}'] = sel(sig_conf, cov)
            r[f'arb@{cov}'] = sel(sig_arb, cov)
        rows.append(r)
    df = pd.DataFrame(rows).set_index('subject')
    print(f"\n===== C1 弃权信号 · {tag}（{len(df)} 被试）=====")
    print(f"  学生置信度 AUC = {df['auc_conf'].mean():.4f} ± {df['auc_conf'].sem():.4f}")
    print(f"  仲裁分数   AUC = {df['auc_arb'].mean():.4f} ± {df['auc_arb'].sem():.4f}")
    d = (df['auc_arb'] - df['auc_conf']).dropna()
    print(f"  ΔAUC = {d.mean():+.4f}  p = {wilcoxon(d).pvalue:.4g}")
    for cov in (0.8, 0.9):
        a, b = df[f'conf@{cov}'], df[f'arb@{cov}']
        dd = (b - a).dropna()
        print(f"  cov={cov}: conf {a.mean():.4f} | arb {b.mean():.4f} | "
              f"Δ {(dd.mean()*100):+.2f}pp  p = {wilcoxon(dd).pvalue:.4g}")
    df.to_csv(os.path.join(C, f"c1_signal_{tag}.csv"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", type=str, default="cache2ch,wbcic2ch,eegfmri2ch")
    a = ap.parse_args()
    for tag in [t.strip() for t in a.tags.split(",") if t.strip()]:
        try:
            c1(tag, None)
        except Exception as e:
            print(tag, "失败:", e)
