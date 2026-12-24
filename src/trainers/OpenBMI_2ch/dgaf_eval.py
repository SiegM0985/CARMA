#!/usr/bin/env python3
"""
DGAF 的完整评估：效用曲线 + 等价性检验 + 消融显著性

补齐三件事，使结论可发表：
  1. **等价性检验（TOST）**：DGAF 与教师在精度上是否"统计等价"
     （普通 t 检验只能拒绝"有差异"，不能证明"无差异"）
  2. **预算曲线**：扫 λ（通道成本权重），得到 (平均通道, 精度) 的帕累托前沿，
     并对比几个 baseline（学生单独 / 教师单独 / 置信度门控 / 随机求助）
  3. **消融显著性**：分歧特征、几何特征各自贡献的配对检验

用法：
    python dgaf_eval.py --tag cache2ch
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import fusion_dgaf as G


def collect(files, lam, use_disagree=True, use_geom=True):
    """在给定 λ 下评估所有被试，返回逐被试 DataFrame。"""
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        z_te, z_st, y = d['z_te'], d['z_st'], d['y_te']
        z_te_cp, z_st_cp, y_cp = d['z_te_cp'], d['z_st_cp'], d['y_cp']
        subj = os.path.basename(f).split('_')[-1].replace('.npz', '')
        ps, pt = G.softmax_np(z_st), G.softmax_np(z_te)
        ps_cp, pt_cp = G.softmax_np(z_st_cp), G.softmax_np(z_te_cp)
        F_cp, _ = G._deferral_features(z_te_cp, z_st_cp, use_disagree, use_geom)
        F_te, _ = G._deferral_features(z_te, z_st, use_disagree, use_geom)
        old = G._learn_deferral_policy.__defaults__
        try:
            G._learn_deferral_policy.__defaults__ = (True, lam)
            ask, pred, ch = G._learn_deferral_policy(
                F_cp, y_cp, ps_cp, pt_cp, F_te, ps, pt, use_gate=True)
        finally:
            G._learn_deferral_policy.__defaults__ = old
        rows.append(dict(subject=subj, n=len(y), acc=float((pred == y).mean()),
                         mean_ch=float(ch.mean()), ask=float(ask.mean())))
    return pd.DataFrame(rows).set_index('subject')


def tost(x, y, margin):
    """等价性检验（配对，两单侧 t 检验的简化报告）。"""
    from scipy.stats import ttest_1samp
    d = np.asarray(x) - np.asarray(y)
    # H0: |mean(d)| >= margin  vs  H1: |mean(d)| < margin
    p_low = ttest_1samp(d, -margin, alternative='greater').pvalue
    p_high = ttest_1samp(d, margin, alternative='less').pvalue
    return max(p_low, p_high), d.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache_dir', type=str,
                    default=r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions")
    ap.add_argument('--tag', type=str, default='cache2ch')
    ap.add_argument('--margin', type=float, default=0.02,
                    help='等价性边界（默认 2pp）')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.cache_dir, f"pred_{args.tag}_*.npz")))
    print("=" * 92)
    print(f"DGAF 完整评估 | {len(files)} 被试 | tag={args.tag}")
    print("=" * 92)

    # ---------- 基线 ----------
    base = {}
    for mode in ('teacher', 'student'):
        df = G.eval_per_subject(files, mode).set_index('subject')
        base[mode] = df['acc']
        print(f"  {mode:<8} acc={df['acc'].mean():.4f} ±{df['acc'].sem():.4f} "
              f"通道={df['mean_channels'].mean():5.1f}")

    # ---------- λ 扫描：预算-精度前沿 ----------
    print("\n【预算曲线】DGAF：λ 越大越省通道")
    print(f"  {'λ':>6} {'acc':>8} {'平均通道':>9} {'求助率':>8} {'vs教师':>9}")
    curve = []
    for lam in (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60):
        df = collect(files, lam)
        dd = (df['acc'] - base['teacher']).dropna() * 100
        p = wilcoxon(dd).pvalue if not np.allclose(dd, 0) else np.nan
        curve.append(dict(lam=lam, acc=df['acc'].mean(), ch=df['mean_ch'].mean(),
                          ask=df['ask'].mean()))
        print(f"  {lam:>6.2f} {df['acc'].mean():>8.4f} {df['mean_ch'].mean():>9.1f} "
              f"{df['ask'].mean():>8.3f} {dd.mean():>+8.2f}pp (p={p:.4f})")

    # ---------- 主结果：λ=0.10 下做等价性检验 ----------
    print(f"\n【等价性检验 TOST】DGAF(λ=0.10) vs 教师，等价边界 ±{args.margin*100:.0f}pp")
    main_df = collect(files, 0.10)
    p_eq, md = tost(main_df['acc'], base['teacher'], args.margin)
    print(f"  精度差 = {md*100:+.2f}pp   TOST p = {p_eq:.4f}   "
          f"{'✅ 统计等价' if p_eq < 0.05 else '❌ 不能断言等价'}")
    print(f"  平均通道 = {main_df['mean_ch'].mean():.1f}  "
          f"(相对教师 62 通道降低 {100*(1-main_df['mean_ch'].mean()/62):.1f}%)")

    # ---------- 消融显著性 ----------
    print("\n【消融显著性】配对检验（n=%d）" % len(main_df))
    for name, kw in (('去掉分歧特征', dict(use_disagree=False)),
                     ('去掉几何特征', dict(use_geom=False))):
        df = collect(files, 0.10, **kw)
        d_acc = (df['acc'] - main_df['acc']).dropna() * 100
        d_ch = (df['mean_ch'] - main_df['mean_ch']).dropna()
        pa = wilcoxon(d_acc).pvalue if not np.allclose(d_acc, 0) else np.nan
        pc = wilcoxon(d_ch).pvalue if not np.allclose(d_ch, 0) else np.nan
        print(f"  {name:<12} Δacc={d_acc.mean():+.2f}pp (p={pa:.4f})   "
              f"Δ通道={d_ch.mean():+.1f} (p={pc:.4f})")

    pd.DataFrame(curve).to_csv(os.path.join(args.cache_dir,
                                            f"dgaf_budget_curve_{args.tag}.csv"), index=False)
    main_df.to_csv(os.path.join(args.cache_dir,
                                f"dgaf_main_{args.tag}.csv"))
    print("\n已保存预算曲线与主结果。")


if __name__ == "__main__":
    main()
