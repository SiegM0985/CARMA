#!/usr/bin/env python3
"""
54 被试级统计分析 (OpenBMI 双通道)

作用：把 student_evaluation_*.csv 汇总成"有统计功效"的结论 —— 这正是 3 被试时做不到的。

对每个配置输出：
  · 均值 ± 标准误（SEM），以及被试间标准差
  · Coverage 的均值与 95% 置信区间（检验是否锚定在 1−α）
  · 与 Full 配置的**被试级配对检验**：均值差、95% CI、Wilcoxon 符号秩 p 值、Cohen's d_z
  · 选择性增益 ΔSel = Sel_Acc − Base_Acc（拒判是否真的提升精度）的配对检验
  · 失败模式统计：Coverage 过低的被试数、AURC 异常被试数

用法：
  python analyze_54.py --dir <输出目录> [--ref Full_FLiDA]
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None


def sem(x):
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def paired_test(a, b):
    """a = ref, b = candidate. Returns dict of paired stats. diff = b - a."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    d = b - a
    md = d.mean()
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    ci = 1.96 * se
    if wilcoxon is not None and n > 5 and not np.allclose(d, 0):
        try:
            p = float(wilcoxon(d).pvalue)
        except Exception:
            p = np.nan
    else:
        p = np.nan
    dz = md / (d.std(ddof=1) + 1e-12) if n > 1 else np.nan
    return {'n': n, 'mean_diff': md, 'ci95': ci, 'p': p, 'dz': dz,
            'n_better': int((d > 0).sum()), 'n_worse': int((d < 0).sum())}


def load_configs(out_dir):
    dfs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "student_evaluation_*.csv"))):
        name = os.path.basename(f)[len("student_evaluation_"):-len(".csv")]
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if len(df) and 'Subject' in df.columns:
            dfs[name] = df.set_index('Subject').sort_index()
    return dfs


METRICS = [('Base_Acc', 'Base_Acc'), ('Coverage', 'Coverage'), ('Sel_Acc', 'Sel_Acc'),
           ('FCR', 'FCR'), ('AURC_C', 'AURC'), ('E_AURC_C', 'E_AURC'),
           ('Risk@Cov0.8_C', 'Risk@Cov0.8'), ('ECE_After', 'ECE_After'),
           ('Temp_T', 'Temp_T')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', type=str, required=True, help='存放 student_evaluation_*.csv 的目录')
    ap.add_argument('--ref', type=str, default='Full_FLiDA')
    ap.add_argument('--alpha', type=float, default=0.10, help='拒判标称 α')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    dfs = load_configs(args.dir)
    if not dfs:
        print("没有找到任何 student_evaluation_*.csv in", args.dir)
        return
    print("=" * 100)
    print("发现配置: " + ", ".join("%s(n=%d)" % (k, len(v)) for k, v in dfs.items()))
    print("=" * 100)

    # ---------------- 1) 各配置总体统计 ----------------
    rows = []
    for name, df in dfs.items():
        r = {'Config': name, 'N': len(df)}
        for col, short in METRICS:
            if col not in df.columns:
                continue
            v = df[col].astype(float)
            if col in ('Base_Acc', 'Coverage', 'Sel_Acc', 'FCR'):
                r[short] = "%.2f±%.2f" % (v.mean() * 100, sem(v) * 100)
            else:
                r[short] = "%.4f±%.4f" % (v.mean(), sem(v))
        # 选择性增益
        gain = (df['Sel_Acc'] - df['Base_Acc']).astype(float) * 100
        r['dSel(pp)'] = "%.2f±%.2f" % (gain.mean(), sem(gain))
        r['dSel>0 被试数'] = "%d/%d" % (int((gain > 0).sum()), len(gain))
        rows.append(r)
    summary = pd.DataFrame(rows)
    print("\n【各配置总体统计（均值±SEM）】")
    print(summary.to_string(index=False))

    # ---------------- 2) Coverage 是否锚定 1−α ----------------
    print("\n【Coverage 是否锚定标称 %.0f%%】" % ((1 - args.alpha) * 100))
    for name, df in dfs.items():
        cov = df['Coverage'].astype(float)
        lo = cov.mean() - 1.96 * sem(cov)
        hi = cov.mean() + 1.96 * sem(cov)
        bad = int(((cov < 1 - args.alpha - 0.10) | (cov > 1 - args.alpha + 0.10)).sum())
        print("  %-22s mean=%.3f  95%%CI=[%.3f,%.3f]  偏离±10pp 的被试数=%d/%d"
              % (name, cov.mean(), lo, hi, bad, len(cov)))

    # ---------------- 3) 配对检验 vs ref ----------------
    if args.ref in dfs:
        ref = dfs[args.ref]
        print("\n【与 %s 的被试级配对检验 (diff = candidate − ref)】" % args.ref)
        prot_rows = []
        for name, df in dfs.items():
            if name == args.ref:
                continue
            common = ref.index.intersection(df.index)
            if len(common) < 5:
                print("  %-22s 公共被试仅 %d 个，跳过" % (name, len(common)))
                continue
            row = {'Config': name, 'N_pair': len(common)}
            for col, short in (('Base_Acc', 'Base'), ('Coverage', 'Cov'),
                               ('Sel_Acc', 'Sel'), ('AURC_C', 'AURC')):
                if col not in df.columns or col not in ref.columns:
                    continue
                st = paired_test(ref.loc[common, col].astype(float),
                                 df.loc[common, col].astype(float))
                scale = 100 if col in ('Base_Acc', 'Coverage', 'Sel_Acc') else 1
                row['d' + short] = "%.2f" % (st['mean_diff'] * scale)
                row['d%s_CI' % short] = "±%.2f" % (st['ci95'] * scale)
                row['d%s_p' % short] = ("<0.001" if (st['p'] == st['p'] and st['p'] < 0.001)
                                        else ("%.3f" % st['p'] if st['p'] == st['p'] else "NA"))
            # 选择性增益的配对差
            g_ref = (ref.loc[common, 'Sel_Acc'] - ref.loc[common, 'Base_Acc']).astype(float)
            g_new = (df.loc[common, 'Sel_Acc'] - df.loc[common, 'Base_Acc']).astype(float)
            stg = paired_test(g_ref, g_new)
            row['dΔSel'] = "%.2f" % (stg['mean_diff'] * 100)
            row['dΔSel_p'] = ("<0.001" if (stg['p'] == stg['p'] and stg['p'] < 0.001)
                              else ("%.3f" % stg['p'] if stg['p'] == stg['p'] else "NA"))
            prot_rows.append(row)
        if prot_rows:
            print(pd.DataFrame(prot_rows).to_string(index=False))
        else:
            print("  （没有可比较的其他配置；等消融跑完再看）")

    # ---------------- 4) 失败模式 ----------------
    print("\n【失败模式统计】")
    for name, df in dfs.items():
        cov = df['Coverage'].astype(float)
        issues = []
        if 'Coverage' in df.columns:
            issues.append("Coverage<0.60: %d" % int((cov < 0.60).sum()))
            issues.append("Coverage<0.80: %d" % int((cov < 0.80).sum()))
        if 'Base_Acc' in df.columns:
            ba = df['Base_Acc'].astype(float)
            issues.append("Base<0.55: %d" % int((ba < 0.55).sum()))
            issues.append("Base<0.50: %d" % int((ba < 0.50).sum()))
        if 'Temp_T' in df.columns:
            tt = df['Temp_T'].astype(float)
            issues.append("T 撞下界(<0.06): %d" % int((tt < 0.06).sum()))
        print("  %-22s %s" % (name, " | ".join(issues)))

    out = args.out or os.path.join(args.dir, "analysis_54_summary.csv")
    summary.to_csv(out, index=False)
    print("\n汇总已保存: %s" % out)


if __name__ == "__main__":
    main()
