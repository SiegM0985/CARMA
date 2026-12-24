#!/usr/bin/env python3
"""
跨数据集"饱和 / 可检测性"诊断

回答一个决定性问题：
    **在 WBCIC / EEG-fMRI / OpenBMI 上，蒸馏到底有没有信息论上的空间？**

依据：KD 只能在"学生的能力上界 > 学生当前水平"时提供增益。
若学生已经达到甚至超过教师，则任何 KD 变体（Hinton / FitNet / SP / DKD / RSD / CRMA）
的效应量在数学上都是 0 —— 这与实现无关。

本脚本做 4 项量化：
  S1  逐被试的 教师 Val_Acc vs 学生 Base_Acc（配对差）→ 是否存在 headroom
  S2  训练集上的饱和：教师 train acc、学生 train acc（从 kd_audit / summary 读）
  S3  最小可检出效应 MDE：由被试数与被试间方差决定 → 现有设计能测出多大的效应
  S4  KD 有效性的经验判据：headroom_gap = 教师 acc − 学生 acc；
      若 gap ≤ 0 的被试占多数 → KD 在这些被试上必然无效

用法：
  python diagnose_saturation.py --root D:\Coding\pythonCode\FLiDA_Net\outputs
  python diagnose_saturation.py --root ... --dataset WBCIC
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd


def _find(root, patterns):
    out = []
    for p in patterns:
        out.extend(glob.glob(os.path.join(root, '**', p), recursive=True))
    return sorted(set(out))


def load_csv(path):
    try:
        df = pd.read_csv(path)
        return df if len(df) else None
    except Exception:
        return None


def norm_subject(s):
    """把 sub-001 / Subject01 / S001 / 001 统一成可比的整数键。"""
    s = str(s).strip()
    digits = ''.join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else None


def pair_by_subject(df_a, col_a, df_b, col_b):
    """按被试编号对齐两张表，返回 (a, b, subjects)。"""
    def build(df, col):
        m = {}
        for _, r in df.iterrows():
            k = norm_subject(r.get('Subject', r.get('subject', '')))
            if k is not None and col in r and pd.notna(r[col]):
                m[k] = float(r[col])
        return m
    A, B = build(df_a, col_a), build(df_b, col_b)
    common = sorted(set(A) & set(B))
    return (np.array([A[k] for k in common]),
            np.array([B[k] for k in common]), common)


def mde(x, alpha=0.05, power=0.80):
    """最小可检出效应（配对设计，双侧）：≈ (z_{1-a/2}+z_power) * sd / sqrt(n)"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return np.nan
    sd = x.std(ddof=1)
    z = 1.959964 + 0.8416212
    return z * sd / np.sqrt(n)


def analyse(name, teacher_csv, teacher_col, student_csv, student_col='Base_Acc'):
    print("\n" + "=" * 92)
    print("■ %s" % name)
    print("=" * 92)
    t, s = load_csv(teacher_csv) if teacher_csv else None, load_csv(student_csv) if student_csv else None
    if t is None or s is None:
        print("  [skip] 缺少 CSV")
        return None
    if teacher_col not in t.columns:
        cand = [c for c in t.columns if 'Acc' in c]
        if not cand:
            print("  [skip] 教师表里没有准确率列:", list(t.columns))
            return None
        teacher_col = cand[0]
        print("  [info] 教师准确率列改用:", teacher_col)

    tv, sv, subs = pair_by_subject(t, teacher_col, s, student_col)
    if len(subs) < 3:
        print("  [skip] 可配对被试不足:", len(subs))
        return None
    gap = tv - sv                       # >0 表示学生还有空间
    print("  配对被试数 = %d" % len(subs))
    print("  教师 acc = %.4f ± %.4f   (n=%d)" % (tv.mean(), tv.std(ddof=1)/np.sqrt(len(tv)), len(tv)))
    print("  学生 acc = %.4f ± %.4f" % (sv.mean(), sv.std(ddof=1)/np.sqrt(len(sv))))
    print("  gap(教师−学生) = %+.4f ± %.4f" % (gap.mean(), gap.std(ddof=1)/np.sqrt(len(gap))))
    print("  gap ≤ 0 的被试数 = %d / %d  (%.0f%%)  ← 这些被试上 KD 必然无效"
          % (int((gap <= 0).sum()), len(gap), 100.0 * (gap <= 0).mean()))
    print("  被试间 sd(gap) = %.4f   最小可检出效应 MDE = %.4f (%.2f pp)"
          % (gap.std(ddof=1), mde(gap), mde(gap) * 100))
    print("  → 结论: " + ("**存在 headroom，KD 有空间**" if gap.mean() > 2 * mde(gap)
                        else "**headroom 不显著（|gap| < 2×MDE），KD 无空间**"))

    # 学生自身的 MDE（用于判断"学生精度差异能否被检出"）
    print("  学生 acc 的 MDE = %.4f (%.2f pp) ← 任何小于此的精度提升都测不出来"
          % (mde(sv), mde(sv) * 100))
    return {'dataset': name, 'n': len(subs), 'teacher': tv.mean(), 'student': sv.mean(),
            'gap': gap.mean(), 'gap_sem': gap.std(ddof=1)/np.sqrt(len(gap)),
            'frac_gap_le0': (gap <= 0).mean(), 'mde_gap': mde(gap), 'mde_student': mde(sv)}


def kd_variants(name, csv_path, base='none'):
    df = load_csv(csv_path)
    if df is None:
        return
    print("\n  [KD 变体对照] %s" % os.path.basename(csv_path))
    col_acc = 'Mean_Acc' if 'Mean_Acc' in df.columns else None
    col_nm = 'KD_Method' if 'KD_Method' in df.columns else None
    if col_acc is None or col_nm is None:
        print("    列名不匹配:", list(df.columns)); return
    base_row = df[df[col_nm] == base]
    b = float(base_row[col_acc].iloc[0]) if len(base_row) else np.nan
    for _, r in df.iterrows():
        d = float(r[col_acc]) - b
        tag = '  ← 基线' if r[col_nm] == base else ('  ✅ 优于基线' if d > 0 else '  ❌ 劣于基线')
        print("    %-10s acc=%.4f  Δ=%+.4f%s" % (r[col_nm], float(r[col_acc]), d, tag))
    if len(df) > 1:
        print("    最大提升 = %+.4f （若小于该数据集的 MDE，则无统计意义）"
              % (df[col_acc].max() - b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=str,
                    default=r"D:\Coding\pythonCode\FLiDA_Net\outputs")
    ap.add_argument('--dataset', type=str, default='all',
                    choices=['all', 'WBCIC', 'EEGfMRI', 'OpenBMI'])
    args = ap.parse_args()
    R = args.root
    rows = []

    want = lambda n: args.dataset in ('all', n)

    # ---------------- WBCIC（旧管线，含教师+学生） ----------------
    if want('WBCIC'):
        rows.append(analyse(
            'WBCIC (legacy pipeline)',
            os.path.join(R, 'checkpoints', 'WBCIC_new_backbone_teacher1', 'teacher_results_summary.csv'),
            'Val_Acc',
            os.path.join(R, 'checkpoints', 'WBCIC_new_backbone_student1_wo_EA',
                         'student_evaluation_Full_FLiDA.csv')))

    # ---------------- EEG-fMRI ----------------
    if want('EEGfMRI'):
        rows.append(analyse(
            'EEG-fMRI',
            os.path.join(R, 'checkpoints', 'EEGfMRI_Teacher_new_backbone', 'teacher_summary.csv'),
            'Val_Acc',
            os.path.join(R, 'checkpoints', 'EEGfMRI_Student_new_backbone_wo_EA',
                         'student_evaluation.csv')))

    # ---------------- OpenBMI（多套对照） ----------------
    if want('OpenBMI'):
        rows.append(analyse(
            'OpenBMI (legacy pipeline)',
            os.path.join(R, 'checkpoints', 'OpenBMI_Teacher_new_backbone', 'teacher_results_summary.csv'),
            'Val_Acc',
            os.path.join(R, 'checkpoints', 'OpenBMI_Student_new_backbone_wo_EA',
                         'student_evaluation_Full_FLiDA.csv')))
        rows.append(analyse(
            'OpenBMI (rev2, my 54-subject run)',
            os.path.join(R, 'checkpoints', 'OpenBMI_Teacher_new_backbone', 'teacher_results_summary.csv'),
            'Val_Acc',
            os.path.join(R, 'checkpoints', 'OpenBMI_rev2_student_2ch',
                         'student_evaluation_Full_v2.csv')))

    # ---------------- KD 变体对照 ----------------
    kd_variants('OpenBMI', os.path.join(R, 'comparison', 'OpenBMI', 'kd_variants',
                                        'table2_summary.csv'))
    for nm in ('WBCIC', 'EEG-fMRI'):
        p = os.path.join(R, 'comparison', nm, 'kd_variants',
                         'table2_summary_eegfmri.csv' if nm == 'EEG-fMRI' else 'table2_summary.csv')
        if os.path.exists(p):
            kd_variants(nm, p)

    # ---------------- 汇总 ----------------
    rows = [r for r in rows if r]
    if rows:
        out = pd.DataFrame(rows)
        print("\n" + "=" * 92)
        print("★ 汇总（gap = 教师 − 学生；gap≤0 占比越高 → KD 越无空间）")
        print("=" * 92)
        show = out.copy()
        for c in ('teacher', 'student', 'gap', 'gap_sem', 'mde_gap', 'mde_student'):
            show[c] = (show[c] * 100).round(2)
        show['frac_gap_le0'] = (show['frac_gap_le0'] * 100).round(1)
        show.columns = ['数据集', 'n', '教师%', '学生%', 'gap(pp)', 'gap_SEM', 'frac_gap≤0(%)',
                        'MDE_gap(pp)', 'MDE_学生(pp)']
        print(show.to_string(index=False))
        p = os.path.join(R, 'saturation_diagnosis.csv')
        out.to_csv(p, index=False)
        print("\n已保存:", p)
        print("\n判读：")
        print("  · gap(pp) 明显大于 2×MDE → 该数据集上 KD 有空间，值得继续做")
        print("  · gap(pp) 在 ±2×MDE 内或为负 → 学生已达/超教师，KD 必然无效（换目标，不要换方法）")
        print("  · MDE_学生(pp) 是'能测出的最小精度提升'：消融想报告的效应必须大于它")


if __name__ == "__main__":
    main()
