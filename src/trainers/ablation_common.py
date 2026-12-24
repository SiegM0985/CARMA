#!/usr/bin/env python3
"""
消融实验驱动脚本 (rev2 通用版) —— 三组实验共用同一份代码。

⚠️ 使用前必须显式指定 --dir，避免原版"改了 A 目录却 import 到 B 目录"的问题：
    cd OpenBMI_2ch   (或 OpenBMI_8ch / WBCIC)
    python ablation_common.py --dir OpenBMI_2ch --student_module student_single_binary_openbmi_mix_session_new_backbone

改动要点：
  1. 去掉硬编码 sys.path 与 `src.trainers.*` 包路径 → 直接在 --dir 内 import；
  2. 教师目录 / 输出目录与主实验分离（教师目录各数据集独立）；
  3. 6 组正交消融矩阵（exp00..exp05）默认全部开启，被试列表可由 --subjects 统一；
  4. 汇总表新增 **被试级 paired 统计**（与 exp00 配对的均值差、95% CI、Wilcoxon p 值）——
     单被试 test 集常只有 30~60 trial，只有 paired 检验才能可靠判别 1 个点量级的差异。
"""

import os
import csv
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import torch

ABLATION_EXPERIMENTS = [
    ("exp00", "full_flida", {}),
    ("exp01", "wo_rvrd", {"no_rvrd": True}),
    ("exp02", "wo_crld", {"no_crld": True}),
    ("exp03", "wo_rsd", {"no_rsd": True}),          # rev2：替换原 wo_margin
    ("exp04", "wo_attn", {"no_attn": True}),
    ("exp05", "bare_student", {"bare_student": True}),
    ("exp06", "wo_crma", {"no_crma": True}),        # rev2 新增：测 CRMA-LEM
]

METRIC_COLS = ['Base_Acc', 'Coverage', 'Sel_Acc', 'FCR', 'AURC_C',
               'E_AURC_C', 'Risk@Cov0.8_C', 'ECE_After', 'Temp_T']


def paired_stats(df_ref, df_exp, col):
    """以 Subject 对齐，返回 (mean_diff, 95%CI 半宽, Wilcoxon p, n)。diff = exp - ref。"""
    a = df_ref.set_index('Subject')[col]
    b = df_exp.set_index('Subject')[col]
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return np.nan, np.nan, np.nan, len(common)
    d = (b.loc[common].astype(float) - a.loc[common].astype(float)).values
    mean_d = float(np.mean(d))
    ci = float(1.96 * np.std(d, ddof=1) / np.sqrt(len(d)))
    try:
        from scipy.stats import wilcoxon
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
    except Exception:
        p = np.nan
    return mean_d, ci, p, len(common)


def generate_summary(configs, out_dir):
    dfs = {}
    for exp_id, exp_name, _ in configs:
        path = os.path.join(out_dir, f"student_evaluation_{exp_id}_{exp_name}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            if len(df):
                dfs[exp_id] = df
    if not dfs:
        print("⚠️ 没有可汇总的 CSV。")
        return

    ref_id = 'exp00' if 'exp00' in dfs else sorted(dfs)[0]
    ref = dfs[ref_id]
    rows = []
    for exp_id in sorted(dfs):
        df = dfs[exp_id]
        row = {'Experiment': exp_id, 'N': len(df),
               'Base_Acc (%)': round(df['Base_Acc'].mean() * 100, 2),
               'Coverage (%)': round(df['Coverage'].mean() * 100, 2),
               'Sel_Acc (%)': round(df['Sel_Acc'].mean() * 100, 2),
               'FCR (%)': round(df['FCR'].mean() * 100, 2),
               'AURC_C': round(df['AURC_C'].mean(), 4),
               'E_AURC_C': round(df['E_AURC_C'].mean(), 4),
               'Risk@Cov0.8_C': round(df['Risk@Cov0.8_C'].mean(), 4),
               'ECE_After': round(df['ECE_After'].mean(), 4),
               'Temp_T': round(df['Temp_T'].mean(), 3)}
        if exp_id != ref_id:
            for col, key in (('Base_Acc', 'dBase'), ('Sel_Acc', 'dSel'),
                             ('Coverage', 'dCov')):
                md, ci, p, n = paired_stats(ref, df, col)
                row[f'{key}(pp)'] = round(md * 100, 2) if md == md else 'NA'
                row[f'{key}CI'] = f"±{ci*100:.2f}" if ci == ci else 'NA'
                row[f'{key}p'] = f"{p:.3f}" if p == p else 'NA'
        rows.append(row)

    summary = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "ablation_summary.csv")
    summary.to_csv(csv_path, index=False)
    try:
        summary.to_markdown(os.path.join(out_dir, "ablation_summary.md"), index=False)
    except Exception as e:
        print(f"   [warn] to_markdown 失败: {e}")

    print("\n" + "=" * 110)
    print(f"🏆 消融汇总（参照组 = {ref_id}；dX(pp) 为被试级配对均值差，单位百分点）")
    print("=" * 110)
    print(summary.to_string(index=False))
    print("=" * 110)
    print(f"已保存: {csv_path}")
    print("判读：|dBase|/|dCov| 是否超出 95% CI、p 是否 < 0.05；"
          "Coverage 应落在名义 90% 附近（mode=coverage）或满足风险目标（mode=risk）。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, required=True,
                        help='代码所在目录（相对或绝对），如 OpenBMI_2ch / OpenBMI_8ch / WBCIC')
    parser.add_argument('--student_module', type=str, default=None,
                        help='学生模块名；缺省按目录名自动推断')
    parser.add_argument('--only', type=str, default=None, help='只跑指定 exp_id')
    parser.add_argument('--subjects', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--teacher_dir', type=str, default=None)
    parser.add_argument('--no_audit', action='store_true')
    args = parser.parse_args()

    work_dir = os.path.abspath(args.dir)
    if not os.path.isdir(work_dir):
        raise SystemExit(f"目录不存在: {work_dir}")
    sys.path.insert(0, work_dir)
    os.chdir(work_dir)          # 保证模块内相对路径与落盘位置一致

    # 自动推断学生模块名
    std_mod = args.student_module
    if std_mod is None:
        if os.path.exists(os.path.join(work_dir, "student_single_binary_new_backbone_wo_EA.py")):
            std_mod = "student_single_binary_new_backbone_wo_EA"
        else:
            std_mod = "student_single_binary_openbmi_mix_session_new_backbone"
    student_mod = importlib.import_module(std_mod)
    print(f"✅ 已从 {work_dir} 导入学生模块: {student_mod.__name__}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = args.out_dir or os.path.join(
        r"D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study",
        os.path.basename(work_dir) + "_rev2")
    teacher_dir = args.teacher_dir or getattr(student_mod, 'TEACHER_CKPT_DIR', None)
    os.makedirs(out_dir, exist_ok=True)

    subjects = ([f"{int(s):03d}" for s in args.subjects.split(',')]
                if args.subjects else None)
    exps = [e for e in ABLATION_EXPERIMENTS if args.only is None or e[0] == args.only]

    print("=" * 100)
    print(f"🚀 消融实验 rev2 | 目录={work_dir} | 组数={len(exps)} | 设备={device}")
    print(f"   教师目录: {teacher_dir}")
    print(f"   输出目录: {out_dir}")
    print("=" * 100)

    for exp_id, exp_name, flags in exps:
        student_mod.run_pipeline(
            ablation_flags=flags, exp_tag=f"{exp_id}_{exp_name}",
            subjects=subjects, epochs=args.epochs, device=device,
            out_dir=out_dir, teacher_dir=teacher_dir, audit=not args.no_audit)

    generate_summary(exps, out_dir)


if __name__ == "__main__":
    main()
