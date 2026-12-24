#!/usr/bin/env python3
"""
OpenBMI (模型 1) 消融实验自动化评估与驱动脚本 (8 通道核心运动想象版)
数据路径: D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI
输出路径: D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\OpenBMIfinal
统一消融体系 (与 WBCIC 严格正交对齐)：
  - exp00_full_flida:     完整 FLiDA-Net (RVRD + CRLD + Attn KD)
  - exp01_wo_rvrd:        移除虚拟参考黎曼投影与对数欧氏流形损失 (no_rvrd)
  - exp02_wo_crld:        移除教师熵调制的动态温度 (退化为固定温度, no_crld)
  - exp03_wo_margin:      移除真实类正向边际压差门控 (退化为全样本回传, no_margin)
  - exp04_wo_attn:        移除学生端时间注意力及注意力图 KD (no_attn)
  - exp05_bare_student:   移除所有蒸馏损失 (纯 8 通道学生基线, bare_student)
"""

import os
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

import sys
OPENBMI_DIR = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI"
if OPENBMI_DIR not in sys.path:
    sys.path.insert(0, OPENBMI_DIR)

from src.trainers.OpenBMI.teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
from src.trainers.OpenBMI.student_single_binary_openbmi_mix_session_new_backbone import FBCSPLiteNet, AdaptiveMarginKDLoss
from src.trainers.OpenBMI.bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    expand_runs_to_blocks, compute_reference_covariance, apply_alignment, set_seed,
    load_split_4way_from_teacher, TemperatureScaler,
    compute_calibration_metrics,
    DeploymentConformalPredictor,
    compute_covariances, compute_riemann_mean,
    compute_aurc_metrics, compute_risk_at_cov,
    MOTOR_CHANNELS_8
)

# ==========================================
# 物理路径与全局参数 (保持不变)
# ==========================================
DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\OpenBMIfinal"


# ==========================================
# 单个消融实验评估执行流水线
# ==========================================
def run_single_ablation(exp_id, exp_name, flags, device, student_channels=None):
    if student_channels is None:
        student_channels = MOTOR_CHANNELS_8
    n_student_ch = len(student_channels)

    print(f"\n==================================================")
    print(f"🧪 正在运行 OpenBMI 消融实验 [{exp_id}]: {exp_name}")
    print(f"   配置参数 flags: {flags}")
    print(f"   学生导联 ({n_student_ch} 通道): {student_channels}")
    print(f"==================================================")

    out_csv = os.path.join(STUDENT_OUT_DIR, f"{exp_id}_{exp_name}.csv")
    with open(out_csv, mode='w', newline='') as f:
        csv.writer(f).writerow([
            'Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR',
            'AURC', 'E_AURC', 'Risk@Cov0.6', 'Risk@Cov0.8', 'Risk@Cov1.0',
            'Avg_Set_Size', 'ECE_Before', 'ECE_After', 'Temp_T'
        ])

    use_rvrd = not flags.get('no_rvrd', False)
    use_attn = not flags.get('no_attn', False)
    use_crld = not flags.get('no_crld', False)
    use_margin_gate = not flags.get('no_margin', False)
    bare_student = flags.get('bare_student', False)

    ch_indices_stu = get_channel_indices(student_channels)
    subject_list = [f"{i:03d}" for i in range(1, 55)]
    success_cnt = 0

    for subj in subject_list:
        subj_tag = f"S{subj}"
        try:
            X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj)
            if X_all is None:
                continue
        except Exception:
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(split_path) or not os.path.exists(teacher_path):
            continue

        train_blocks, val_blocks, calib_blocks, test_blocks = load_split_4way_from_teacher(split_path)
        block_all = expand_runs_to_blocks(run_all, trials_per_block=8)

        train_mask = np.isin(block_all, train_blocks)
        calib_mask = np.isin(block_all, calib_blocks)
        test_mask = np.isin(block_all, test_blocks)

        if train_mask.sum() == 0 or calib_mask.sum() == 0 or test_mask.sum() == 0:
            continue

        X_train_full = X_all[train_mask].astype(np.float32)
        X_calib_full = X_all[calib_mask].astype(np.float32)
        X_test_full = X_all[test_mask].astype(np.float32)

        X_train_sub_raw = X_train_full[:, ch_indices_stu, :]
        X_calib_sub_raw = X_calib_full[:, ch_indices_stu, :]
        X_test_sub_raw = X_test_full[:, ch_indices_stu, :]

        # 学生局部 8x8 欧氏对齐 (EA)
        R_inv_sqrt_stu = compute_reference_covariance([X_train_sub_raw])
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calib_sub = apply_alignment(X_calib_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        # 加载教师模型
        if not bare_student:
            n_chans = X_train_full.shape[1]
            n_samples = X_train_full.shape[2]
            covs_train = compute_covariances(X_train_full)
            C_ref = compute_riemann_mean(covs_train)

            teacher = RiemannTangentConformerTeacher(
                n_chans=n_chans, input_window_samples=n_samples
            ).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(C_ref)
        else:
            teacher = None

        # 阶段 1：训练过程
        n_train = len(X_train_full)
        train_bs = min(32, n_train)
        drop_last = (n_train > train_bs) and (n_train % train_bs == 1)

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_full),
                torch.tensor(X_train_sub),
                torch.tensor(y_all[train_mask], dtype=torch.long)
            ),
            batch_size=train_bs, shuffle=True, drop_last=drop_last
        )

        student = FBCSPLiteNet(
            in_channels=n_student_ch,
            samples=X_train_sub.shape[2],
            use_rvrd=use_rvrd, use_attn=use_attn
        ).to(device)

        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=1e-6)

        if bare_student:
            criterion_kd = None
        else:
            criterion_kd = AdaptiveMarginKDLoss(
                alpha_ce=0.35, alpha_logit=0.35,
                alpha_riemann=0.20 if use_rvrd else 0.0,
                alpha_feat=0.05,
                alpha_attn=0.05 if use_attn else 0.0,
                base_T=2.0,
                use_crld=use_crld,
                use_margin_gate=use_margin_gate
            )

        student.train()
        for epoch in range(150):
            if criterion_kd is not None and use_attn:
                criterion_kd.alpha_attn = 0.05 * min(1.0, (epoch + 1) / 50.0)

            for x_full, x_sub, y in train_loader:
                x_full, x_sub, y = x_full.to(device), x_sub.to(device), y.to(device)
                optimizer.zero_grad()
                if bare_student:
                    s_logits = student(x_sub)
                    loss = F.cross_entropy(s_logits, y)
                else:
                    with torch.no_grad():
                        t_out = teacher(x_full, return_all=True)
                    s_out = student(x_sub, return_features=True)
                    loss = criterion_kd(s_out, y, t_out)
                loss.backward()
                optimizer.step()
            scheduler.step()

        # 阶段 2：温度校准 (仅需 8 通道输入)
        student.eval()
        calib_loader_stu = DataLoader(
            TensorDataset(torch.tensor(X_calib_sub), torch.tensor(y_all[calib_mask], dtype=torch.long)),
            batch_size=max(8, min(64, len(X_calib_sub))), shuffle=False
        )
        scaler = TemperatureScaler(student)
        best_T = scaler.fit(calib_loader_stu, device)
        best_T = max(best_T, 0.05)

        # 阶段 3：校准期拟合 Conformal 阈值
        calib_y = torch.tensor(y_all[calib_mask], dtype=torch.long)
        s_c_logits_l = []
        with torch.no_grad():
            for x_sub, _ in calib_loader_stu:
                s_c_logits_l.append(student(x_sub.to(device)).cpu())
        s_c_logits = torch.cat(s_c_logits_l)

        conformal = DeploymentConformalPredictor(alpha=0.10, n_classes=2)
        conformal.fit(s_c_logits, calib_y, temperature=best_T)

        # 阶段 4：纯 8 通道测试集推理 (绝对不加载 62 通道教师)
        test_loader_stu = DataLoader(
            TensorDataset(torch.tensor(X_test_sub)),
            batch_size=64, shuffle=False
        )
        s_t_logits_l = []
        with torch.no_grad():
            for (x_sub,) in test_loader_stu:
                s_t_logits_l.append(student(x_sub.to(device)).cpu())
        s_t_logits = torch.cat(s_t_logits_l)
        test_y = torch.tensor(y_all[test_mask], dtype=torch.long)

        m_before = compute_calibration_metrics(s_t_logits, test_y, temperature=1.0)
        m_after = compute_calibration_metrics(s_t_logits, test_y, temperature=best_T)

        preds, abstain_mask, set_sizes = conformal.predict(s_t_logits, temperature=best_T)

        accept_mask = ~abstain_mask.numpy()
        preds_np = preds.numpy()
        y_test_np = test_y.numpy()

        b_acc = accuracy_score(y_test_np, preds_np)
        cov = float(accept_mask.mean())
        if accept_mask.sum() > 0:
            s_acc = accuracy_score(y_test_np[accept_mask], preds_np[accept_mask])
        else:
            s_acc = b_acc
        fcr = (1.0 - s_acc) * cov if cov > 0 else 0.0

        test_probs = F.softmax(s_t_logits.float() / best_T, dim=1).numpy()
        aurc, e_aurc = compute_aurc_metrics(test_probs, preds_np, y_test_np)
        risk_at_06 = compute_risk_at_cov(test_probs, preds_np, y_test_np, target_cov=0.6)
        risk_at_08 = compute_risk_at_cov(test_probs, preds_np, y_test_np, target_cov=0.8)
        risk_at_10 = float(1.0 - b_acc)
        avg_set_size = float(set_sizes.numpy().mean())

        with open(out_csv, mode='a', newline='') as f:
            csv.writer(f).writerow([
                subj, b_acc, cov, s_acc, fcr,
                aurc, e_aurc, risk_at_06, risk_at_08, risk_at_10,
                avg_set_size, m_before['ECE'], m_after['ECE'], best_T
            ])

        success_cnt += 1

    print(f"  ✅ 消融实验 [{exp_id}] 运行完成，已保存至 {out_csv} (有效处理 {success_cnt} 个被试)")
    return out_csv


# ==========================================
# 自动生成消融汇总报告 (CSV & Markdown)
# ==========================================
def generate_ablation_summary(ablation_configs):
    summary_rows = []

    for exp_id, exp_name, _ in ablation_configs:
        csv_file = os.path.join(STUDENT_OUT_DIR, f"{exp_id}_{exp_name}.csv")
        if not os.path.exists(csv_file):
            continue

        df = pd.read_csv(csv_file)
        if len(df) == 0:
            continue

        summary_rows.append({
            'Experiment': f"{exp_id}_{exp_name}",
            'Base_Acc (%)': round(df['Base_Acc'].mean() * 100, 2),
            'Coverage (%)': round(df['Coverage'].mean() * 100, 2),
            'Sel_Acc (%)': round(df['Sel_Acc'].mean() * 100, 2),
            'FCR (%)': round(df['FCR'].mean() * 100, 2),
            'Risk@Cov0.6': round(df['Risk@Cov0.6'].mean(), 4),
            'Risk@Cov0.8': round(df['Risk@Cov0.8'].mean(), 4),
            'AURC': round(df['AURC'].mean(), 4),
            'E_AURC': round(df['E_AURC'].mean(), 4),
            'ECE_After': round(df['ECE_After'].mean(), 4),
            'Avg_Set_Size': round(df['Avg_Set_Size'].mean(), 3),
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_csv = os.path.join(STUDENT_OUT_DIR, "ablation_summary.csv")
    summary_md = os.path.join(STUDENT_OUT_DIR, "ablation_summary.md")

    summary_df.to_csv(summary_csv, index=False)
    summary_df.to_markdown(summary_md, index=False)

    print("\n" + "=" * 80)
    print("🏆 OpenBMI 消融实验全量对比汇总报告")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"汇总文件已分别保存至:\n  - {summary_csv}\n  - {summary_md}")


# ==========================================
# 主入口：顺序运行 6 项正交消融实验
# ==========================================
def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(STUDENT_OUT_DIR, exist_ok=True)

    # 严格与 WBCIC-SHU 对齐的 6 组正交消融实验矩阵
    ablation_experiments = [
        ("exp05", "bare_student", {"bare_student": True}),
        ("exp01", "wo_rvrd", {"no_rvrd": True}),
        ("exp02", "wo_crld", {"no_crld": True}),
        ("exp04", "wo_attn", {"no_attn": True}),
        ("exp00", "full_flida", {}),
        ("exp03", "wo_margin", {"no_margin": True}),

    ]

    print("==================================================")
    print(f"🚀 开始批量执行 OpenBMI (模型 1) 消融实验体系 (共 {len(ablation_experiments)} 组)")
    print(f"   硬件设备: {device}")
    print(f"   学生导联: {MOTOR_CHANNELS_8} (8 通道核心运动想象)")
    print(f"   数据路径: {DATA_ROOT}")
    print(f"   输出路径: {STUDENT_OUT_DIR}")
    print("==================================================")

    for exp_id, exp_name, flags in ablation_experiments:
        run_single_ablation(exp_id, exp_name, flags, device)

    # 自动输出对比报告
    generate_ablation_summary(ablation_experiments)


if __name__ == "__main__":
    main()