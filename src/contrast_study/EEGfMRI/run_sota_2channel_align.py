#!/usr/bin/env python3
"""
对比实验 Table 2：不同知识蒸馏策略的性能对比 (EEG-fMRI 数据集迁移版)
- 策略：none, hinton, fitnet, sp, dkd, ours
- 每个被试单独训练，共享相同的教师模型、数据划分
- 对齐方式：学生输入采用双通道（C3/C4）独立欧氏对齐（EA），教师仍使用全通道EA
- 输出：每个策略的逐被试准确率CSV，以及汇总统计表
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

# 将项目根目录加入路径
sys.path.append(r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEGfMRI")

# ==================== EEG-fMRI 工具导入 ====================
from src.trainers.EEGfMRI.eegfmri_utils_new_backbone import (
    load_subject_data,
    map_labels_to_binary,
    get_channel_indices,
    compute_reference_covariance,
    apply_alignment,
    set_seed,
    load_train_val_split_from_teacher,
    TemperatureScaler
)
from src.trainers.EEGfMRI.teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher
from src.trainers.EEGfMRI.student_eeg_fmri_new_backbone_wo_EA import FBCSPLiteNet, RobustKDLoss

# ==================== 路径配置 (EEG-fMRI) ====================
DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\EEG-fMRI\kd_variants"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEACHER_FEAT_DIM = 384
STUDENT_CHANNELS = ['C3', 'C4']

# ==================== 各蒸馏损失函数定义 ====================

def hinton_kd_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.5):
    """Hinton's Knowledge Distillation (NIPS 2014)"""
    ce = F.cross_entropy(s_logits, labels)
    kl = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction='batchmean'
    ) * (T ** 2)
    return (1 - alpha) * ce + alpha * kl


def fitnet_loss(s_logits, s_feats, labels, t_logits, t_feats, alpha=0.5):
    """FitNet: Hints for Thin Deep Nets (ICLR 2015)"""
    ce = F.cross_entropy(s_logits, labels)
    mse = F.mse_loss(s_feats, t_feats)
    return (1 - alpha) * ce + alpha * mse


def sp_loss(s_logits, s_feats, labels, t_logits, t_feats, alpha=0.5):
    """Similarity-Preserving Knowledge Distillation (ICCV 2019)"""
    ce = F.cross_entropy(s_logits, labels)
    # 批次内样本 Gram 矩阵 (相似性保持)
    s_gram = torch.mm(s_feats, s_feats.t())
    t_gram = torch.mm(t_feats, t_feats.t())
    # L2 归一化
    s_gram = F.normalize(s_gram, p=2, dim=1)
    t_gram = F.normalize(t_gram, p=2, dim=1)
    mse = F.mse_loss(s_gram, t_gram)
    return (1 - alpha) * ce + alpha * mse


def dkd_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.5, beta=0.5):
    """Decoupled Knowledge Distillation (CVPR 2022)"""
    ce = F.cross_entropy(s_logits, labels)
    with torch.no_grad():
        t_probs = F.softmax(t_logits / T, dim=1)
        t_target = t_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        # 非目标类概率（归一化）
        t_non = t_probs.clone()
        t_non.scatter_(1, labels.unsqueeze(1), 0)
        t_non = t_non / t_non.sum(dim=1, keepdim=True).clamp(min=1e-8)

    s_probs = F.softmax(s_logits / T, dim=1)
    s_target = s_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    s_non = s_probs.clone()
    s_non.scatter_(1, labels.unsqueeze(1), 0)
    s_non = s_non / s_non.sum(dim=1, keepdim=True).clamp(min=1e-8)

    kl_target = F.kl_div(
        torch.log(s_target + 1e-8),
        t_target,
        reduction='batchmean'
    ) * (T ** 2)
    kl_non = F.kl_div(
        torch.log(s_non + 1e-8),
        t_non,
        reduction='batchmean'
    ) * (T ** 2)
    return (1 - alpha - beta) * ce + alpha * kl_target + beta * kl_non


# ==================== 单被试训练与评估 ====================

def train_and_eval_subject(subj_id, kd_type):
    """
    训练一个被试的学生模型（给定KD策略），返回测试集准确率（温度校准后，100%覆盖率）
    subj_id: 字符串，如 "01", "02", ..., "17"
    kd_type: 'none' | 'hinton' | 'fitnet' | 'sp' | 'dkd' | 'ours'
    """
    set_seed(42)
    subj_tag = f"Subject{subj_id}"

    # ---------- 1. 加载数据 ----------
    X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj_id)
    if X_all is None:
        print(f"  ⚠️ {subj_tag} 数据加载失败")
        return None
    y_all = map_labels_to_binary(y_all)

    # ---------- 2. 加载 block 划分（与教师一致） ----------
    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        print(f"  ⚠️ {subj_tag} split 文件不存在")
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)

    train_mask = np.isin(block_all, train_blocks)
    val_mask = np.isin(block_all, val_blocks)

    if val_mask.sum() < 4 or train_mask.sum() == 0:
        print(f"  ⚠️ {subj_tag} 样本不足 (train={train_mask.sum()}, val={val_mask.sum()})")
        return None

    # 将 val 一分为二：校准集 (前一半) & 测试集 (后一半)
    val_indices = np.where(val_mask)[0]
    np.random.seed(42)
    np.random.shuffle(val_indices)
    mid = len(val_indices) // 2
    calib_mask = np.zeros_like(block_all, dtype=bool)
    calib_mask[val_indices[:mid]] = True
    test_mask = np.zeros_like(block_all, dtype=bool)
    test_mask[val_indices[mid:]] = True

    # ---------- 提前获取 C3/C4 通道索引 ----------
    try:
        ch_idx = get_channel_indices(STUDENT_CHANNELS, ch_names)
    except Exception as e:
        print(f"  ⚠️ {subj_tag} 通道 {STUDENT_CHANNELS} 不存在: {e}")
        return None

    # ---------- 3. 全通道欧氏对齐 (EA) 用于教师模型 ----------
    try:
        R_inv_full = compute_reference_covariance([X_all[train_mask]])
        X_train_full = apply_alignment(X_all[train_mask], R_inv_full).astype(np.float32)
        X_calib_full = apply_alignment(X_all[calib_mask], R_inv_full).astype(np.float32)
        X_test_full  = apply_alignment(X_all[test_mask],  R_inv_full).astype(np.float32)
    except Exception as e:
        print(f"  ⚠️ {subj_tag} 全通道 EA 失败: {e}")
        return None

    # ---------- 4. 双通道独立欧氏对齐 (EA) 用于学生模型 ----------
    try:
        # 提取原始（未对齐）双通道数据
        X_train_2ch_raw = X_all[train_mask][:, ch_idx, :]
        X_calib_2ch_raw = X_all[calib_mask][:, ch_idx, :]
        X_test_2ch_raw  = X_all[test_mask][:, ch_idx, :]

        # 基于训练集双通道计算参考协方差
        R_inv_2ch = compute_reference_covariance([X_train_2ch_raw])

        # 应用对齐
        X_train_2ch = apply_alignment(X_train_2ch_raw, R_inv_2ch).astype(np.float32)
        X_calib_2ch = apply_alignment(X_calib_2ch_raw, R_inv_2ch).astype(np.float32)
        X_test_2ch  = apply_alignment(X_test_2ch_raw,  R_inv_2ch).astype(np.float32)
    except Exception as e:
        print(f"  ⚠️ {subj_tag} 双通道 EA 失败: {e}")
        return None

    # ---------- 5. 加载教师模型 ----------
    teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
    if not os.path.exists(teacher_path):
        print(f"  ⚠️ {subj_tag} 教师权重不存在")
        return None

    try:
        teacher = RiemannTangentConformerTeacher(
            n_chans=X_train_full.shape[1],
            input_window_samples=X_train_full.shape[2]
        ).to(DEVICE)
        teacher.load_state_dict(torch.load(teacher_path, map_location=DEVICE))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
    except Exception as e:
        print(f"  ⚠️ {subj_tag} 教师加载失败: {e}")
        return None

    # ---------- 6. 初始化学生模型 ----------
    student = FBCSPLiteNet(
        in_channels=2,
        num_classes=2,
        samples=X_train_2ch.shape[2]
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)

    # ---------- 7. 构造 DataLoader (学生使用双通道EA后的数据) ----------
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_full),          # 教师输入（全通道）
            torch.tensor(X_train_2ch),           # 学生输入（双通道EA）
            torch.tensor(y_all[train_mask], dtype=torch.long)
        ),
        batch_size=min(32, len(X_train_full)),
        shuffle=True
    )

    # ---------- 8. 选择损失函数 ----------
    if kd_type == 'none':
        def criterion(s_logits, s_feats, labels, t_logits, t_feats):
            return F.cross_entropy(s_logits, labels)
    elif kd_type == 'hinton':
        criterion = hinton_kd_loss
    elif kd_type == 'fitnet':
        criterion = fitnet_loss
    elif kd_type == 'sp':
        criterion = sp_loss
    elif kd_type == 'dkd':
        criterion = dkd_loss
    elif kd_type == 'ours':
        criterion = RobustKDLoss()   # 自带门控 + 余弦特征对齐
    else:
        raise ValueError(f"未知的 KD 策略: {kd_type}")

    # ---------- 9. 训练 100 epoch ----------
    student.train()
    for epoch in range(100):
        epoch_loss = 0.0
        for x_full, x_sub, y in train_loader:
            x_full, x_sub, y = x_full.to(DEVICE), x_sub.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()

            with torch.no_grad():
                t_out = teacher(x_full, return_all=True)
                t_feats = torch.cat([t_out['eeg_feature_map'], t_out['riemann_embedding']], dim=1)
                t_logits = t_out['logits']

            s_out = student(x_sub, return_features=True)
            loss = criterion(s_out['logits'], s_out['features'], y, t_logits, t_feats)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 20 == 0:
            print(f"    {subj_tag} {kd_type} Epoch {epoch+1}/100 Loss: {epoch_loss/len(train_loader):.4f}")

    # ---------- 10. 温度校准 (使用双通道EA后的校准集) ----------
    student.eval()
    X_calib_sub = torch.tensor(X_calib_2ch).to(DEVICE)
    y_calib_tensor = torch.tensor(y_all[calib_mask], dtype=torch.long)

    if len(X_calib_sub) > 2:
        try:
            scaler = TemperatureScaler(student)
            calib_loader = DataLoader(
                TensorDataset(X_calib_sub, y_calib_tensor),
                batch_size=min(64, len(X_calib_sub)),
                shuffle=False
            )
            best_T = scaler.fit(calib_loader, DEVICE)
            best_T = min(best_T, 2.5) if best_T > 0 else 1.0
        except Exception:
            best_T = 1.0
    else:
        best_T = 1.0

    # ---------- 11. 测试评估 (100% 覆盖率，无拒判，使用双通道EA后的测试集) ----------
    X_test_sub = torch.tensor(X_test_2ch).to(DEVICE)
    y_test_tensor = torch.tensor(y_all[test_mask], dtype=torch.long)

    with torch.no_grad():
        logits = student(X_test_sub)
        probs = F.softmax(logits.float() / max(best_T, 0.05), dim=1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        y_true = y_test_tensor.numpy()
        acc = accuracy_score(y_true, preds)

    # 清理显存
    del teacher, student
    torch.cuda.empty_cache()

    return acc


# ==================== 主循环 ====================

def main():
    kd_list = ['none', 'hinton', 'fitnet', 'sp', 'dkd']  # 基础对比
    # kd_list = ['none', 'hinton', 'fitnet', 'sp', 'dkd', 'ours']  # 完整对比（含自己）

    all_results = {k: [] for k in kd_list}

    print("=" * 70)
    print("🚀 Table 2: 知识蒸馏策略对比 (EEG-fMRI) - 双通道独立EA")
    print(f"   数据集: EEG-fMRI (17 被试)")
    print(f"   设备: {DEVICE}")
    print(f"   输出目录: {OUT_DIR}")
    print("=" * 70)

    for kd in kd_list:
        print(f"\n{'='*20} Running KD: {kd} {'='*20}")
        for subj_idx in range(1, 18):
            subj_id = f"{subj_idx:02d}"
            acc = train_and_eval_subject(subj_id, kd)
            if acc is not None:
                all_results[kd].append(acc)
                print(f"  [{subj_id}] {kd} Acc: {acc*100:.2f}%")
            else:
                print(f"  [{subj_id}] {kd} ❌ 跳过")

        # 保存该策略的逐被试结果
        out_csv = os.path.join(OUT_DIR, f"{kd}_results_eegfmri.csv")
        with open(out_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Subject', 'Accuracy'])
            for i, a in enumerate(all_results[kd], start=1):
                writer.writerow([f"Subject{i:02d}", a])

        # 打印汇总
        arr = all_results[kd]
        if arr:
            print(f"  📊 {kd} Avg: {np.mean(arr)*100:.2f}% ± {np.std(arr)*100:.2f}% (N={len(arr)})")

    # ---------- 生成汇总表 (Table 2) ----------
    summary_path = os.path.join(OUT_DIR, "table2_summary_eegfmri.csv")
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['KD_Method', 'Mean_Acc', 'Std_Acc', 'Num_Subjects'])
        for kd in kd_list:
            arr = all_results[kd]
            if arr:
                writer.writerow([kd, np.mean(arr), np.std(arr), len(arr)])
            else:
                writer.writerow([kd, 0.0, 0.0, 0])

    print("\n" + "=" * 70)
    print(f"✅ Table 2 汇总表已保存至: {summary_path}")
    print("=" * 70)

    # 打印最终汇总结果
    print("\n📊 最终汇总 (均值 ± 标准差):")
    for kd in kd_list:
        arr = all_results[kd]
        if arr:
            print(f"  {kd:10s}: {np.mean(arr)*100:.2f}% ± {np.std(arr)*100:.2f}% (N={len(arr)})")


if __name__ == "__main__":
    main()