#!/usr/bin/env python3
"""
run_sota_wbcic.py

对比实验 Table 2：不同知识蒸馏策略的性能对比（WBCIC-SHU 版本）
- 策略：none, hinton, fitnet, sp, dkd, ours
- 每个被试单独训练，共享相同的教师模型、数据划分、欧氏对齐
- 输出：每个策略的逐被试准确率CSV，以及汇总统计表

完全迁移自 OpenBMI 版 run_sota.py
"""

import os
import csv
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score
import sys
OPENBMI_DIR = r"/src/trainers/WBCIC"
if OPENBMI_DIR not in sys.path:
    sys.path.insert(0, OPENBMI_DIR)

# ========== 导入 WBCIC 专用工具 ==========
from src.trainers.WBCIC.wbcic_utils_new_backbone import (
    load_subject_data,
    map_labels_to_binary,
    get_channel_indices,
    compute_reference_covariance,
    apply_alignment,
    set_seed,
    load_train_val_split_from_teacher,
    TemperatureScaler,
    WBCIC_CHANNEL_NAMES_58,
)

# ========== 导入教师和学生模型 ==========
from src.trainers.WBCIC.teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
from src.trainers.WBCIC.student_single_binary_new_backbone_wo_EA import FBCSPLiteNet, RobustKDLoss

# ========== 固定路径 ==========
DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\WBCIC\kd_variants"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEACHER_FEAT_DIM = 384
STUDENT_CHANNELS = ['C3', 'C4']
CH_INDICES = get_channel_indices(STUDENT_CHANNELS)   # 从 WBCIC_CHANNEL_NAMES_58 中获取索引

# ========== 定义各蒸馏损失函数（与原脚本一致，无需修改）==========

def hinton_kd_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.5):
    ce = F.cross_entropy(s_logits, labels)
    kl = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction='batchmean'
    ) * (T ** 2)
    return (1 - alpha) * ce + alpha * kl

def fitnet_loss(s_logits, s_feats, labels, t_logits, t_feats, alpha=0.5):
    ce = F.cross_entropy(s_logits, labels)
    mse = F.mse_loss(s_feats, t_feats)
    return (1 - alpha) * ce + alpha * mse

def sp_loss(s_logits, s_feats, labels, t_logits, t_feats, alpha=0.5):
    ce = F.cross_entropy(s_logits, labels)
    # 批次内样本 Gram 矩阵
    s_gram = torch.mm(s_feats, s_feats.t())
    t_gram = torch.mm(t_feats, t_feats.t())
    # 归一化（避免数值过大）
    s_gram = F.normalize(s_gram, p=2, dim=1)
    t_gram = F.normalize(t_gram, p=2, dim=1)
    mse = F.mse_loss(s_gram, t_gram)
    return (1 - alpha) * ce + alpha * mse

def dkd_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.5, beta=0.5):
    """
    Decoupled Knowledge Distillation (CVPR 2022)
    将 KL 散度分解为目标类与非目标类
    """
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

# ========== 单个被试的训练与评估函数 ==========

def train_and_eval_subject(subj_id, kd_type):
    """
    训练一个被试的学生模型（给定KD策略），返回测试集准确率（温度校准后）
    subj_id: 字符串，如 '001'
    """
    set_seed(42)
    subj_tag = f"sub-{subj_id}"

    # 1. 加载数据
    X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj_id)
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)
    train_mask = np.isin(run_all, train_blocks)
    val_mask = np.isin(run_all, val_blocks)
    if val_mask.sum() < 4 or train_mask.sum() == 0:
        return None

    # 将 val 一分为二：校准集 & 测试集（与学生脚本一致）
    val_indices = np.where(val_mask)[0]
    np.random.seed(42)          # 固定随机顺序，与教师划分保持一致
    np.random.shuffle(val_indices)
    mid = len(val_indices) // 2
    calib_mask = np.zeros_like(run_all, dtype=bool)
    calib_mask[val_indices[:mid]] = True
    test_mask = np.zeros_like(run_all, dtype=bool)
    test_mask[val_indices[mid:]] = True

    # 2. 欧氏对齐 (EA) —— 所有方法共享同一参照
    try:
        R_inv = compute_reference_covariance([X_all[train_mask]])
        X_train = apply_alignment(X_all[train_mask], R_inv).astype(np.float32)
        X_calib = apply_alignment(X_all[calib_mask], R_inv).astype(np.float32)
        X_test  = apply_alignment(X_all[test_mask],  R_inv).astype(np.float32)
    except Exception:
        return None

    # 3. 加载教师模型（58通道）
    teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
    if not os.path.exists(teacher_path):
        return None
    teacher = RiemannEEGConformerTeacher(n_chans=58).to(DEVICE)
    teacher.load_state_dict(torch.load(teacher_path, map_location=DEVICE))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # 4. 学生模型（2通道 C3/C4）
    student = FBCSPLiteNet(in_channels=2, samples=X_train.shape[2]).to(DEVICE)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)

    # 5. 构造 DataLoader（教师全通道，学生子通道）
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train),
            torch.tensor(X_train[:, CH_INDICES, :]),
            torch.tensor(y_all[train_mask], dtype=torch.long)
        ),
        batch_size=min(32, len(X_train)),
        shuffle=True
    )

    # 6. 选择损失函数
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
        criterion = RobustKDLoss()   # 你的完整损失（含门控+余弦特征）
    else:
        raise ValueError(f"Unknown kd_type: {kd_type}")

    # 7. 训练 100 epoch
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
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"  {subj_tag} {kd_type} Epoch {epoch+1}/100 Loss: {epoch_loss/len(train_loader):.4f}")

    # 8. 温度校准（只对分类器输出）
    student.eval()
    X_calib_sub = torch.tensor(X_calib[:, CH_INDICES, :]).to(DEVICE)
    y_calib_tensor = torch.tensor(y_all[calib_mask], dtype=torch.long)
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

    # 9. 测试（无拒判，覆盖率100%）
    X_test_sub = torch.tensor(X_test[:, CH_INDICES, :]).to(DEVICE)
    y_test_tensor = torch.tensor(y_all[test_mask], dtype=torch.long)
    with torch.no_grad():
        logits = student(X_test_sub)
        probs = F.softmax(logits.float() / max(best_T, 0.05), dim=1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
        y_true = y_test_tensor.numpy()
        acc = accuracy_score(y_true, preds)
    return acc

# ========== 主循环 ==========

def main():
    # 对比的策略列表（可根据需要增删，但至少保留 none 和 ours）
    kd_list = ['none', 'hinton', 'fitnet', 'sp', 'dkd', 'ours']
    all_results = {k: [] for k in kd_list}

    # WBCIC 被试编号：001 ~ 054
    subject_ids = [f"{i:03d}" for i in range(1, 55)]

    for kd in kd_list:
        print(f"\n===== Running KD: {kd} =====")
        for subj in subject_ids:
            acc = train_and_eval_subject(subj, kd)
            if acc is not None:
                all_results[kd].append(acc)
                print(f"  {kd} {subj} Acc: {acc*100:.2f}%")
            else:
                print(f"  {kd} {subj} Failed")
        # 保存该策略的逐被试结果
        out_csv = os.path.join(OUT_DIR, f"{kd}_results.csv")
        with open(out_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Subject', 'Accuracy'])
            for i, subj in enumerate(subject_ids[:len(all_results[kd])], start=0):
                writer.writerow([subj, all_results[kd][i]])
        # 打印汇总
        arr = all_results[kd]
        if arr:
            print(f"  {kd} Avg: {np.mean(arr)*100:.2f}% ± {np.std(arr)*100:.2f}% (N={len(arr)})")

    # 生成汇总表（Table 2 的数据源）
    summary_path = os.path.join(OUT_DIR, "table2_summary.csv")
    with open(summary_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['KD_Method', 'Mean_Acc', 'Std_Acc', 'Num_Subjects'])
        for kd in kd_list:
            arr = all_results[kd]
            if arr:
                writer.writerow([kd, np.mean(arr), np.std(arr), len(arr)])
            else:
                writer.writerow([kd, 0.0, 0.0, 0])
    print(f"\n✅ Summary table saved to {summary_path}")

if __name__ == "__main__":
    main()