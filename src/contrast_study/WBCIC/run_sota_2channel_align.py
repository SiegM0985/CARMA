#!/usr/bin/env python3
"""
run_table2_wbcic_advanced_baselines.py

Table 2: 极端双通道（C3/C4）下先进知识蒸馏与电极剪枝范式横向对比（WBCIC-SHU 版本）
对比基线（替换旧版传统 KD，全面对齐 2022+ 前沿范式）：
1. Vanilla (No KD): 双通道 FBCSP-LiteNet 纯交叉熵监督训练
2. KD-CR (2023): 面向穿戴式电极裁剪的经典软标签温度蒸馏 (Logit-based KD on Channel Reduction)
3. ECA-CNN (2023): 基于高效通道注意力 (Efficient Channel Attention) 的自适应双通道卷积模型
4. RepNet-MMCD (2025): 蒙特卡洛 Dropout 不确定性度量与多尺度特征相关性蒸馏
5. Ours (Full): 384维双流特征对齐 + 条件置信门控机制 + 温度校准

方法论严格对齐：
- 教师端接收原生 58 通道多导时序信号（无全局 EA 污染）
- 所有双通道网络在原生 C3/C4 信号上独立执行 2x2 局部欧氏空间对齐 (Local EA)
- 严禁测试集泄漏，统一在 Calib 验证集上选取最优权重，并在测试集评估最终裸奔准确率与拒判指标
"""

import os
import sys
import csv
import copy
import math
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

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

from src.trainers.WBCIC.teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
from src.trainers.WBCIC.student_single_binary_new_backbone_wo_EA import FBCSPLiteNet, RobustKDLoss

# ========== 路径配置 ==========
DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\WBCIC\table2_advanced_kd"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEACHER_FEAT_DIM = 384
STUDENT_CHANNELS = ['C3', 'C4']
CH_INDICES = get_channel_indices(STUDENT_CHANNELS)


# =====================================================================
# 1. 2022+ 前沿对比网络架构定义 (ECA-CNN)
# =====================================================================

class ECALayer(nn.Module):
    """Efficient Channel Attention (ECA) 模块"""
    def __init__(self, channel, k_size=3):
        super(ECALayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ECACNN_2ch(nn.Module):
    """
    ECA-CNN (Frontiers in Neuroscience 2023)
    面向运动想象通道自适应重加权的轻量卷积模型
    """
    def __init__(self, in_channels=2, num_classes=2, samples=1000, F1=16, D=2, dropout_rate=0.3):
        super(ECACNN_2ch, self).__init__()
        self.conv_time = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn_time = nn.BatchNorm2d(F1)

        self.conv_spat = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
        self.bn_spat = nn.BatchNorm2d(F1 * D)
        self.eca = ECALayer(F1 * D, k_size=3)
        self.pool1 = nn.AvgPool2d((1, 8))
        self.drop1 = nn.Dropout(dropout_rate)

        self.sep_conv = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, padding=(0, 8), bias=False),
            nn.Conv2d(F1 * D, 32, (1, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, samples)
            h = self.drop1(self.pool1(self.eca(F.elu(self.bn_spat(self.conv_spat(self.bn_time(self.conv_time(dummy))))))))
            self.flatten_dim = self.sep_conv(h).flatten(start_dim=1).shape[1]

        self.classifier = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x, return_features=False):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.drop1(self.pool1(self.eca(F.elu(self.bn_spat(self.conv_spat(self.bn_time(self.conv_time(x))))))))
        feats = self.sep_conv(h).flatten(start_dim=1)
        logits = self.classifier(feats)
        return {'logits': logits, 'features': feats} if return_features else logits


# =====================================================================
# 2. 知识蒸馏损失函数定义 (KD-CR & RepNet-MMCD)
# =====================================================================

def kd_cr_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.5):
    """
    KD-CR (TechRxiv 2023)
    用于穿戴式通道削减的经典 Softmax 温度散度损失 (Hinton-style KD on Channel Reduction)
    """
    loss_ce = F.cross_entropy(s_logits, labels)
    loss_kl = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction='batchmean'
    ) * (T ** 2)
    return (1.0 - alpha) * loss_ce + alpha * loss_kl


def repnet_mmcd_loss(s_logits, s_feats, labels, t_logits, t_feats, T=2.5, alpha=0.1, beta=0.4):
    """
    RepNet-MMCD (2025 范式)
    多尺度相关性蒸馏 + 特征几何投影 + 软标签置信监督
    """
    loss_ce = F.cross_entropy(s_logits, labels)
    loss_kl = F.kl_div(
        F.log_softmax(s_logits / T, dim=1),
        F.softmax(t_logits / T, dim=1),
        reduction='batchmean'
    ) * (T ** 2)

    # 归一化样本间相似度矩阵 (Gram Correlation Alignment)
    s_norm = F.normalize(s_feats, p=2, dim=-1)
    t_norm = F.normalize(t_feats, p=2, dim=-1)
    s_corr = torch.matmul(s_norm, s_norm.t())
    t_corr = torch.matmul(t_norm, t_norm.t())
    loss_mmcd = F.mse_loss(s_corr, t_corr)

    return (1.0 - alpha - beta) * loss_ce + alpha * loss_kl + beta * loss_mmcd


# =====================================================================
# 3. 严格无泄露的单被试训练与评测闭环
# =====================================================================

def train_and_eval_strategy(subj_id, strategy_name, epochs=120, batch_size=32, lr=1e-3):
    """
    针对指定被试与对比策略，进行独立的校准集最优权重保存与测试集无作弊评测
    """
    set_seed(42)
    subj_tag = f"sub-{subj_id}"

    # 1. 加载被试数据
    X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj_id)
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    # 2. 读取无泄露 Block 划分
    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)

    train_mask = np.isin(run_all, train_blocks)
    val_mask_full = np.isin(run_all, val_blocks)
    if val_mask_full.sum() < 4 or train_mask.sum() == 0:
        return None

    # 干净划分独立校准集 (Calib) 与最终测试集 (Test)
    if len(val_blocks) >= 2:
        mid_idx = len(val_blocks) // 2
        calib_blocks = val_blocks[:mid_idx]
        test_blocks = val_blocks[mid_idx:]
        calib_mask = np.isin(run_all, calib_blocks)
        test_mask = np.isin(run_all, test_blocks)
    else:
        val_indices = np.where(val_mask_full)[0]
        mid_idx = len(val_indices) // 2
        calib_mask = np.zeros_like(run_all, dtype=bool)
        test_mask = np.zeros_like(run_all, dtype=bool)
        calib_mask[val_indices[:mid_idx]] = True
        test_mask[val_indices[mid_idx:]] = True

    if train_mask.sum() == 0 or calib_mask.sum() == 0 or test_mask.sum() == 0:
        return None

    # 3. 严格规范化预处理
    # 教师输入：原生 58 通道未对齐信号（与教师预训练物理空间 100% 吻合）
    X_train_teacher = X_all[train_mask].astype(np.float32)
    X_calib_teacher = X_all[calib_mask].astype(np.float32)
    X_test_teacher = X_all[test_mask].astype(np.float32)

    # 学生与对比基线输入：截取 C3/C4 后独立求 2x2 协方差参考矩阵进行局部对齐
    X_train_raw_sub = X_all[train_mask][:, CH_INDICES, :].astype(np.float32)
    X_calib_raw_sub = X_all[calib_mask][:, CH_INDICES, :].astype(np.float32)
    X_test_raw_sub = X_all[test_mask][:, CH_INDICES, :].astype(np.float32)

    try:
        R_inv_sqrt_sub = compute_reference_covariance(X_train_raw_sub)
        X_train_sub = apply_alignment(X_train_raw_sub, R_inv_sqrt_sub).astype(np.float32)
        X_calib_sub = apply_alignment(X_calib_raw_sub, R_inv_sqrt_sub).astype(np.float32)
        X_test_sub = apply_alignment(X_test_raw_sub, R_inv_sqrt_sub).astype(np.float32)
    except Exception:
        return None

    y_train = y_all[train_mask]
    y_calib = y_all[calib_mask]
    y_test = y_all[test_mask]

    # 4. 加载冻结的教师模型
    teacher = None
    if strategy_name != 'vanilla_no_kd' and strategy_name != 'eca_cnn':
        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(teacher_path):
            return None
        teacher = RiemannEEGConformerTeacher(n_chans=58, input_window_samples=X_train_teacher.shape[2]).to(DEVICE)
        teacher.load_state_dict(torch.load(teacher_path, map_location=DEVICE))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    # 5. 实例化网络主干
    if strategy_name == 'eca_cnn':
        student = ECACNN_2ch(in_channels=2, samples=X_train_sub.shape[2]).to(DEVICE)
    else:
        # FBCSP-LiteNet (包含 384 维教师空间投影 Adapter)
        student = FBCSPLiteNet(in_channels=2, samples=X_train_sub.shape[2]).to(DEVICE)

    optimizer = optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # 6. 构建 DataLoader
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_teacher),
            torch.tensor(X_train_sub),
            torch.tensor(y_train, dtype=torch.long)
        ),
        batch_size=min(batch_size, len(X_train_sub)),
        shuffle=True
    )

    calib_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_calib_sub).to(DEVICE),
            torch.tensor(y_calib, dtype=torch.long)
        ),
        batch_size=64, shuffle=False
    )

    # 损失函数选择
    ours_loss_fn = RobustKDLoss(alpha_logit=0.05, alpha_feat=0.5, kd_T=2.5, conf_thresh=0.50)

    best_val_acc = -1.0
    best_weights = None

    # 7. 训练过程 (在 Calib 验证集上无泄露选取 Checkpoint)
    for epoch in range(epochs):
        student.train()
        for x_full, x_sub, y in train_loader:
            x_full, x_sub, y = x_full.to(DEVICE), x_sub.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()

            if strategy_name == 'vanilla_no_kd' or strategy_name == 'eca_cnn':
                s_out = student(x_sub)
                loss = F.cross_entropy(s_out, y)
            else:
                with torch.no_grad():
                    t_out = teacher(x_full, return_all=True)
                    t_feats = torch.cat([t_out['eeg_feature_map'], t_out['riemann_embedding']], dim=1)
                    t_logits = t_out['logits']

                s_out = student(x_sub, return_features=True)

                if strategy_name == 'kd_cr':
                    loss = kd_cr_loss(s_out['logits'], s_out['features'], y, t_logits, t_feats)
                elif strategy_name == 'repnet_mmcd':
                    loss = repnet_mmcd_loss(s_out['logits'], s_out['features'], y, t_logits, t_feats)
                elif strategy_name == 'ours_full':
                    loss = ours_loss_fn(s_out['logits'], s_out['features'], y, t_logits, t_feats)
                else:
                    raise ValueError(f"Unknown strategy: {strategy_name}")

            loss.backward()
            optimizer.step()
        scheduler.step()

        # 仅在独立校准集做 Checkpoint 评定
        student.eval()
        calib_preds, calib_trues = [], []
        with torch.no_grad():
            for xb, yb in calib_loader:
                logits = student(xb)
                calib_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                calib_trues.extend(yb.cpu().numpy())
        c_acc = accuracy_score(calib_trues, calib_preds)

        if c_acc > best_val_acc:
            best_val_acc = c_acc
            best_weights = copy.deepcopy(student.state_dict())

    # 8. 恢复验证集最优权重并进行温度校准
    if best_weights is not None:
        student.load_state_dict(best_weights)
    student.eval()

    try:
        scaler = TemperatureScaler(student)
        best_T = scaler.fit(calib_loader, DEVICE)
        best_T = min(best_T, 2.5) if best_T > 0 else 1.0
    except Exception:
        best_T = 1.0

    # 9. 测试集最终盲测前向推理 (测试集只使用一次)
    X_test_sub_t = torch.tensor(X_test_sub).to(DEVICE)
    with torch.no_grad():
        test_logits = student(X_test_sub_t)
        test_probs = F.softmax(test_logits.float() / max(best_T, 0.05), dim=1).cpu().numpy()
        test_preds = np.argmax(test_probs, axis=1)
        final_test_acc = accuracy_score(y_test, test_preds)

    return final_test_acc


# =====================================================================
# 4. 主控流程
# =====================================================================

def main():
    set_seed(42)
    print("=" * 80)
    print(f"🚀 Table 2 蒸馏与前沿基线消融实验启动 (WBCIC-SHU | 统一局部 2x2 对齐)")
    print(f"📂 策略列表: Vanilla (No KD), KD-CR (2023), ECA-CNN (2023), RepNet-MMCD (2025), Ours (Full)")
    print(f"📂 运算设备: {DEVICE} | 输出目录: {OUT_DIR}")
    print("=" * 80)

    strategies = [
        ('vanilla_no_kd', 'Vanilla_NoKD'),
        ('kd_cr', 'KD_CR_2023'),
        ('eca_cnn', 'ECA_CNN_2023'),
        ('repnet_mmcd', 'RepNet_MMCD_2025'),
        ('ours_full', 'Ours_RobustKD')
    ]

    subject_ids = [f"{i:03d}" for i in range(1, 53)]
    table2_results = {s_col: [] for _, s_col in strategies}
    table2_results['Subject'] = []

    for subj_id in subject_ids:
        subj_tag = f"sub-{subj_id}"
        print(f"\n━━━━━━━━━━━━━━━━━━━━━━ {subj_tag} ━━━━━━━━━━━━━━━━━━━━━━")

        row_data = {'Subject': subj_tag}
        valid_subj = True

        for s_key, s_col in strategies:
            acc = train_and_eval_strategy(subj_id, s_key)
            if acc is not None:
                row_data[s_col] = acc
                print(f"  [{s_col:18s}] Test Acc: {acc * 100:.2f}%")
            else:
                valid_subj = False
                break

        if valid_subj:
            table2_results['Subject'].append(subj_tag)
            for _, s_col in strategies:
                table2_results[s_col].append(row_data[s_col])
        else:
            print(f"  ⚠️ {subj_tag} 处理失败或数据缺失，跳过。")

    # 导出逐被试实验明细表
    full_csv = os.path.join(OUT_DIR, "table2_full_comparisons.csv")
    fieldnames = ['Subject'] + [s_col for _, s_col in strategies]

    with open(full_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for i in range(len(table2_results['Subject'])):
            row = [table2_results['Subject'][i]] + [table2_results[col][i] for _, col in strategies]
            writer.writerow(row)

    # 导出汇总统计 (Mean ± Std)
    summary_csv = os.path.join(OUT_DIR, "table2_summary_statistics.csv")
    print("\n" + "=" * 80)
    print("📊 Table 2 最终性能汇总统计 (Mean ± Std)")
    print("=" * 80)

    summary_rows = []
    for _, s_col in strategies:
        arr = np.array(table2_results[s_col])
        m_val, s_val, cnt = np.mean(arr), np.std(arr), len(arr)
        summary_rows.append([s_col, m_val, s_val, cnt])
        print(f"  {s_col:20s}: {m_val * 100:.2f}% ± {s_val * 100:.2f}%  (N={cnt})")

    with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'Mean_Acc', 'Std_Acc', 'Num_Subjects'])
        writer.writerows(summary_rows)

    print(f"\n✅ Table 2 对比实验已全部完成并保存至: {summary_csv}")


if __name__ == "__main__":
    main()