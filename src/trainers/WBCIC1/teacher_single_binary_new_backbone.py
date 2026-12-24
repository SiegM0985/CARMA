#!/usr/bin/env python3
"""
WBCIC-SHU 教师模型训练脚本 (rev2)

相对原版的改动（仅协议层）：
  1. block_level_split_4way  ->  block_level_split_5way
     （train / val / calibT / calibCP / test，温度与共形各自独立标定集）
  2. split_{tag}.npz 改为写入 5 路 block；
  3. 温度在 calibT 上拟合，calibCP 上不再做任何标定（留给学生侧共形）；
  4. 输出目录与 OpenBMI 8 通道版彻底分离（原版共用同一目录导致教师权重互相覆盖）；
  5. 保留架构与超参完全不变（Inception-Conformer + AIRM-TSM + 6 导联 LEM）。
"""

import os
import csv
import math
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight

from wbcic_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    block_level_split_5way, set_seed, TemperatureScaler,
    compute_calibration_metrics, compute_covariances, compute_riemann_mean,
    matrix_log_euclidean, MOTOR_CHANNELS_6
)

DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_rev2_teacher_58ch"

BATCH_SIZE = 64
LR = 7e-4
EPOCHS = 300
PATIENCE = 60
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUX_WEIGHT = 0.15

N_CHANS_WBCIC = 58
N_TIME_WBCIC = 1000
TEMPORAL_POOL = 50
D_MODEL = 128


class AdvancedEEGAugmentation:
    @staticmethod
    def mixup_data(x, y, alpha=0.2):
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        mixed_x = lam * x + (1 - lam) * x[index]
        return mixed_x, y, y[index], lam

    @staticmethod
    def apply(x):
        if torch.rand(1).item() > 0.5:
            x = x + torch.randn_like(x) * 0.05
        if torch.rand(1).item() > 0.5:
            mask_len = int(x.shape[-1] * 0.1)
            start = torch.randint(0, x.shape[-1] - mask_len, (1,)).item()
            x = x.clone()
            x[:, :, start:start + mask_len] = 0.0
        if torch.rand(1).item() > 0.5:
            b, c, t = x.shape
            mask_idx = torch.randperm(c)[:3]
            x = x.clone()
            x[:, mask_idx, :] = 0.0
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class InceptionTemporalBlock(nn.Module):
    def __init__(self, in_channels=1, out_channels=48):
        super().__init__()
        branch_ch = out_channels // 3
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, (1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(branch_ch), nn.ELU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, (1, 31), padding=(0, 15), bias=False),
            nn.BatchNorm2d(branch_ch), nn.ELU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, (1, 63), padding=(0, 31), bias=False),
            nn.BatchNorm2d(branch_ch), nn.ELU()
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, (1, 1), bias=False),
            nn.BatchNorm2d(out_channels), nn.ELU()
        )

    def forward(self, x):
        out = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1)
        return self.fusion(out)


class TangentSpaceMapping(nn.Module):
    def __init__(self, n_chans=58):
        super().__init__()
        self.n_chans = n_chans
        self.embed_dim = n_chans * (n_chans + 1) // 2
        self.register_buffer('C_ref', torch.eye(n_chans))
        self.register_buffer('C_ref_sqrt', torch.eye(n_chans))
        self.register_buffer('C_ref_inv_sqrt', torch.eye(n_chans))

    @torch.no_grad()
    def set_reference(self, C_ref_np):
        C_ref_np = np.asarray(C_ref_np, dtype=np.float64)
        C_ref_np = (C_ref_np + C_ref_np.T) / 2.0 + 1e-8 * np.eye(self.n_chans)
        evals, evecs = np.linalg.eigh(C_ref_np)
        evals = np.clip(evals, 1e-10, None)
        C_sqrt = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
        C_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        self.C_ref.copy_(torch.from_numpy(C_ref_np).float())
        self.C_ref_sqrt.copy_(torch.from_numpy(C_sqrt).float())
        self.C_ref_inv_sqrt.copy_(torch.from_numpy(C_inv_sqrt).float())

    def forward(self, X):
        b, c, t = X.shape
        X_c = X - X.mean(dim=-1, keepdim=True)
        cov = torch.matmul(X_c, X_c.transpose(-2, -1)) / (t - 1)
        diag_mean = torch.diagonal(cov, dim1=-2, dim2=-1).mean(dim=-1)
        reg = (1e-4 * diag_mean / c).view(-1, 1, 1)
        eye = torch.eye(c, device=X.device, dtype=cov.dtype).unsqueeze(0)
        cov = cov + reg * eye

        C_inv = self.C_ref_inv_sqrt.unsqueeze(0)
        S = torch.matmul(torch.matmul(C_inv, cov), C_inv)
        S = (S + S.transpose(-2, -1)) / 2.0

        evals, evecs = torch.linalg.eigh(S)
        log_evals = torch.log(torch.clamp(evals, min=1e-8))
        log_S = torch.matmul(torch.matmul(evecs, torch.diag_embed(log_evals)),
                             evecs.transpose(-2, -1))
        log_S = 0.5 * (log_S + log_S.transpose(-2, -1))
        triu_indices = torch.triu_indices(c, c, device=X.device)
        # rev2：同时返回完整 LEM 矩阵，供 CRMA 的共享主子空间投影使用
        return log_S[:, triu_indices[0], triu_indices[1]], log_S


class RiemannEEGConformerTeacher(nn.Module):
    def __init__(self, n_chans=N_CHANS_WBCIC, input_window_samples=N_TIME_WBCIC,
                 n_classes=2, d_model=D_MODEL, motor_channels=None):
        super().__init__()
        self.n_chans = n_chans
        self.motor_channels = list(motor_channels or MOTOR_CHANNELS_6)
        self.motor_indices = get_channel_indices(self.motor_channels)
        self.n_motor = len(self.motor_indices)

        self.inception_temp = InceptionTemporalBlock(in_channels=1, out_channels=48)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(48, 48, (n_chans, 1), groups=48, bias=False),
            nn.BatchNorm2d(48), nn.ELU()
        )
        self.temporal_pool = nn.AvgPool1d(kernel_size=TEMPORAL_POOL, stride=TEMPORAL_POOL)
        self.temporal_drop = nn.Dropout(0.35)

        self.proj = nn.Linear(48, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=1000)
        self.self_attn = nn.MultiheadAttention(d_model, 8, dropout=0.35, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(d_model * 4, d_model)
        )
        self.dropout = nn.Dropout(0.35)

        self.tsm = TangentSpaceMapping(n_chans=n_chans)
        self.tsm_fc = nn.Sequential(
            nn.Linear(self.tsm.embed_dim, 256),
            nn.LayerNorm(256),
            nn.ELU(),
            nn.Dropout(0.35)
        )

        self.bn_eeg = nn.BatchNorm1d(d_model)
        self.bn_tsm = nn.BatchNorm1d(256)

        self.classifier = nn.Sequential(
            nn.Linear(d_model + 256, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, n_classes)
        )
        self.aux_classifier_eeg = nn.Linear(d_model, n_classes)
        self.aux_classifier_spd = nn.Linear(256, n_classes)

    def _extract_eeg_seq(self, x):
        feat_map = self.inception_temp(x.unsqueeze(1))
        feat_map = self.spatial_conv(feat_map)
        feat_seq = feat_map.squeeze(2)
        feat_seq = self.temporal_pool(feat_seq)
        feat_seq = self.temporal_drop(feat_seq)
        feat_seq = feat_seq.transpose(1, 2)
        feat_seq = self.proj(feat_seq)
        return feat_seq

    def compute_local_motor_log_cov(self, x):
        """提取 6 个核心导联的局部切空间协方差矩阵 (迹归一化，与学生对齐)。"""
        x_motor = x[:, self.motor_indices, :]
        x_c = x_motor - x_motor.mean(dim=-1, keepdim=True)
        cov = torch.matmul(x_c, x_c.transpose(-2, -1)) / (x_motor.shape[-1] - 1)
        cov = (cov + cov.transpose(-2, -1)) / 2.0
        trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
        cov_norm = cov / trace * 6.0 + torch.eye(6, device=x.device, dtype=x.dtype).unsqueeze(0) * 1e-4
        return matrix_log_euclidean(cov_norm)

    def forward(self, x, return_all=False):
        x_aug = AdvancedEEGAugmentation.apply(x) if self.training else x

        eeg_seq = self._extract_eeg_seq(x_aug)
        eeg_seq = self.pos_encoding(eeg_seq)
        attn_out, attn_weights = self.self_attn(eeg_seq, eeg_seq, eeg_seq)
        eeg_seq = self.norm1(eeg_seq + self.dropout(attn_out))
        eeg_seq = self.norm2(eeg_seq + self.dropout(self.ffn(eeg_seq)))
        eeg_feat = eeg_seq.mean(dim=1)
        eeg_feat_bn = self.bn_eeg(eeg_feat)

        tsm_feat, log_cov_full = self.tsm(x_aug)
        tsm_emb = self.bn_tsm(self.tsm_fc(tsm_feat))

        combined = torch.cat([eeg_feat_bn, tsm_emb], dim=1)
        logits = self.classifier(combined)

        if return_all:
            motor_log_cov = self.compute_local_motor_log_cov(x_aug)
            return {
                'logits': logits,
                'eeg_feature_map': eeg_feat_bn,
                'riemann_embedding': tsm_emb,
                'motor_log_cov': motor_log_cov,
                'log_cov_full': log_cov_full,      # rev2：供 CRMA 主子空间投影
                'attn_weights': attn_weights
            }
        return logits


def train_one_subject(subj, device=DEVICE, out_dir=TEACHER_CKPT_DIR,
                      data_root=DATA_ROOT, epochs=EPOCHS, patience=PATIENCE,
                      seed=SEED, verbose=True):
    """训练单个被试的教师模型，返回 (subj_tag, best_val_acc, best_val_kappa, best_T) 或 None。"""
    subj_tag = f"sub-{subj}"
    X_all, y_all, run_id_all = load_subject_data(data_root, subj)
    if X_all is None:
        return None

    y_mapped = map_labels_to_binary(y_all)
    masks, blocks = block_level_split_5way(
        y_mapped, run_id_all,
        val_frac=0.15, calibt_frac=0.10, calibcp_frac=0.10, test_frac=0.10, seed=seed
    )
    if masks['train'].sum() == 0 or masks['val'].sum() == 0:
        if verbose:
            print(f"   [skip] {subj_tag} train/val 为空")
        return None

    np.savez(os.path.join(out_dir, f"split_{subj_tag}.npz"),
             train_blocks=np.array(blocks['train']),
             val_blocks=np.array(blocks['val']),
             calibT_blocks=np.array(blocks['calibT']),
             calibCP_blocks=np.array(blocks['calibCP']),
             test_blocks=np.array(blocks['test']))

    X_train = X_all[masks['train']].astype(np.float32)
    X_val = X_all[masks['val']].astype(np.float32)
    X_calibT = X_all[masks['calibT']].astype(np.float32)

    covs_train = compute_covariances(X_train)
    C_ref = compute_riemann_mean(covs_train)

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_mapped[masks['train']])),
        batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_mapped[masks['val']])),
        batch_size=BATCH_SIZE, shuffle=False)
    calibt_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_calibT), torch.LongTensor(y_mapped[masks['calibT']])),
        batch_size=BATCH_SIZE, shuffle=False)

    model = RiemannEEGConformerTeacher(n_chans=X_train.shape[1]).to(device)
    model.tsm.set_reference(C_ref)

    classes = np.unique(y_mapped[masks['train']])
    if len(classes) < 2:
        if verbose:
            print(f"   [skip] {subj_tag} 训练集只有一个类")
        return None
    class_weight = torch.tensor(
        compute_class_weight('balanced', classes=classes, y=y_mapped[masks['train']]),
        dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.08)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1.5e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc, best_val_kappa, patience_counter = 0.0, 0.0, 0
    best_model_path = os.path.join(out_dir, f"teacher_best_{subj_tag}_binary.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            if torch.rand(1).item() > 0.5:
                mixed_x, y_a, y_b, lam = AdvancedEEGAugmentation.mixup_data(x, y, alpha=0.2)
                out = model(mixed_x, return_all=True)
                loss = lam * criterion(out['logits'], y_a) + (1 - lam) * criterion(out['logits'], y_b)
                aux_loss = lam * (criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y_a) +
                                  criterion(model.aux_classifier_spd(out['riemann_embedding']), y_a)) + \
                           (1 - lam) * (criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y_b) +
                                        criterion(model.aux_classifier_spd(out['riemann_embedding']), y_b))
                loss = loss + AUX_WEIGHT * aux_loss
            else:
                out = model(x, return_all=True)
                loss = criterion(out['logits'], y) + AUX_WEIGHT * (
                    criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y) +
                    criterion(model.aux_classifier_spd(out['riemann_embedding']), y)
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x.to(device))
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                trues.extend(y.numpy())
        val_acc = accuracy_score(trues, preds)
        val_kappa = cohen_kappa_score(trues, preds)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc, best_val_kappa, patience_counter = val_acc, val_kappa, 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    scaler = TemperatureScaler(model)
    best_T = max(scaler.fit(calibt_loader, device), 0.05)
    scaler.save(os.path.join(out_dir, f"temperature_{subj_tag}.npz"))

    c_logits, c_labels = [], []
    with torch.no_grad():
        for x, y in calibt_loader:
            c_logits.append(model(x.to(device)).cpu())
            c_labels.append(y)
    c_logits, c_labels = torch.cat(c_logits), torch.cat(c_labels)
    m_before = compute_calibration_metrics(c_logits, c_labels, temperature=1.0)
    m_after = compute_calibration_metrics(c_logits, c_labels, temperature=best_T)

    if verbose:
        print(f"   [{subj_tag}] 教师完成 | Val Acc={best_val_acc*100:.2f}% | "
              f"ECE {m_before['ECE']:.4f}->{m_after['ECE']:.4f} | T={best_T:.4f}")

    return (subj_tag, best_val_acc, best_val_kappa,
            m_before['ECE'], m_after['ECE'],
            m_before['NLL'], m_after['NLL'], best_T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', type=str, default=None,
                        help='逗号分隔，如 001,002,007；缺省为 1..51 全量')
    parser.add_argument('--out_dir', type=str, default=TEACHER_CKPT_DIR)
    parser.add_argument('--data_root', type=str, default=DATA_ROOT)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()

    set_seed(SEED)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.subjects:
        subject_list = [f"{int(s):03d}" for s in args.subjects.split(',')]
    else:
        subject_list = [f"{i:03d}" for i in range(1, 52)]

    print("==================================================")
    print(f"🚀 WBCIC 教师训练 rev2 (5 路划分) | 设备: {DEVICE} | 目录: {args.out_dir}")
    print(f"   被试数: {len(subject_list)}")
    print("==================================================")

    all_metrics = []
    for subj in subject_list:
        print(f"\n[{subj}] 加载并划分数据...")
        res = train_one_subject(subj, device=DEVICE, out_dir=args.out_dir,
                                data_root=args.data_root, epochs=args.epochs)
        if res is not None:
            all_metrics.append(list(res))

    csv_path = os.path.join(args.out_dir, "teacher_results_summary.csv")
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Subject', 'Val_Acc', 'Kappa',
                         'ECE_Before', 'ECE_After', 'NLL_Before', 'NLL_After', 'Best_T'])
        writer.writerows(all_metrics)
    print(f"\n✅ 教师训练结束，有效被试 {len(all_metrics)}，汇总: {csv_path}")


if __name__ == "__main__":
    main()
