#!/usr/bin/env python3
"""
OpenBMI 教师模型训练脚本 (8 通道核心运动想象版)
改进与统一：
  1. Inception-Conformer 时序建模 + 全局 AIRM 切空间
  2. 增加局部 8 导联 (FC3, FC4, C3, C4, CP3, CP4, Cz, CPz) 对数欧氏切空间输出 (motor_log_cov)
  3. 引入迹归一化与 DropChannel 鲁棒数据增强
"""

import os
import csv
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight

from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    expand_runs_to_blocks, block_level_split_4way,
    TemperatureScaler, set_seed, compute_calibration_metrics,
    compute_covariances, compute_riemann_mean,
    matrix_log_euclidean, MOTOR_CHANNELS_8
)

DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone"

BATCH_SIZE = 32
LR = 7e-4
EPOCHS = 300
PATIENCE = 60
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AUX_WEIGHT = 0.15

TEMPORAL_POOL = 50
D_MODEL = 128

# 8 个核心运动想象导联
MOTOR_CHANNELS = MOTOR_CHANNELS_8
N_MOTOR = len(MOTOR_CHANNELS)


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
    def __init__(self, n_chans=62):
        super().__init__()
        self.n_chans = n_chans
        self.embed_dim = n_chans * (n_chans + 1) // 2
        self.register_buffer('C_ref', torch.eye(n_chans))
        self.register_buffer('C_ref_inv_sqrt', torch.eye(n_chans))

    @torch.no_grad()
    def set_reference(self, C_ref_np):
        C_ref_np = np.asarray(C_ref_np, dtype=np.float64)
        assert C_ref_np.ndim == 2 and C_ref_np.shape[0] == C_ref_np.shape[1]
        assert C_ref_np.shape[0] == self.n_chans

        C_ref_np = (C_ref_np + C_ref_np.T) / 2.0 + 1e-8 * np.eye(self.n_chans)
        evals, evecs = np.linalg.eigh(C_ref_np)
        evals = np.clip(evals, 1e-10, None)
        C_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T

        self.C_ref.copy_(torch.from_numpy(C_ref_np).float())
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
        log_S = torch.matmul(torch.matmul(evecs, torch.diag_embed(log_evals)), evecs.transpose(-2, -1))

        triu_indices = torch.triu_indices(c, c, device=X.device)
        return log_S[:, triu_indices[0], triu_indices[1]]


class RiemannTangentConformerTeacher(nn.Module):
    def __init__(self, n_chans=62, input_window_samples=1000,
                 n_classes=2, d_model=D_MODEL):
        super().__init__()
        self.n_chans = n_chans
        self.motor_indices = get_channel_indices(MOTOR_CHANNELS)
        self.n_motor = len(self.motor_indices)

        self.inception_temp = InceptionTemporalBlock(1, 48)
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
            nn.LayerNorm(256), nn.ELU(), nn.Dropout(0.35)
        )

        self.bn_eeg = nn.BatchNorm1d(d_model)
        self.bn_tsm = nn.BatchNorm1d(256)

        self.classifier = nn.Sequential(
            nn.Linear(d_model + 256, 256),
            nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(256, n_classes)
        )
        self.aux_classifier_eeg = nn.Linear(d_model, n_classes)
        self.aux_classifier_tsm = nn.Linear(256, n_classes)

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
        """
        提取 8 个核心运动导联的局部切空间协方差矩阵 (带迹归一化，保持量纲稳定)
        输出形状: [B, N_MOTOR, N_MOTOR]，N_MOTOR = 8
        """
        x_motor = x[:, self.motor_indices, :]  # [B, 8, T]
        n_motor = x_motor.shape[1]
        x_c = x_motor - x_motor.mean(dim=-1, keepdim=True)
        cov = torch.matmul(x_c, x_c.transpose(-2, -1)) / (x_motor.shape[-1] - 1)
        cov = (cov + cov.transpose(-2, -1)) / 2.0
        trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
        cov_norm = cov / trace * n_motor + torch.eye(
            n_motor, device=x.device, dtype=x.dtype
        ).unsqueeze(0) * 1e-4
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

        tsm_feat = self.tsm(x_aug)
        tsm_feat_bn = self.bn_tsm(self.tsm_fc(tsm_feat))

        combined = torch.cat([eeg_feat_bn, tsm_feat_bn], dim=1)
        logits = self.classifier(combined)

        if return_all:
            motor_log_cov = self.compute_local_motor_log_cov(x_aug)
            return {
                'logits': logits,
                'eeg_feature_map': eeg_feat_bn,
                'riemann_embedding': tsm_feat_bn,
                'motor_log_cov': motor_log_cov,
                'attn_weights': attn_weights
            }
        return logits


def main():
    set_seed(SEED)
    os.makedirs(TEACHER_OUT_DIR, exist_ok=True)
    subject_list = [f"{i:03d}" for i in range(1, 55)]
    all_metrics = []

    print("==================================================")
    print(f"🚀 OpenBMI 教师训练 (8 通道核心运动想象局部流形) | {DEVICE}")
    print(f"   运动导联: {MOTOR_CHANNELS}")
    print("==================================================")

    for subj in subject_list:
        subj_tag = f"S{subj}"
        print(f"\n[{subj_tag}] 加载并划分数据...")

        X_all, y_all, run_id_all = load_subject_data(DATA_ROOT, subj)
        if X_all is None:
            continue

        y_mapped = map_labels_to_binary(y_all)
        block_id_all = expand_runs_to_blocks(run_id_all, trials_per_block=8)

        (train_mask, val_mask, calib_mask, test_mask,
         train_blocks, val_blocks, calib_blocks, test_blocks) = block_level_split_4way(
            y_mapped, block_id_all, val_frac=0.15, calib_frac=0.10, test_frac=0.10, seed=SEED
        )

        if train_mask.sum() == 0 or val_mask.sum() == 0:
            continue

        np.savez(os.path.join(TEACHER_OUT_DIR, f"split_{subj_tag}.npz"),
                 train_blocks=np.array(train_blocks),
                 val_blocks=np.array(val_blocks),
                 calib_blocks=np.array(calib_blocks),
                 test_blocks=np.array(test_blocks))

        X_train = X_all[train_mask].astype(np.float32)
        X_val = X_all[val_mask].astype(np.float32)
        X_calib = X_all[calib_mask].astype(np.float32)

        covs_train = compute_covariances(X_train)
        C_ref = compute_riemann_mean(covs_train)

        n_train = len(X_train)
        train_bs = min(BATCH_SIZE, n_train)
        drop_last = (n_train > train_bs) and (n_train % train_bs == 1)

        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_mapped[train_mask])),
            batch_size=train_bs, shuffle=True, drop_last=drop_last)
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_mapped[val_mask])),
            batch_size=BATCH_SIZE, shuffle=False)
        calib_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_calib), torch.LongTensor(y_mapped[calib_mask])),
            batch_size=BATCH_SIZE, shuffle=False)

        model = RiemannTangentConformerTeacher(
            n_chans=X_train.shape[1], input_window_samples=X_train.shape[2]
        ).to(DEVICE)
        model.tsm.set_reference(C_ref)

        class_weight = torch.tensor(
            compute_class_weight('balanced', classes=np.unique(y_mapped[train_mask]),
                                 y=y_mapped[train_mask]),
            dtype=torch.float32).to(DEVICE)

        criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=0.08)
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1.5e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

        best_val_acc, patience_counter = 0.0, 0
        best_model_path = os.path.join(TEACHER_OUT_DIR, f"teacher_best_{subj_tag}_binary.pth")

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for x, y in train_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()

                if torch.rand(1).item() > 0.5:
                    mixed_x, y_a, y_b, lam = AdvancedEEGAugmentation.mixup_data(x, y, alpha=0.2)
                    out = model(mixed_x, return_all=True)
                    loss = lam * criterion(out['logits'], y_a) + (1 - lam) * criterion(out['logits'], y_b)
                    aux_loss = lam * (criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y_a) +
                                      criterion(model.aux_classifier_tsm(out['riemann_embedding']), y_a)) + \
                               (1 - lam) * (criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y_b) +
                                            criterion(model.aux_classifier_tsm(out['riemann_embedding']), y_b))
                    loss = loss + AUX_WEIGHT * aux_loss
                else:
                    out = model(x, return_all=True)
                    loss = criterion(out['logits'], y) + AUX_WEIGHT * (
                        criterion(model.aux_classifier_eeg(out['eeg_feature_map']), y) +
                        criterion(model.aux_classifier_tsm(out['riemann_embedding']), y)
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for x, y in val_loader:
                    logits = model(x.to(DEVICE))
                    preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                    trues.extend(y.cpu().numpy())
            val_acc = accuracy_score(trues, preds)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
        model.eval()

        calib_logits_list, calib_labels_list = [], []
        with torch.no_grad():
            for x, y in calib_loader:
                calib_logits_list.append(model(x.to(DEVICE)).cpu())
                calib_labels_list.append(y)
        c_logits = torch.cat(calib_logits_list)
        c_labels = torch.cat(calib_labels_list)

        metrics_before = compute_calibration_metrics(c_logits, c_labels, temperature=1.0)
        scaler = TemperatureScaler(model)
        best_T = scaler.fit(calib_loader, DEVICE)
        best_T = max(best_T, 0.05)
        metrics_after = compute_calibration_metrics(c_logits, c_labels, temperature=best_T)
        scaler.save(os.path.join(TEACHER_OUT_DIR, f"temperature_{subj_tag}.npz"))

        all_metrics.append([subj_tag, best_val_acc,
                            metrics_before['ECE'], metrics_after['ECE'],
                            metrics_before['NLL'], metrics_after['NLL'], best_T])
        print(f"✅ [{subj_tag}] 教师训练完毕 | Val Acc: {best_val_acc*100:.2f}% | T: {best_T:.4f}")

    with open(os.path.join(TEACHER_OUT_DIR, "teacher_results_summary.csv"), 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Subject', 'Val_Acc',
                         'ECE_Before', 'ECE_After', 'NLL_Before', 'NLL_After', 'Best_T'])
        writer.writerows(all_metrics)
    print(f"\n🏁 OpenBMI 教师训练结束。")


if __name__ == "__main__":
    main()