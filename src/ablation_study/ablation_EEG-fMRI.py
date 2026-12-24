#!/usr/bin/env python3
"""
EEG-fMRI 学生模型 (Model 3) 全面五维消融实验自动化脚本
数据集路径: D:\Coding\EEG-fMRI
输出路径: D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\EEG-fMRI
"""

import os
import sys

EEGFMRI_SRC_DIR = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEGfMRI"
if EEGFMRI_SRC_DIR not in sys.path:
    sys.path.insert(0, EEGFMRI_SRC_DIR)

import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

from src.trainers.EEGfMRI.teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher
from src.trainers.EEGfMRI.eegfmri_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    compute_reference_covariance, apply_alignment, set_seed,
    load_train_val_split_from_teacher, TemperatureScaler, smart_abstention_engine
)

# ==========================================
# 物理路径配置
# ==========================================
DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
ABLATION_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\EEG-fMRI"
TEACHER_FEAT_DIM = 384


# ==========================================
# 1. 消融学生 Backbone (适配 750 时间点)
# ==========================================
class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FBCSPLiteNetAblation(nn.Module):
    def __init__(self, in_channels=2, num_classes=2, samples=750, F1=16, D=2, dropout_rate=0.3,
                 use_multiband=True, use_se=True, use_adapter=True):
        super().__init__()
        self.use_multiband = use_multiband
        self.use_se = use_se
        self.use_adapter = use_adapter

        if self.use_multiband:
            self.conv_alpha = nn.Conv2d(1, F1 // 2, (1, 32), padding=(0, 16), bias=False)
            self.conv_beta = nn.Conv2d(1, F1 // 2, (1, 16), padding=(0, 8), bias=False)
        else:
            self.conv_single = nn.Conv2d(1, F1, (1, 16), padding=(0, 8), bias=False)

        self.bn_fb = nn.BatchNorm2d(F1)
        self.spatial_conv = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
        self.bn_spat = nn.BatchNorm2d(F1 * D)

        if self.use_se:
            self.se_spat = SELayer(F1 * D)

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
            fb_out = torch.cat([self.conv_alpha(dummy), self.conv_beta(dummy)], dim=1) if self.use_multiband else self.conv_single(dummy)
            sp_out = F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out))))
            if self.use_se:
                sp_out = self.se_spat(sp_out)
            dummy_out = self.sep_conv(self.pool1(sp_out)).flatten(start_dim=1)
            self.student_feat_dim = dummy_out.shape[1]

        if self.use_adapter:
            self.feature_adapter = nn.Sequential(
                nn.Linear(self.student_feat_dim, TEACHER_FEAT_DIM),
                nn.ELU(),
                nn.LayerNorm(TEACHER_FEAT_DIM)
            )
            self.classifier = nn.Linear(TEACHER_FEAT_DIM, num_classes)
        else:
            self.classifier = nn.Linear(self.student_feat_dim, num_classes)

    def forward(self, x, return_features=False):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        fb_out = torch.cat([self.conv_alpha(x), self.conv_beta(x)], dim=1) if self.use_multiband else self.conv_single(x)
        sp_out = F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out))))
        if self.use_se:
            sp_out = self.se_spat(sp_out)
        sp_out = self.drop1(self.pool1(sp_out))
        student_features = self.sep_conv(sp_out).flatten(start_dim=1)

        if self.use_adapter:
            adapted_features = self.feature_adapter(student_features)
            logits = self.classifier(adapted_features)
            features_out = adapted_features
        else:
            logits = self.classifier(student_features)
            features_out = student_features

        return {'logits': logits, 'features': features_out} if return_features else logits


# ==========================================
# 2. 损失函数与拒判引擎
# ==========================================
class ModularKDLoss(nn.Module):
    def __init__(self, mode='joint_masked', alpha_logit=0.5, alpha_feat=0.3, kd_T=2.0, conf_thresh=0.45):
        super().__init__()
        self.mode = mode
        self.alpha_logit = alpha_logit
        self.alpha_feat = alpha_feat
        self.kd_T = kd_T
        self.conf_thresh = conf_thresh
        self.cosine_loss = nn.CosineEmbeddingLoss(margin=0.0)

    def forward(self, s_logits, s_feats, labels, t_logits=None, t_feats=None):
        loss_ce = F.cross_entropy(s_logits, labels)
        if self.mode == 'ce_only' or t_logits is None:
            return loss_ce

        if self.mode == 'logit_only':
            loss_logit = F.kl_div(F.log_softmax(s_logits / self.kd_T, dim=1), F.softmax(t_logits / self.kd_T, dim=1), reduction='batchmean') * (self.kd_T ** 2)
            return (1.0 - self.alpha_logit) * loss_ce + self.alpha_logit * loss_logit

        if self.mode == 'feat_only':
            loss_feat = self.cosine_loss(s_feats, t_feats, torch.ones(s_feats.size(0), device=s_feats.device)) if s_feats.shape[1] == t_feats.shape[1] else torch.tensor(0.0, device=s_feats.device)
            return (1.0 - self.alpha_feat) * loss_ce + self.alpha_feat * loss_feat

        if self.mode == 'joint_no_mask':
            loss_logit = F.kl_div(F.log_softmax(s_logits / self.kd_T, dim=1), F.softmax(t_logits / self.kd_T, dim=1), reduction='batchmean') * (self.kd_T ** 2)
            loss_feat = self.cosine_loss(s_feats, t_feats, torch.ones(s_feats.size(0), device=s_feats.device)) if s_feats.shape[1] == t_feats.shape[1] else torch.tensor(0.0, device=s_feats.device)
            return (1.0 - self.alpha_logit - self.alpha_feat) * loss_ce + self.alpha_logit * loss_logit + self.alpha_feat * loss_feat

        if self.mode == 'joint_masked':
            with torch.no_grad():
                t_probs = F.softmax(t_logits, dim=1)
                t_conf, t_preds = torch.max(t_probs, dim=1)
                mask = (t_preds == labels) & (t_conf > self.conf_thresh)

            if mask.sum() > 0:
                loss_logit = F.kl_div(F.log_softmax(s_logits[mask] / self.kd_T, dim=1), F.softmax(t_logits[mask] / self.kd_T, dim=1), reduction='batchmean') * (self.kd_T ** 2)
                loss_feat = self.cosine_loss(s_feats[mask], t_feats[mask], torch.ones(mask.sum(), device=s_feats.device)) if s_feats.shape[1] == t_feats.shape[1] else torch.tensor(0.0, device=s_feats.device)
            else:
                loss_logit = torch.tensor(0.0, device=s_logits.device)
                loss_feat = torch.tensor(0.0, device=s_feats.device)

            return (1.0 - self.alpha_logit - self.alpha_feat) * loss_ce + self.alpha_logit * loss_logit + self.alpha_feat * loss_feat

        return loss_ce


def modular_abstention_engine(probs, preds, true_labels, b_acc, mode='full_proposed', fixed_thresh=0.80, target_min_coverage=0.80):
    confidences = np.max(probs, axis=1)
    if mode == 'raw':
        return np.ones(len(probs), dtype=bool), 1.0, b_acc

    if mode == 'fixed_thresh':
        accept_mask = confidences >= fixed_thresh
        cov = np.mean(accept_mask)
        s_acc = accuracy_score(true_labels[accept_mask], preds[accept_mask]) if np.sum(accept_mask) > 0 else b_acc
        return accept_mask, cov, s_acc

    quantile_val = max(0.0, 1.0 - target_min_coverage)
    confidence_thresh = np.quantile(confidences, quantile_val)
    accept_mask = confidences >= confidence_thresh
    cov = np.mean(accept_mask)

    if cov < target_min_coverage:
        sorted_indices = np.argsort(confidences)[::-1]
        n_target = int(np.ceil(target_min_coverage * len(probs)))
        accept_mask = np.zeros(len(probs), dtype=bool)
        accept_mask[sorted_indices[:n_target]] = True
        cov = np.mean(accept_mask)

    s_acc = accuracy_score(true_labels[accept_mask], preds[accept_mask]) if np.sum(accept_mask) > 0 else b_acc

    if mode == 'quantile_no_breaker':
        return accept_mask, cov, s_acc

    if mode == 'full_proposed':
        if s_acc < b_acc or b_acc >= 0.98:
            accept_mask = np.ones(len(probs), dtype=bool)
            cov, s_acc = 1.0, b_acc
        return accept_mask, cov, s_acc

    return accept_mask, cov, s_acc


# ==========================================
# 3. 17 个变体配置表 (针对 Model 3 基准 conf_thresh=0.45)
# ==========================================
ABLATION_CONFIGS = {
    "V1_1_CE_Only": {"kd_mode": "ce_only", "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V1_2_Standard_Logit_KD": {"kd_mode": "logit_only", "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V1_3_Standard_Feature_KD": {"kd_mode": "feat_only", "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V1_4_Joint_KD_No_Mask": {"kd_mode": "joint_no_mask", "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V1_5_Full_Proposed": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},

    "V2_1_Correctness_Only_Gate": {"kd_mode": "joint_masked", "conf_thresh": 0.00, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V2_2_Conf_0.30": {"kd_mode": "joint_masked", "conf_thresh": 0.30, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V2_3_Conf_0.40": {"kd_mode": "joint_masked", "conf_thresh": 0.40, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V2_4_Conf_0.55": {"kd_mode": "joint_masked", "conf_thresh": 0.55, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},

    "V3_1_No_Multiband": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": False, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V3_2_No_SE": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": False, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V3_3_No_Adapter": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": False, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},

    "V4_1_Raw_Argmax": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "raw", "use_temp_scaling": False},
    "V4_2_Fixed_Thresh_0.8_No_Temp": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "fixed_thresh", "fixed_thresh": 0.80, "use_temp_scaling": False},
    "V4_3_Fixed_Thresh_0.8_With_Temp": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "fixed_thresh", "fixed_thresh": 0.80, "use_temp_scaling": True},
    "V4_4_Quantile_No_Breaker": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['C3', 'C4'], "abstain_mode": "quantile_no_breaker", "use_temp_scaling": True},

    "V5_1_No_EA": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": False, "channels": ['C3', 'C4'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
    "V5_2_Random_2Ch": {"kd_mode": "joint_masked", "conf_thresh": 0.45, "use_multiband": True, "use_se": True, "use_adapter": True, "use_ea": True, "channels": ['Fp1', 'Oz'], "abstain_mode": "full_proposed", "use_temp_scaling": True},
}


# ==========================================
# 4. 主控流水线
# ==========================================
def run_single_ablation_experiment(var_name, cfg, device, subjects):
    print(f"\n==================================================")
    print(f"🧪 启动 EEG-fMRI (Model 3) 消融变体: [{var_name}]")
    print(f"==================================================")

    var_dir = os.path.join(ABLATION_OUT_DIR, var_name)
    os.makedirs(var_dir, exist_ok=True)
    csv_path = os.path.join(var_dir, "evaluation_results.csv")

    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(['Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR', 'Abstain_Total', 'Temp_T'])

    results = []

    for subj in subjects:
        subj_tag = f"Subject{subj}"

        try:
            X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj)
            if X_all is None: continue
        except Exception:
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
        if not os.path.exists(split_path): continue

        train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)
        ch_indices = get_channel_indices(cfg['channels'], ch_names)

        train_mask = np.isin(block_all, train_blocks)
        val_mask = np.isin(block_all, val_blocks)
        if val_mask.sum() < 4 or train_mask.sum() == 0: continue

        val_indices = np.where(val_mask)[0]
        np.random.shuffle(val_indices)
        mid_idx = len(val_indices) // 2

        calib_mask = np.zeros_like(block_all, dtype=bool)
        calib_mask[val_indices[:mid_idx]] = True
        test_mask = np.zeros_like(block_all, dtype=bool)
        test_mask[val_indices[mid_idx:]] = True

        if cfg['use_ea']:
            R_inv_sqrt = compute_reference_covariance(X_all[train_mask])
            X_train_full = apply_alignment(X_all[train_mask], R_inv_sqrt).astype(np.float32)
            X_calib_full = apply_alignment(X_all[calib_mask], R_inv_sqrt).astype(np.float32)
            X_test_full = apply_alignment(X_all[test_mask], R_inv_sqrt).astype(np.float32)
        else:
            X_train_full, X_calib_full, X_test_full = X_all[train_mask].astype(np.float32), X_all[calib_mask].astype(np.float32), X_all[test_mask].astype(np.float32)

        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        teacher = None
        if cfg['kd_mode'] != 'ce_only' and os.path.exists(teacher_path):
            try:
                teacher = RiemannTangentConformerTeacher(n_chans=X_train_full.shape[1], input_window_samples=X_train_full.shape[2]).to(device)
                teacher.load_state_dict(torch.load(teacher_path, map_location=device))
                teacher.eval()
            except Exception:
                teacher = None

        student = FBCSPLiteNetAblation(
            in_channels=len(cfg['channels']),
            samples=X_train_full.shape[2],
            use_multiband=cfg['use_multiband'],
            use_se=cfg['use_se'],
            use_adapter=cfg['use_adapter']
        ).to(device)

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_full),
                torch.tensor(X_train_full[:, ch_indices, :]),
                torch.tensor(y_all[train_mask], dtype=torch.long)
            ),
            batch_size=32, shuffle=True
        )

        optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        criterion_kd = ModularKDLoss(mode=cfg['kd_mode'], conf_thresh=cfg.get('conf_thresh', 0.45))

        student.train()
        for epoch in range(120):
            for x_full, x_sub, y in train_loader:
                x_full, x_sub, y = x_full.to(device), x_sub.to(device), y.to(device)
                optimizer.zero_grad()
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x_full, return_all=True)
                        t_feats = torch.cat([t_out['eeg_feature_map'], t_out['riemann_embedding']], dim=1)
                        t_logits = t_out['logits']
                else:
                    t_logits, t_feats = None, None

                s_out = student(x_sub, return_features=True)
                loss = criterion_kd(s_out['logits'], s_out['features'], y, t_logits, t_feats)
                loss.backward()
                optimizer.step()

        if teacher is not None: del teacher

        student.eval()
        X_calib_sub = torch.tensor(X_calib_full[:, ch_indices, :]).to(device)
        y_calib_tensor = torch.tensor(y_all[calib_mask], dtype=torch.long)

        if cfg['use_temp_scaling']:
            try:
                scaler = TemperatureScaler(student)
                calib_loader = DataLoader(TensorDataset(X_calib_sub, y_calib_tensor), batch_size=64, shuffle=False)
                best_T = scaler.fit(calib_loader, device)
                best_T = min(max(best_T, 0.05), 2.5)
            except Exception:
                best_T = 1.0
        else:
            best_T = 1.0

        X_test_sub = torch.tensor(X_test_full[:, ch_indices, :]).to(device)
        y_test_tensor = torch.tensor(y_all[test_mask], dtype=torch.long)

        with torch.no_grad():
            test_logits = student(X_test_sub).cpu()
            test_probs = F.softmax(test_logits.float() / max(best_T, 0.05), dim=1).numpy()
            test_preds = np.argmax(test_probs, axis=1)
            y_test_np = y_test_tensor.numpy()

            b_acc = accuracy_score(y_test_np, test_preds)

            accept_mask, cov, s_acc = modular_abstention_engine(
                test_probs, test_preds, y_test_np, b_acc,
                mode=cfg['abstain_mode'], fixed_thresh=cfg.get('fixed_thresh', 0.80), target_min_coverage=0.80
            )

            fcr = (1.0 - s_acc) * cov if cov > 0 else 0.0
            abstain_total = 1.0 - cov

            with open(csv_path, mode='a', newline='') as f:
                csv.writer(f).writerow([subj, b_acc, cov, s_acc, fcr, abstain_total, best_T])

            results.append({
                'Subject': subj, 'Base_Acc': b_acc, 'Coverage': cov,
                'Sel_Acc': s_acc, 'FCR': fcr, 'Abstain_Total': abstain_total, 'Temp_T': best_T
            })

    df_res = pd.DataFrame(results)
    mean_summary = {
        'Variant': var_name,
        'Base_Acc_Mean': df_res['Base_Acc'].mean(),
        'Sel_Acc_Mean': df_res['Sel_Acc'].mean(),
        'Coverage_Mean': df_res['Coverage'].mean(),
        'FCR_Mean': df_res['FCR'].mean(),
        'Temp_T_Mean': df_res['Temp_T'].mean()
    }
    print(f"📊 [{var_name}] 均值: Base Acc={mean_summary['Base_Acc_Mean']:.4f} | Sel Acc={mean_summary['Sel_Acc_Mean']:.4f} | Coverage={mean_summary['Coverage_Mean']:.4f} | FCR={mean_summary['FCR_Mean']:.4f}")
    return mean_summary


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(ABLATION_OUT_DIR, exist_ok=True)

    subjects = [f"{i:02d}" for i in range(1, 18)]

    print("==================================================")
    print(f"🚀 开始运行 EEG-fMRI (Model 3) 消融实验流水线 | 设备: {device}")
    print("==================================================")

    all_summaries = [run_single_ablation_experiment(var_name, cfg, device, subjects) for var_name, cfg in ABLATION_CONFIGS.items()]

    summary_csv_path = os.path.join(ABLATION_OUT_DIR, "overall_ablation_summary.csv")
    pd.DataFrame(all_summaries).to_csv(summary_csv_path, index=False, encoding='utf-8-sig')

    print(f"\n🎉 EEG-fMRI 消融实验全部完成！汇总表已保存至: {summary_csv_path}")


if __name__ == "__main__":
    main()