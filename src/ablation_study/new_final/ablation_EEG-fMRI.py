#!/usr/bin/env python3
r"""
EEG-fMRI (模型 3) 消融实验自动化脚本（重构版）
数据路径: D:\Coding\EEG-fMRI
输出路径: D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\EEG-fMRIfinal

对齐当前重构方法：
  - 4 路严格划分 train/val/calib/test
  - 局部 2×2 EA 对齐
  - 学生方案 C：展平特征 + 注意力池化拼接（384 维）
  - 双头适配器（EEG 128 + TSM 256）
  - 双头特征蒸馏 + 注意力图蒸馏 + 软门控
  - 温度校准 + 师生一致性 conformal + 可部署安全防护
  - 完整指标：ECE/NLL/Brier、AURC、E-AURC、Risk@Cov、多 alpha
"""

import os
import csv
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

OPENBMI_DIR = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEGfMRI"
if OPENBMI_DIR not in sys.path:
    sys.path.insert(0, OPENBMI_DIR)

from src.trainers.EEGfMRI.teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher
from src.trainers.EEGfMRI.eegfmri_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    compute_reference_covariance, apply_alignment, set_seed,
    load_split_4way_from_teacher, TemperatureScaler,
    compute_calibration_metrics,
    TeacherStudentConformalPredictor,
    compute_covariances, compute_riemann_mean
)

# ==========================================
# 物理路径与全局参数
# ==========================================
DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\ablation_study\EEG-fMRIfinal"

GLOBAL_ALPHA_LOGIT = 0.05
GLOBAL_ALPHA_FEAT = 0.45
GLOBAL_ALPHA_ATTN = 0.05
FEAT_EEG_DIM = 128
FEAT_TSM_DIM = 256

ALPHA_LIST = [0.05, 0.10, 0.20]
MAIN_ALPHA = 0.10


# ==========================================
# 新指标：AURC / E-AURC / Risk@Cov
# ==========================================
def compute_aurc(probs, preds, labels):
    confidences = probs.max(axis=1)
    sorted_idx = np.argsort(confidences)[::-1]
    correct = (preds[sorted_idx] == labels[sorted_idx]).astype(np.float64)
    risks = 1.0 - correct
    cum_risk = np.cumsum(risks) / np.arange(1, len(risks) + 1)
    return float(np.mean(cum_risk))


def compute_e_aurc(probs, preds, labels):
    correct = (preds == labels).astype(np.float64)
    oracle_correct = np.sort(correct)[::-1]
    oracle_risks = 1.0 - oracle_correct
    oracle_cum_risk = np.cumsum(oracle_risks) / np.arange(1, len(oracle_risks) + 1)
    aurc_oracle = float(np.mean(oracle_cum_risk))
    return compute_aurc(probs, preds, labels) - aurc_oracle


def compute_risk_at_coverage(probs, preds, labels, target_coverage):
    n = len(labels)
    n_accept = int(np.ceil(target_coverage * n))
    if n_accept <= 0:
        return 1.0
    confidences = probs.max(axis=1)
    sorted_idx = np.argsort(confidences)[::-1]
    accept_idx = sorted_idx[:n_accept]
    sel_acc = (preds[accept_idx] == labels[accept_idx]).mean()
    return float(1.0 - sel_acc)


# ==========================================
# 构建维度匹配的 (学生特征, 教师特征) 用于 conformal
# ==========================================
def build_conformal_feature_pair(s_eeg, s_tsm, t_eeg, t_tsm):
    """
    优先级：
      1. 双头都对齐：cat(s_eeg, s_tsm) vs cat(t_eeg, t_tsm)
      2. 单头 EEG：s_eeg vs t_eeg
      3. 单头 combined vs 教师 cat
      4. 都不行：截断到最小维度
    """
    if (s_tsm is not None and t_tsm is not None
            and s_tsm.shape[1] == t_tsm.shape[1]
            and s_eeg.shape[1] == t_eeg.shape[1]):
        return torch.cat([s_eeg, s_tsm], dim=1), torch.cat([t_eeg, t_tsm], dim=1)

    if s_eeg.shape[1] == t_eeg.shape[1]:
        return s_eeg, t_eeg

    if t_tsm is not None and s_eeg.shape[1] == (t_eeg.shape[1] + t_tsm.shape[1]):
        return s_eeg, torch.cat([t_eeg, t_tsm], dim=1)

    min_dim = min(s_eeg.shape[1], t_eeg.shape[1])
    return s_eeg[:, :min_dim], t_eeg[:, :min_dim]


# ==========================================
# 可部署安全防护
# ==========================================
def apply_safety_guard_ablation(
    probs, preds, abstain_mask,
    target_min_coverage=0.80,
    calib_sel_acc=None, calib_base_acc=None,
    no_cov_guard=False, no_sel_acc_guard=False
):
    n = len(preds)
    accept_mask = ~np.asarray(abstain_mask, dtype=bool)

    if not no_sel_acc_guard:
        if calib_sel_acc is not None and calib_base_acc is not None:
            if calib_sel_acc < calib_base_acc:
                return np.ones(n, dtype=bool)

    if not no_cov_guard:
        cov = accept_mask.mean()
        if cov < target_min_coverage:
            confidences = probs.max(axis=1)
            rejected_idx = np.where(~accept_mask)[0]
            if len(rejected_idx) > 0:
                n_target = int(np.ceil(target_min_coverage * n))
                n_add = n_target - int(accept_mask.sum())
                if n_add > 0:
                    order = rejected_idx[np.argsort(confidences[rejected_idx])[::-1]]
                    accept_mask[order[:n_add]] = True

    return accept_mask


# ==========================================
# SE 通道注意力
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


# ==========================================
# 消融版学生模型
# ==========================================
class FBCSPLiteNetAblation(nn.Module):
    def __init__(self, in_channels=2, num_classes=2, samples=750,
                 F1=16, D=2, dropout_rate=0.3,
                 no_fb_se=False,
                 single_head_adapter=False,
                 no_student_attn=False,
                 target_eeg_dim=FEAT_EEG_DIM,
                 target_tsm_dim=FEAT_TSM_DIM):
        super().__init__()
        self.no_fb_se = no_fb_se
        self.single_head_adapter = single_head_adapter
        self.no_student_attn = no_student_attn
        self.target_eeg_dim = target_eeg_dim
        self.target_tsm_dim = target_tsm_dim

        # EEG-fMRI 采样 750 点，滤波器组核长与主实验一致（32/16）
        if not no_fb_se:
            self.conv_alpha = nn.Conv2d(1, F1 // 2, (1, 32), padding=(0, 16), bias=False)
            self.conv_beta = nn.Conv2d(1, F1 // 2, (1, 16), padding=(0, 8), bias=False)
            self.bn_fb = nn.BatchNorm2d(F1)
            self.spatial_conv = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
            self.bn_spat = nn.BatchNorm2d(F1 * D)
            self.se_spat = SELayer(F1 * D)
        else:
            self.conv_single = nn.Conv2d(1, F1 * D, (in_channels, 32), padding=(0, 16), bias=False)
            self.bn_spat = nn.BatchNorm2d(F1 * D)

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

        if not no_student_attn:
            self.temporal_attn = nn.Sequential(
                nn.Conv1d(32, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(16),
                nn.GELU(),
                nn.Conv1d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(16),
                nn.GELU(),
                nn.Conv1d(16, 1, kernel_size=1, bias=False)
            )
            self.attn_tau = nn.Parameter(torch.tensor(1.0))

        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, samples)
            if not no_fb_se:
                fb_out = torch.cat([self.conv_alpha(dummy), self.conv_beta(dummy)], dim=1)
                sp_out = self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
            else:
                sp_out = F.elu(self.bn_spat(self.conv_single(dummy)))
            feat_map_dummy = self.sep_conv(self.pool1(sp_out))
            n_ch = feat_map_dummy.shape[1]
            n_t = feat_map_dummy.shape[-1]
            # 统一为 n_ch*n_t + n_ch（无论是否消融注意力）
            self.student_feat_dim = n_ch * n_t + n_ch

        if single_head_adapter:
            total_out = target_eeg_dim + target_tsm_dim
            self.adapter = nn.Sequential(
                nn.Linear(self.student_feat_dim, total_out),
                nn.LayerNorm(total_out),
                nn.ELU()
            )
            self.classifier = nn.Linear(total_out, num_classes)
        else:
            self.adapter_eeg = nn.Sequential(
                nn.Linear(self.student_feat_dim, target_eeg_dim),
                nn.LayerNorm(target_eeg_dim),
                nn.ELU()
            )
            if target_tsm_dim > 0:
                self.adapter_tsm = nn.Sequential(
                    nn.Linear(self.student_feat_dim, target_tsm_dim),
                    nn.LayerNorm(target_tsm_dim),
                    nn.ELU()
                )
            else:
                self.adapter_tsm = None
            self.classifier = nn.Linear(target_eeg_dim + target_tsm_dim, num_classes)

    def forward(self, x, return_features=False):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)

        if not self.no_fb_se:
            fb_out = torch.cat([self.conv_alpha(x), self.conv_beta(x)], dim=1)
            sp_out = self.drop1(self.pool1(
                self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
            ))
        else:
            sp_out = self.drop1(self.pool1(F.elu(self.bn_spat(self.conv_single(x)))))

        feat_map = self.sep_conv(sp_out)                         # [B, 32, 1, T_s]
        flat_feat = feat_map.flatten(start_dim=1)
        feat_seq = feat_map.squeeze(2)                           # [B, 32, T_s]

        if not self.no_student_attn:
            attn_logits = self.temporal_attn(feat_seq).squeeze(1)
            s_attn = F.softmax(attn_logits / self.attn_tau.clamp(min=0.1), dim=-1)
            attn_pooled = (feat_seq * s_attn.unsqueeze(1)).sum(dim=-1)
        else:
            T_s = feat_seq.shape[-1]
            attn_pooled = feat_seq.mean(dim=-1)
            s_attn = torch.ones(flat_feat.shape[0], T_s,
                                device=flat_feat.device) / T_s

        student_features = torch.cat([flat_feat, attn_pooled], dim=1)

        if self.single_head_adapter:
            combined = self.adapter(student_features)
            logits = self.classifier(combined)
            # 拆分汇报，保持接口一致
            feat_eeg = combined[:, :self.target_eeg_dim]
            if self.target_tsm_dim > 0:
                feat_tsm = combined[:, self.target_eeg_dim:]
            else:
                feat_tsm = None
        else:
            feat_eeg = self.adapter_eeg(student_features)
            if self.adapter_tsm is not None:
                feat_tsm = self.adapter_tsm(student_features)
                combined = torch.cat([feat_eeg, feat_tsm], dim=1)
            else:
                feat_tsm = None
                combined = feat_eeg
            logits = self.classifier(combined)

        if return_features:
            return {
                'logits': logits,
                'features_eeg': feat_eeg,
                'features_tsm': feat_tsm,
                'features_all': combined,
                'attn': s_attn
            }
        return logits


# ==========================================
# 消融版蒸馏 Loss
# ==========================================
class RobustKDLossAblation(nn.Module):
    def __init__(self, alpha_logit=GLOBAL_ALPHA_LOGIT,
                 alpha_feat=GLOBAL_ALPHA_FEAT,
                 alpha_attn=GLOBAL_ALPHA_ATTN,
                 kd_T=2.5, conf_thresh=0.7, student_thresh=0.9, tau=0.1,
                 no_gating=False, hard_gating=False,
                 no_dual_feat_kd=False, no_attn_kd=False,
                 bare_student=False):
        super().__init__()
        self.bare_student = bare_student
        self.no_gating = no_gating
        self.hard_gating = hard_gating
        self.no_dual_feat_kd = no_dual_feat_kd
        self.no_attn_kd = no_attn_kd

        if bare_student:
            self.alpha_logit = 0.0
            self.alpha_feat = 0.0
            self.alpha_attn = 0.0
        else:
            self.alpha_logit = alpha_logit
            self.alpha_feat = alpha_feat
            self.alpha_attn = 0.0 if no_attn_kd else alpha_attn

        self.kd_T = kd_T
        self.conf_thresh = conf_thresh
        self.student_thresh = student_thresh
        self.tau = tau

    def _compute_gate(self, s_logits, t_logits, labels):
        with torch.no_grad():
            t_probs = F.softmax(t_logits, dim=1)
            t_conf, t_preds = torch.max(t_probs, dim=1)
            s_probs = F.softmax(s_logits, dim=1)
            s_conf, _ = torch.max(s_probs, dim=1)

            if self.no_gating:
                w = torch.ones(len(labels), device=labels.device)
            elif self.hard_gating:
                mask = (t_preds == labels) & (t_conf > self.conf_thresh)
                w = mask.float()
            else:
                correctness = (t_preds == labels).float()
                gate_t = torch.sigmoid((t_conf - self.conf_thresh) / self.tau)
                gate_s = torch.sigmoid((self.student_thresh - s_conf) / self.tau)
                w = correctness * gate_t * gate_s
        return w

    def forward(self, s_out, labels, t_out):
        s_logits = s_out['logits']
        t_logits = t_out['logits']

        loss_ce = F.cross_entropy(s_logits, labels)
        if self.bare_student:
            return loss_ce

        w = self._compute_gate(s_logits, t_logits, labels)

        if w.sum() > 1e-6:
            # ---- logit KD ----
            s_log_soft = F.log_softmax(s_logits / self.kd_T, dim=1)
            t_soft = F.softmax(t_logits / self.kd_T, dim=1)
            kl_per = F.kl_div(s_log_soft, t_soft, reduction='none').sum(dim=1) * (self.kd_T ** 2)
            loss_logit = (w * kl_per).sum() / (w.sum() + 1e-6)

            # ---- 特征 KD ----
            if self.alpha_feat > 0:
                s_eeg = s_out['features_eeg']
                s_tsm = s_out['features_tsm']
                s_all = s_out['features_all']
                t_eeg = t_out['eeg_feature_map']
                t_tsm = t_out.get('riemann_embedding', None)

                use_dual_head = (
                    (not self.no_dual_feat_kd)
                    and s_tsm is not None
                    and t_tsm is not None
                    and s_tsm.shape[1] == t_tsm.shape[1]
                    and s_eeg.shape[1] == t_eeg.shape[1]
                )

                if use_dual_head:
                    cos_eeg = 1.0 - F.cosine_similarity(s_eeg, t_eeg, dim=1)
                    cos_tsm = 1.0 - F.cosine_similarity(s_tsm, t_tsm, dim=1)
                    loss_feat_eeg = (w * cos_eeg).sum() / (w.sum() + 1e-6)
                    loss_feat_tsm = (w * cos_tsm).sum() / (w.sum() + 1e-6)
                    w_eeg = FEAT_EEG_DIM / (FEAT_EEG_DIM + FEAT_TSM_DIM)
                    w_tsm = FEAT_TSM_DIM / (FEAT_EEG_DIM + FEAT_TSM_DIM)
                    loss_feat = w_eeg * loss_feat_eeg + w_tsm * loss_feat_tsm
                else:
                    # 单头：根据学生 combined 维度选择教师特征
                    if t_tsm is not None and s_all.shape[1] == (t_eeg.shape[1] + t_tsm.shape[1]):
                        t_target = torch.cat([t_eeg, t_tsm], dim=1)
                    elif s_all.shape[1] == t_eeg.shape[1]:
                        t_target = t_eeg
                    else:
                        t_target = None

                    if t_target is not None and s_all.shape[1] == t_target.shape[1]:
                        cos_all = 1.0 - F.cosine_similarity(s_all, t_target, dim=1)
                        loss_feat = (w * cos_all).sum() / (w.sum() + 1e-6)
                    else:
                        loss_feat = torch.tensor(0.0, device=s_logits.device)
            else:
                loss_feat = torch.tensor(0.0, device=s_logits.device)

            # ---- 注意力图 KD ----
            if (self.alpha_attn > 0
                and 'attn_weights' in t_out
                and s_out['attn'] is not None):
                t_attn = t_out['attn_weights']
                s_attn = s_out['attn']
                t_attn_dist = t_attn.mean(dim=1)
                t_attn_dist = t_attn_dist / (t_attn_dist.sum(dim=-1, keepdim=True) + 1e-8)
                s_attn_aligned = F.interpolate(
                    s_attn.unsqueeze(1),
                    size=t_attn_dist.shape[1],
                    mode='linear', align_corners=False
                ).squeeze(1)
                s_attn_aligned = s_attn_aligned / (s_attn_aligned.sum(dim=-1, keepdim=True) + 1e-8)
                kl_attn = F.kl_div(
                    torch.log(s_attn_aligned + 1e-8),
                    t_attn_dist,
                    reduction='none'
                ).sum(dim=1)
                loss_attn = (w * kl_attn).sum() / (w.sum() + 1e-6)
            else:
                loss_attn = torch.tensor(0.0, device=s_logits.device)
        else:
            loss_logit = torch.tensor(0.0, device=s_logits.device)
            loss_feat = torch.tensor(0.0, device=s_logits.device)
            loss_attn = torch.tensor(0.0, device=s_logits.device)

        weight_ce = 1.0 - self.alpha_logit - self.alpha_feat - self.alpha_attn
        return (weight_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


# ==========================================
# 单次消融实验主流程
# ==========================================
def run_ablation_experiment(exp_id, exp_name, flags, device,
                            student_channels=['C3', 'C4']):
    print(f"\n==================================================")
    print(f"🧪 EEG-fMRI 消融实验 [{exp_id}]: {exp_name}")
    print(f"   flags = {flags}")
    print(f"==================================================")

    out_csv = os.path.join(STUDENT_OUT_DIR, f"{exp_id}_{exp_name}.csv")
    with open(out_csv, mode='w', newline='') as f:
        csv.writer(f).writerow([
            'Subject', 'Alpha',
            'Base_Acc',
            'Coverage', 'Sel_Acc', 'FCR', 'Abstain_Total', 'Avg_Set_Size',
            'Cov_Before_Guard', 'Temp_T',
            'ECE_Before', 'ECE_After', 'NLL_Before', 'NLL_After', 'Brier_After',
            'AURC', 'E_AURC',
            'Risk@Cov0.6', 'Risk@Cov0.8', 'Risk@Cov1.0',
            'Calib_Base_Acc', 'Calib_Sel_Acc', 'Guard_Triggered'
        ])

    subject_list = [f"{i:02d}" for i in range(1, 18)]
    success_cnt = 0

    # ---- 解析 flags ----
    no_local_ea = flags.get('no_local_ea', False)
    no_teacher_tsm = flags.get('no_teacher_tsm', False)
    no_fb_se = flags.get('no_fb_se', False)
    single_head_adapter = flags.get('single_head_adapter', False)
    no_student_attn = flags.get('no_student_attn', False)
    no_dual_feat_kd = flags.get('no_dual_feat_kd', False)
    no_attn_kd = flags.get('no_attn_kd', False)
    no_gating = flags.get('no_gating', False)
    hard_gating = flags.get('hard_gating', False)
    bare_student = flags.get('bare_student', False)
    no_temp_scaling = flags.get('no_temp_scaling', False)
    no_abstention = flags.get('no_abstention', False)
    no_conformal_attn = flags.get('no_conformal_attn', False)
    no_cov_guard = flags.get('no_cov_guard', False)
    no_sel_acc_guard = flags.get('no_sel_acc_guard', False)

    if no_student_attn or bare_student:
        no_attn_kd = True
        no_conformal_attn = True

    for subj in subject_list:
        subj_tag = f"Subject{subj}"
        try:
            X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj)
            if X_all is None:
                continue
            y_all = map_labels_to_binary(y_all)

            split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
            teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
            if not os.path.exists(split_path) or not os.path.exists(teacher_path):
                continue

            # ---- 4 路严格划分 ----
            train_blocks, val_blocks, calib_blocks, test_blocks = \
                load_split_4way_from_teacher(split_path)
            ch_indices_stu = get_channel_indices(student_channels, ch_names)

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

            # ---- 局部 EA（消融开关）----
            if not no_local_ea:
                R_inv_sqrt_stu = compute_reference_covariance(X_train_sub_raw)
                X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
                X_calib_sub = apply_alignment(X_calib_sub_raw, R_inv_sqrt_stu).astype(np.float32)
                X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)
            else:
                X_train_sub = X_train_sub_raw.astype(np.float32)
                X_calib_sub = X_calib_sub_raw.astype(np.float32)
                X_test_sub = X_test_sub_raw.astype(np.float32)

            n_chans = X_train_full.shape[1]
            n_samples = X_train_full.shape[2]

            # ---- 训练集黎曼均值（教师 TSM 参考点）----
            covs_train = compute_covariances(X_train_full)
            C_ref = compute_riemann_mean(covs_train)

            # ---- 教师 ----
            teacher = RiemannTangentConformerTeacher(
                n_chans=n_chans, input_window_samples=n_samples
            ).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(C_ref)

            if no_teacher_tsm:
                target_eeg_dim = 128
                target_tsm_dim = 0
            else:
                target_eeg_dim = FEAT_EEG_DIM
                target_tsm_dim = FEAT_TSM_DIM

            # ---- 学生模型 ----
            student = FBCSPLiteNetAblation(
                in_channels=2,
                samples=n_samples,
                no_fb_se=no_fb_se,
                single_head_adapter=single_head_adapter,
                no_student_attn=no_student_attn,
                target_eeg_dim=target_eeg_dim,
                target_tsm_dim=target_tsm_dim,
            ).to(device)

            optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=120, eta_min=1e-5
            )
            criterion_kd = RobustKDLossAblation(
                alpha_logit=GLOBAL_ALPHA_LOGIT,
                alpha_feat=GLOBAL_ALPHA_FEAT,
                alpha_attn=GLOBAL_ALPHA_ATTN,
                kd_T=2.5, conf_thresh=0.7, student_thresh=0.9, tau=0.1,
                no_gating=no_gating,
                hard_gating=hard_gating,
                no_dual_feat_kd=no_dual_feat_kd,
                no_attn_kd=no_attn_kd,
                bare_student=bare_student,
            )

            # ---- 阶段 1：蒸馏训练 ----
            train_loader = DataLoader(
                TensorDataset(
                    torch.tensor(X_train_full),
                    torch.tensor(X_train_sub),
                    torch.tensor(y_all[train_mask], dtype=torch.long)
                ),
                batch_size=32, shuffle=True, num_workers=2, pin_memory=True
            )

            student.train()
            for epoch in range(1, 121):
                if not bare_student and not no_attn_kd:
                    criterion_kd.alpha_attn = GLOBAL_ALPHA_ATTN * min(1.0, epoch / 40.0)

                for x_full, x_sub, y in train_loader:
                    x_full = x_full.to(device)
                    x_sub = x_sub.to(device)
                    y = y.to(device)
                    optimizer.zero_grad()
                    with torch.no_grad():
                        t_out = teacher(x_full, return_all=True)
                    s_out = student(x_sub, return_features=True)
                    loss = criterion_kd(s_out, y, t_out)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    optimizer.step()
                scheduler.step()

            # ---- 重载教师用于 conformal ----
            del teacher
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            teacher = RiemannTangentConformerTeacher(
                n_chans=n_chans, input_window_samples=n_samples
            ).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(C_ref)

            student.eval()

            # ---- 阶段 2：温度校准 ----
            if not no_temp_scaling:
                calib_loader = DataLoader(
                    TensorDataset(
                        torch.tensor(X_calib_sub),
                        torch.tensor(y_all[calib_mask], dtype=torch.long)
                    ),
                    batch_size=64, shuffle=False
                )
                scaler = TemperatureScaler(student)
                best_T = scaler.fit(calib_loader, device)
                best_T = max(best_T, 0.05)
            else:
                best_T = 1.0

            # ---- 阶段 3：conformal + 安全防护 + 全指标 ----
            def collect_outputs(X_full, X_sub):
                s_logits_l, s_eeg_l, s_tsm_l, s_attn_l = [], [], [], []
                t_logits_l, t_eeg_l, t_tsm_l, t_attn_l = [], [], [], []
                loader = DataLoader(
                    TensorDataset(torch.tensor(X_full), torch.tensor(X_sub)),
                    batch_size=64, shuffle=False
                )
                with torch.no_grad():
                    for x_full, x_sub in loader:
                        x_full = x_full.to(device)
                        x_sub = x_sub.to(device)
                        t_out = teacher(x_full, return_all=True)
                        s_out = student(x_sub, return_features=True)
                        s_logits_l.append(s_out['logits'].cpu())
                        s_eeg_l.append(s_out['features_eeg'].cpu())
                        if s_out['features_tsm'] is not None:
                            s_tsm_l.append(s_out['features_tsm'].cpu())
                        s_attn_l.append(s_out['attn'].cpu())
                        t_logits_l.append(t_out['logits'].cpu())
                        t_eeg_l.append(t_out['eeg_feature_map'].cpu())
                        t_tsm_l.append(t_out['riemann_embedding'].cpu())
                        t_attn_l.append(t_out['attn_weights'].cpu())
                return (torch.cat(s_logits_l), torch.cat(s_eeg_l),
                        torch.cat(s_tsm_l) if len(s_tsm_l) > 0 else None,
                        torch.cat(s_attn_l),
                        torch.cat(t_logits_l), torch.cat(t_eeg_l),
                        torch.cat(t_tsm_l), torch.cat(t_attn_l))

            calib_y = torch.tensor(y_all[calib_mask], dtype=torch.long)
            (s_c_logits, s_c_eeg, s_c_tsm, s_c_attn,
             t_c_logits, t_c_eeg, t_c_tsm, t_c_attn) = \
                collect_outputs(X_calib_full, X_calib_sub)

            test_y = torch.tensor(y_all[test_mask], dtype=torch.long)
            (s_t_logits, s_t_eeg, s_t_tsm, s_t_attn,
             t_t_logits, t_t_eeg, t_t_tsm, t_t_attn) = \
                collect_outputs(X_test_full, X_test_sub)

            # ---- 校准指标 ----
            m_before = compute_calibration_metrics(s_t_logits, test_y, temperature=1.0)
            m_after = compute_calibration_metrics(s_t_logits, test_y, temperature=best_T)

            # ---- 基础指标（不依赖 alpha）----
            test_probs = F.softmax(
                s_t_logits.float() / max(best_T, 0.05), dim=1
            ).numpy()
            test_preds = np.argmax(test_probs, axis=1)
            y_test_np = test_y.numpy()
            base_acc = accuracy_score(y_test_np, test_preds)

            aurc = compute_aurc(test_probs, test_preds, y_test_np)
            e_aurc = compute_e_aurc(test_probs, test_preds, y_test_np)
            risk_06 = compute_risk_at_coverage(test_probs, test_preds, y_test_np, 0.6)
            risk_08 = compute_risk_at_coverage(test_probs, test_preds, y_test_np, 0.8)
            risk_10 = compute_risk_at_coverage(test_probs, test_preds, y_test_np, 1.0)

            # ---- 无拒判 ----
            if no_abstention:
                cov = 1.0
                s_acc = base_acc
                fcr = 1.0 - base_acc
                with open(out_csv, mode='a', newline='') as f:
                    csv.writer(f).writerow([
                        subj, MAIN_ALPHA, base_acc,
                        cov, s_acc, fcr, 0.0, 1.0,
                        1.0, best_T,
                        m_before['ECE'], m_after['ECE'],
                        m_before['NLL'], m_after['NLL'], m_after['Brier'],
                        aurc, e_aurc,
                        risk_06, risk_08, risk_10,
                        0.0, 0.0, 0
                    ])
                success_cnt += 1
                continue

            # ---- 特征对（维度自适应）----
            s_c_feats, t_c_feats = build_conformal_feature_pair(
                s_c_eeg, s_c_tsm, t_c_eeg, t_c_tsm
            )
            s_t_feats, t_t_feats = build_conformal_feature_pair(
                s_t_eeg, s_t_tsm, t_t_eeg, t_t_tsm
            )

            if no_conformal_attn:
                s_c_attn_use = torch.ones_like(s_c_attn) / s_c_attn.shape[-1]
                s_t_attn_use = torch.ones_like(s_t_attn) / s_t_attn.shape[-1]
            else:
                s_c_attn_use = s_c_attn
                s_t_attn_use = s_t_attn

            # ---- 多 alpha conformal ----
            for alpha in ALPHA_LIST:
                conformal = TeacherStudentConformalPredictor(
                    alpha=alpha, n_classes=2,
                    w_kl=0.3, w_cos=0.3,
                    w_attn=0.0 if no_conformal_attn else 0.3
                )
                conformal.fit(s_c_logits, t_c_logits, s_c_feats, t_c_feats,
                              s_c_attn_use, t_c_attn, calib_y, temperature=best_T)

                calib_preds, calib_abstain, _ = conformal.predict(
                    s_c_logits, t_c_logits, s_c_feats, t_c_feats,
                    s_c_attn_use, t_c_attn, temperature=best_T
                )
                calib_accept = ~calib_abstain.numpy()
                calib_preds_np = calib_preds.numpy()
                calib_y_np = calib_y.numpy()
                calib_base_acc = accuracy_score(calib_y_np, calib_preds_np)
                if calib_accept.sum() > 0:
                    calib_sel_acc = accuracy_score(
                        calib_y_np[calib_accept], calib_preds_np[calib_accept]
                    )
                else:
                    calib_sel_acc = calib_base_acc

                preds, abstain_mask, set_sizes = conformal.predict(
                    s_t_logits, t_t_logits, s_t_feats, t_t_feats,
                    s_t_attn_use, t_t_attn, temperature=best_T
                )
                cov_before_guard = float((~abstain_mask.numpy()).mean())

                accept_mask = apply_safety_guard_ablation(
                    test_probs, preds.numpy(), abstain_mask.numpy(),
                    target_min_coverage=0.80,
                    calib_sel_acc=calib_sel_acc,
                    calib_base_acc=calib_base_acc,
                    no_cov_guard=no_cov_guard,
                    no_sel_acc_guard=no_sel_acc_guard
                )

                preds_np = preds.numpy()
                b_acc = accuracy_score(y_test_np, preds_np)
                cov = float(accept_mask.mean())
                if accept_mask.sum() > 0:
                    s_acc = accuracy_score(y_test_np[accept_mask], preds_np[accept_mask])
                else:
                    s_acc = b_acc
                fcr = (1.0 - s_acc) * cov if cov > 0 else 0.0
                abstain_total = 1.0 - cov
                avg_set_size = float(set_sizes.numpy().mean())

                guard_triggered = 0
                if not no_sel_acc_guard and calib_sel_acc < calib_base_acc:
                    guard_triggered = 2
                elif not no_cov_guard and cov_before_guard < 0.80:
                    guard_triggered = 1

                with open(out_csv, mode='a', newline='') as f:
                    csv.writer(f).writerow([
                        subj, alpha, b_acc,
                        cov, s_acc, fcr, abstain_total, avg_set_size,
                        cov_before_guard, best_T,
                        m_before['ECE'], m_after['ECE'],
                        m_before['NLL'], m_after['NLL'], m_after['Brier'],
                        aurc, e_aurc,
                        risk_06, risk_08, risk_10,
                        calib_base_acc, calib_sel_acc, guard_triggered
                    ])

            success_cnt += 1

        except Exception as e:
            print(f"  ⚠️ {subj_tag} 处理出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"  ✅ EEG-fMRI 消融实验 [{exp_id}] 完成，成功 {success_cnt} 个被试")


# ==========================================
# 主控入口
# ==========================================
def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(STUDENT_OUT_DIR, exist_ok=True)

    ablation_experiments = [
        # ---- 单模块消融 ----
        # ("single01_no_local_ea",         {"no_local_ea": True}),
        # ("single02_no_teacher_tsm",      {"no_teacher_tsm": True}),
        # ("single03_no_fb_se",            {"no_fb_se": True}),
        # ("single04_single_head_adapter", {"single_head_adapter": True}),
        # ("single05_no_dual_feat_kd",     {"no_dual_feat_kd": True}),
        # ("single06_no_student_attn",     {"no_student_attn": True}),
        # ("single07_no_attn_kd",          {"no_attn_kd": True}),
        # ("single08_no_gating",           {"no_gating": True}),
        # ("single09_hard_gating",         {"hard_gating": True}),
        # ("single10_bare_student",        {"bare_student": True}),
        # ("single11_no_temp_scaling",     {"no_temp_scaling": True}),
        # ("single12_no_abstention",       {"no_abstention": True}),
        # ("single13_no_conformal_attn",   {"no_conformal_attn": True}),
        # ("single14_no_cov_guard",        {"no_cov_guard": True}),
        # ("single15_no_sel_acc_guard",    {"no_sel_acc_guard": True}),

        # ---- 组合消融 ----
        # ("comb01_geo_module", {
        #     "no_local_ea": True,
        #     "no_teacher_tsm": True,
        # }),
        # ("comb02_student_arch_module", {
        #     "no_fb_se": True,
        #     "single_head_adapter": True,
        #     "no_student_attn": True,
        # }),
        # ("comb03_attn_consistency_module", {
        #     "no_student_attn": True,
        #     "no_attn_kd": True,
        #     "no_conformal_attn": True,
        # }),
        # ("comb04_distill_module", {
        #     "no_dual_feat_kd": True,
        #     "no_attn_kd": True,
        #     "no_gating": True,
        # }),
        ("comb05_deploy_safety_module", {
            "no_temp_scaling": True,
            "no_cov_guard": True,
            "no_sel_acc_guard": True,
        }),
        ("comb06_full_ablation", {
            "no_local_ea": True,
            "no_teacher_tsm": True,
            "no_fb_se": True,
            "single_head_adapter": True,
            "no_student_attn": True,
            "no_dual_feat_kd": True,
            "no_attn_kd": True,
            "no_gating": True,
            "bare_student": True,
            "no_temp_scaling": True,
            "no_abstention": True,
        }),
    ]

    print("==================================================")
    print(f"🚀 EEG-fMRI 消融实验（重构版）| 共 {len(ablation_experiments)} 项")
    print(f"   单模块：{sum(1 for x in ablation_experiments if x[0].startswith('single'))} 项")
    print(f"   组合：{sum(1 for x in ablation_experiments if x[0].startswith('comb'))} 项")
    print(f"   多 alpha 评估: {ALPHA_LIST}")
    print("==================================================")

    for idx, (exp_name, flags) in enumerate(ablation_experiments, start=1):
        run_ablation_experiment(f"exp{idx:02d}", exp_name, flags, device)

    print("\n" + "=" * 70)
    print("🏁 EEG-fMRI 消融实验全部执行完毕！")
    print(f"   输出目录: {STUDENT_OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()