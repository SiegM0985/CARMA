#!/usr/bin/env python3
"""
WBCIC-SHU 学生蒸馏与部署测试脚本 (rev2)

本版改动（第 0 步诊断 + 第 1 步协议修复）：

【协议修复】
  P1. 5 路划分：温度标定用 calibT，共形标定用 calibCP，二者分离。
      原实现两者共用 calib，破坏 split-conformal 的 exchangeability —— 这是
      "名义 α=0.10 却只接收 39%" 的直接原因。
  P2. 拒判器换成 MondrianConformalRejector（类条件共形 p 值 + 目标风险反解 τ），
      输出连续不可接受度 C = 1 - p_ŷ；AURC / Risk@Cov 改由 C 计算（与拒判器同源），
      不再使用与拒判器脱耦的 argmax 置信度。
  P3. 训练期 KD 分量审计（KDAudit，默认开启），逐 epoch 落盘 CSV：
      w=0 比例、整体跳过比例、T_i、四项蒸馏损失是否真的非零。
      这是验证"蒸馏完全没起作用"假设的关键证据。
  P4. 教师目录独立（不再与 OpenBMI 共用）。

【刻意保留未改的算法】
  AdaptiveMarginKDLoss 的原始逻辑一字未动（含 weight.sum() 硬开关），
  以便本版跑出的诊断结果与你的旧结果可直接对照。创新点重设计在第 2 步进行。

用法：
  python student_single_binary_new_backbone_wo_EA.py                    # 主实验
  python student_single_binary_new_backbone_wo_EA.py --flags no_margin  # 复现旧消融
  python student_single_binary_new_backbone_wo_EA.py --subjects 001,007 --epochs 40
"""

import os
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

from teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
from wbcic_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    compute_reference_covariance, apply_alignment, set_seed,
    load_split_5way, TemperatureScaler,
    load_or_make_split_5way, split_blocks_to_masks, check_split_balance,
    compute_calibration_metrics,
    MondrianConformalRejector, DeploymentConformalPredictor,
    compute_covariances, compute_riemann_mean,
    matrix_log_euclidean,
    compute_aurc_from_score, compute_risk_at_cov,
    KDAudit, format_audit,
    MOTOR_CHANNELS_6, MOTOR_CHANNELS_8,
    # ---- rev2 第 2 步新增 ----
    SubspacePrincipalDirections, log_euclidean_subspace_distance,
    ReliabilitySelectiveDistillLoss, distill_signal_report,
)

DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_rev2_teacher_58ch"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_rev2_student"

FEAT_EEG_DIM = 128

# ---- rev2 第 2 步超参 ----
N_SUBSPACE_DIM = 2        # 共享主子空间维数 k（= 2 通道学生的固有秩，使 LEM 距离可达）
T_EFF_MIN = 1.0           # 教师不确定 → 软化下限
T_EFF_MAX = 4.0           # 教师确定   → 锐化上限（几何插值，调制幅度 ≈4×）
BASE_WEIGHT = 0.2         # RSD 非坍缩基数项 β
TAU_CONF = 0.7            # 教师可靠度阈值
# 教师电机导联集合：'6' → FC3,C3,CP3,FC4,C4,CP4；'8' → 另加 Cz,CPz
MOTOR_CHANNEL_SET = '6'


def motor_channels_for(channel_set):
    channel_set = str(channel_set)
    if channel_set == '6':
        return list(MOTOR_CHANNELS_6)
    if channel_set == '8':
        return list(MOTOR_CHANNELS_8)
    raise ValueError(f"MOTOR_CHANNEL_SET 只能是 '6' 或 '8'，收到 {channel_set!r}")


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


class VirtualRiemannAdapter(nn.Module):
    """
    CRMA 学生侧几何头（替换原 RVRD 的 6×6 秩亏升维）。

    原实现 `Conv1d(2→6)` 升维后算 6×6 协方差，秩恒 ≤2（WBCIC 实测 eff_rank
    = 2.00/1.95/2.00），与教师 6 导联满秩之间约 60% 的 LEM 距离**结构上不可达**。
    新实现直接在 2 通道上算迹归一化协方差 → LEM → 2×2；教师侧用
    `SubspacePrincipalDirections` 投影到同一 2 维子空间，两侧同尺寸、距离可达。
    """

    def __init__(self, in_channels=2, virtual_channels=6, debug=False, min_eig=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.virtual_channels = virtual_channels      # 仅保留兼容性，不再使用
        self.debug = debug
        self.min_eig = float(min_eig)
        self.last_debug = None

    def forward(self, x):
        x_in = x.squeeze(1) if x.dim() == 4 else x
        c = x_in.shape[1]
        x_c = x_in - x_in.mean(dim=-1, keepdim=True)
        cov = torch.matmul(x_c, x_c.transpose(-2, -1)) / (x_in.shape[-1] - 1)
        cov = (cov + cov.transpose(-2, -1)) / 2.0
        trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
        cov_norm = cov / trace * c + self.min_eig * torch.eye(
            c, device=x_in.device, dtype=x_in.dtype).unsqueeze(0)

        if self.debug:
            with torch.no_grad():
                ev = torch.clamp(torch.linalg.eigvalsh(cov_norm.double()), min=0.0).flip(-1)
                ev_norm = ev / (ev.sum(dim=-1, keepdim=True) + 1e-12)
                cum = torch.cumsum(ev_norm, dim=-1)
                self.last_debug = {
                    'eff_rank': float(((cum < 0.99).sum(dim=-1).float() + 1.0).mean()),
                    'eig_full': ev_norm.mean(dim=0).cpu().numpy(),
                    'cond_mean': float((ev[:, 0] / (ev[:, -1] + 1e-12)).mean())}
        return matrix_log_euclidean(cov_norm, eps=self.min_eig)


class FBCSPLiteNet(nn.Module):
    def __init__(self, in_channels=2, num_classes=2, samples=1000,
                 F1=16, D=2, dropout_rate=0.35, use_rvrd=True, use_attn=True,
                 rvrd_debug=False):
        super().__init__()
        self.in_channels = in_channels
        self.use_rvrd = use_rvrd
        self.use_attn = use_attn

        if self.use_rvrd:
            self.rvrd_adapter = VirtualRiemannAdapter(
                in_channels=in_channels, virtual_channels=6, debug=rvrd_debug)

        self.conv_alpha = nn.Conv2d(1, F1 // 2, (1, 64), padding=(0, 32), bias=False)
        self.conv_beta = nn.Conv2d(1, F1 // 2, (1, 32), padding=(0, 16), bias=False)
        self.bn_fb = nn.BatchNorm2d(F1)

        self.spatial_conv = nn.Conv2d(F1, F1 * D, (in_channels, 1), groups=F1, bias=False)
        self.bn_spat = nn.BatchNorm2d(F1 * D)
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

        if self.use_attn:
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
            fb_out = torch.cat([self.conv_alpha(dummy), self.conv_beta(dummy)], dim=1)
            sp_out = self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
            feat_map_dummy = self.sep_conv(self.pool1(sp_out))
            n_ch = feat_map_dummy.shape[1]
            n_t = feat_map_dummy.shape[-1]
            self.student_feat_dim = n_ch * n_t + n_ch if self.use_attn else n_ch * n_t

        self.adapter_eeg = nn.Sequential(
            nn.Linear(self.student_feat_dim, FEAT_EEG_DIM),
            nn.LayerNorm(FEAT_EEG_DIM),
            nn.ELU()
        )
        self.classifier = nn.Linear(FEAT_EEG_DIM, num_classes)

    def forward(self, x, return_features=False):
        log_cov_s = self.rvrd_adapter(x) if self.use_rvrd else None

        x_in = x.unsqueeze(1) if x.dim() == 3 else x
        fb_out = torch.cat([self.conv_alpha(x_in), self.conv_beta(x_in)], dim=1)
        sp_out = self.drop1(self.pool1(
            self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
        ))
        feat_map = self.sep_conv(sp_out)
        flat_feat = feat_map.flatten(start_dim=1)

        if self.use_attn:
            feat_seq = feat_map.squeeze(2)
            attn_logits = self.temporal_attn(feat_seq).squeeze(1)
            s_attn = F.softmax(attn_logits / self.attn_tau.clamp(min=0.1), dim=-1)
            attn_pooled = (feat_seq * s_attn.unsqueeze(1)).sum(dim=-1)
            student_features = torch.cat([flat_feat, attn_pooled], dim=1)
        else:
            s_attn = None
            student_features = flat_feat

        feat_eeg = self.adapter_eeg(student_features)
        logits = self.classifier(feat_eeg)

        if return_features:
            return {'logits': logits, 'features_eeg': feat_eeg,
                    's_log_cov': log_cov_s, 'attn': s_attn}
        return logits


class AdaptiveMarginKDLoss(nn.Module):
    """
    ⚠️ 本版刻意保留原始实现（含 weight.sum() 硬开关）。
    新增：loss_dict 回传各分量，供 KDAudit 统计。
    已知问题（诊断目标）：
      - weight 饱和归零时，四项蒸馏损失被整体跳过（gate 关闭）
      - kl_per * T_i^2 使 KD 梯度随 T_i 单调放大，方向与直觉相反
    """

    def __init__(self, alpha_ce=0.35, alpha_logit=0.35, alpha_riemann=0.20,
                 alpha_feat=0.05, alpha_attn=0.05, base_T=2.0,
                 use_crld=True, use_margin_gate=True):
        super().__init__()
        self.alpha_ce = alpha_ce
        self.alpha_logit = alpha_logit
        self.alpha_riemann = alpha_riemann
        self.alpha_feat = alpha_feat
        self.alpha_attn = alpha_attn
        self.base_T = base_T
        self.use_crld = use_crld
        self.use_margin_gate = use_margin_gate
        self.ce = nn.CrossEntropyLoss()
        self.last_loss_dict = {}

    def forward(self, s_out, labels, t_out):
        s_logits = s_out['logits']
        s_eeg = s_out['features_eeg']
        s_log_cov = s_out['s_log_cov']
        s_attn = s_out['attn']

        t_logits = t_out['logits']
        t_eeg = t_out['eeg_feature_map']
        t_motor_log_cov = t_out['motor_log_cov']
        t_attn = t_out['attn_weights']

        loss_ce = self.ce(s_logits, labels)

        with torch.no_grad():
            t_probs = F.softmax(t_logits, dim=1)
            s_probs = F.softmax(s_logits, dim=1)
            b_idx = torch.arange(labels.size(0), device=labels.device)
            t_correct_prob = t_probs[b_idx, labels]
            s_correct_prob = s_probs[b_idx, labels]
            t_preds = torch.argmax(t_probs, dim=1)

            if self.use_margin_gate:
                margin = torch.clamp(t_correct_prob - s_correct_prob, min=0.0)
                weight = (t_preds == labels).float() * margin
            else:
                weight = torch.ones(labels.size(0), device=labels.device)

            if self.use_crld:
                entropy = -torch.sum(t_probs * torch.log(t_probs + 1e-8), dim=1)
                dynamic_T = self.base_T * (1.0 + entropy).unsqueeze(1)
            else:
                dynamic_T = torch.ones(labels.size(0), 1, device=labels.device) * self.base_T

        if weight.sum() > 1e-6:
            s_log_soft = F.log_softmax(s_logits / dynamic_T, dim=1)
            t_soft = F.softmax(t_logits / dynamic_T, dim=1)
            kl_per = F.kl_div(s_log_soft, t_soft, reduction='none').sum(dim=1, keepdim=True) * (dynamic_T ** 2)
            loss_logit = (weight.unsqueeze(1) * kl_per).sum() / (weight.sum() + 1e-6)

            if s_log_cov is not None and t_motor_log_cov is not None and self.alpha_riemann > 0:
                lem_dist = torch.norm(s_log_cov - t_motor_log_cov, p='fro', dim=(-2, -1))
                loss_riemann = (weight * lem_dist).sum() / (weight.sum() + 1e-6)
            else:
                loss_riemann = torch.tensor(0.0, device=s_logits.device)

            cos_eeg = 1.0 - F.cosine_similarity(s_eeg, t_eeg, dim=1)
            loss_feat = (weight * cos_eeg).sum() / (weight.sum() + 1e-6)

            if s_attn is not None and t_attn is not None and self.alpha_attn > 0:
                t_attn_dist = t_attn.mean(dim=1)
                t_attn_dist = t_attn_dist / (t_attn_dist.sum(dim=-1, keepdim=True) + 1e-8)
                s_attn_aligned = F.interpolate(
                    s_attn.unsqueeze(1), size=t_attn_dist.shape[1],
                    mode='linear', align_corners=False).squeeze(1)
                s_attn_aligned = s_attn_aligned / (s_attn_aligned.sum(dim=-1, keepdim=True) + 1e-8)
                kl_attn = F.kl_div(torch.log(s_attn_aligned + 1e-8), t_attn_dist,
                                   reduction='none').sum(dim=1)
                loss_attn = (weight * kl_attn).sum() / (weight.sum() + 1e-6)
            else:
                loss_attn = torch.tensor(0.0, device=s_logits.device)
        else:
            loss_logit = torch.tensor(0.0, device=s_logits.device)
            loss_riemann = torch.tensor(0.0, device=s_logits.device)
            loss_feat = torch.tensor(0.0, device=s_logits.device)
            loss_attn = torch.tensor(0.0, device=s_logits.device)

        self.last_loss_dict = {
            'ce': float(loss_ce.detach()),
            'logit': float(loss_logit.detach()),
            'riemann': float(loss_riemann.detach()),
            'feat': float(loss_feat.detach()),
            'attn': float(loss_attn.detach()),
        }

        return (self.alpha_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


@torch.no_grad()
def _collect_logits(model, loader, device, expect_two=False):
    outs = []
    for batch in loader:
        x = batch[1] if expect_two else batch[0]
        outs.append(model(x.to(device)).cpu())
    return torch.cat(outs)


def run_pipeline(ablation_flags=None, exp_tag="Full_FLiDA",
                 subjects=None, epochs=150, device=None,
                 out_dir=None, teacher_dir=None, audit=True, verbose=True,
                 motor_channel_set=None):
    if ablation_flags is None:
        ablation_flags = {}
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = out_dir or STUDENT_OUT_DIR
    teacher_dir = teacher_dir or TEACHER_CKPT_DIR
    channel_set = str(motor_channel_set or MOTOR_CHANNEL_SET)
    motor_channels = motor_channels_for(channel_set)

    use_rvrd = not ablation_flags.get('no_rvrd', False)
    use_attn = not ablation_flags.get('no_attn', False)
    use_crld = not ablation_flags.get('no_crld', False)
    bare_student = ablation_flags.get('bare_student', False)
    # rev2 第 2 步：新消融开关（向后兼容 no_margin → use_rsd=False）
    use_rsd = not (ablation_flags.get('no_rsd', False) or
                   ablation_flags.get('no_margin', False))
    use_crma = not ablation_flags.get('no_crma', False)

    set_seed(42)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, f"student_evaluation_{exp_tag}.csv")
    header = [
        'Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR',
        # --- rev2: 基于共形 p 值的连续不可接受度 C ---
        'AURC_C', 'E_AURC_C', 'Risk@Cov0.6_C', 'Risk@Cov0.8_C',
        # --- rev2: 共形拒判器状态 ---
        'Alpha_nominal', 'Risk_target', 'Tau', 'CalibCov_nominal',
        'CalibCov_actual', 'CalibRisk_actual', 'CalibCov_at_tau',
        'ConformalMode', 'UsePooled',
        # --- 旧拒判器对照 ---
        'Old_AvgSetSize', 'Base_Acc_argmax', 'MeanMaxProb_T',
        # --- 标定集规模 ---
        'N_calib_used', 'N_pooled', 'MinClassN',
        'N_calibT', 'N_calibCP', 'N_test',
        # --- 校准 ---
        'Temp_T', 'ECE_Before', 'ECE_After',
    ]
    audit_path = os.path.join(out_dir, f"kd_audit_{exp_tag}.csv")
    audit_header = ['Subject', 'Epoch', 'w_zero_frac', 'gate_skipped_frac', 'w_mean',
                    'T_mean', 'T_min', 'T_max', 'loss_ce',
                    'loss_logit', 'loss_riemann', 'loss_feat', 'loss_attn',
                    'nz_logit', 'nz_riemann', 'nz_feat', 'nz_attn',
                    'teacher_acc', 'student_acc', 'pred_overlap', 'feat_cosine',
                    # ---- rev2 第 2 步：RSD/CRMA 实际生效指标 ----
                    'rsd_w_mean', 'rsd_w_cv', 'T_eff_mean', 'T_eff_min', 'T_eff_max',
                    'rel_mean', 'rel_below_tau', 'feat_shape_mismatch']

    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(header)
    if audit:
        with open(audit_path, mode='w', newline='') as f:
            csv.writer(f).writerow(audit_header)

    student_channels = ['C3', 'C4']
    ch_indices_stu = get_channel_indices(student_channels)
    if subjects is None:
        subjects = [f"{i:03d}" for i in range(1, 52)]
    print(f"\n==================================================")
    print(f"🚀 WBCIC 学生 rev2 [{exp_tag}] | 设备: {device}")
    print(f"   RVRD={use_rvrd}, RSD={use_rsd}, CRMA={use_crma}, "
          f"CRLD={use_crld}, Attn={use_attn}, Bare={bare_student}")
    print(f"   学生导联: {student_channels} | epochs={epochs} | 被试数={len(subjects)}")
    print(f"==================================================")

    success_cnt = 0

    for subj in subjects:
        subj_tag = f"sub-{subj}"
        X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj)
        if X_all is None:
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(teacher_dir, f"split_{subj_tag}.npz")
        teacher_path = os.path.join(teacher_dir, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(split_path) or not os.path.exists(teacher_path):
            print(f"   [skip] {subj_tag} 缺少教师产物 (split/ckpt)")
            continue

        if verbose:
            print(f"\n[{subj_tag}] 数据划分:")
        # rev2 第 1.5 步：优先复用教师产物，但先做**每类**校验；不可用则当场重建
        masks, blocks, split_info = load_or_make_split_5way(
            split_path, y_all, run_all, run_all, min_per_class=12, verbose=verbose)
        if split_info['regenerated']:
            print(f"   [split] ⚠️ {subj_tag} 使用**重建后**的划分；"
                  f"教师必须用同一套划分重训，否则师生样本集不一致。")
        problems, table = check_split_balance(y_all, run_all, blocks, min_per_class=12)
        if problems:
            print(f"   [skip] {subj_tag} 划分每类样本不足: {'; '.join(problems)}")
            continue
        if verbose:
            for k, v in table.items():
                print(f"   [split] {k:8s}: {v[0]:4d} trial | 类 {v[1]:3d}/{v[2]:3d}")

        X_train_full = X_all[masks['train']].astype(np.float32)
        X_calibT_full = X_all[masks['calibT']].astype(np.float32) if masks['calibT'].sum() else None
        X_calibCP_full = X_all[masks['calibCP']].astype(np.float32)
        X_test_full = X_all[masks['test']].astype(np.float32)

        X_train_sub_raw = X_train_full[:, ch_indices_stu, :]
        X_calibCP_sub_raw = X_calibCP_full[:, ch_indices_stu, :]
        X_test_sub_raw = X_test_full[:, ch_indices_stu, :]
        X_calibT_sub_raw = (X_calibT_full[:, ch_indices_stu, :]
                            if X_calibT_full is not None else X_calibCP_sub_raw)

        R_inv_sqrt_stu = compute_reference_covariance(X_train_sub_raw)
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibT_sub = apply_alignment(X_calibT_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibCP_sub = apply_alignment(X_calibCP_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        teacher = None
        projector = None
        if not bare_student:
            teacher = RiemannEEGConformerTeacher(
                n_chans=58, motor_channels=motor_channels).to(device)
            try:
                teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            except RuntimeError as e:
                raise RuntimeError(
                    f"[{subj_tag}] 教师权重与当前电机导联配置不匹配（当前 "
                    f"MOTOR_CHANNEL_SET={channel_set}, {len(motor_channels)} 导联）。"
                    f"请改用匹配的 --motor_channels，或重训教师。原始错误: {e}") from e
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            covs_train = compute_covariances(X_train_full)
            C_ref = compute_riemann_mean(covs_train)
            teacher.tsm.set_reference(C_ref)

            # ---- CRMA：训练集上估计教师电机 LEM 的共享主子空间 ----
            motor_ch = list(motor_channels)
            n_motor = len(motor_ch)
            log_covs = []
            with torch.no_grad():
                for i in range(0, len(X_train_full), 64):
                    xb = torch.tensor(X_train_full[i:i + 64]).to(device)
                    log_covs.append(teacher.tsm(xb)[1].cpu())
            log_covs = torch.cat(log_covs)
            projector = SubspacePrincipalDirections(
                motor_indices=get_channel_indices(motor_ch), n_motor=n_motor,
                subspace_dim=min(N_SUBSPACE_DIM, n_motor)).fit(log_covs).to(device)
            if verbose:
                ang = projector.principal_angles(log_covs.to(device))
                print(f"   [CRMA] 教师电机导联={motor_ch} (d={n_motor}) | "
                      f"共享子空间 k={projector.subspace_dim}")
                print(f"   [CRMA] 教师 LEM 谱={projector.spectrum_report()}")
                print(f"   [CRMA] 主方向夹角余弦={np.round(ang, 4)} (越接近 1 越好)")

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_full), torch.tensor(X_train_sub),
                          torch.tensor(y_all[masks['train']], dtype=torch.long)),
            batch_size=min(64, len(X_train_full)), shuffle=True)

        student = FBCSPLiteNet(in_channels=2, samples=X_train_sub.shape[2],
                               use_rvrd=use_rvrd, use_attn=use_attn).to(device)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)

        criterion_kd = None
        if not bare_student:
            # rev2 第 2 步：RSD + CRMA-LEM + 几何插值温度
            criterion_kd = ReliabilitySelectiveDistillLoss(
                projector=projector if use_crma else None,
                use_rsd=use_rsd, use_crld=use_crld, use_crma=use_crma,
                alpha_ce=0.5, alpha_logit=0.3,
                alpha_riemann=0.15 if use_rvrd else 0.0,
                alpha_feat=0.05, alpha_attn=0.05 if use_attn else 0.0,
                base_T=2.0, T_min=T_EFF_MIN, T_max=T_EFF_MAX,
                base_weight=BASE_WEIGHT, tau_conf=TAU_CONF)

        student.train()
        for epoch in range(epochs):
            if criterion_kd is not None and use_attn:
                criterion_kd.alpha_attn = 0.05 * min(1.0, (epoch + 1) / 50.0)

            audit_epoch = KDAudit() if (audit and criterion_kd is not None) else None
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
                    if audit_epoch is not None:
                        audit_epoch.update(s_out, y, t_out, criterion_kd.last_loss_dict)
                loss.backward()
                optimizer.step()
            scheduler.step()

            if audit_epoch is not None:
                s = audit_epoch.summary()
                rs = getattr(criterion_kd, 'last_stats', {}) or {}
                with open(audit_path, mode='a', newline='') as f:
                    csv.writer(f).writerow([
                        subj, epoch + 1,
                        round(s['w_zero_frac'], 4), round(s['gate_skipped_frac'], 4),
                        round(s['w_mean'], 5), round(s['T_mean'], 4),
                        round(s['T_range'][0], 4), round(s['T_range'][1], 4),
                        round(s['ce'], 4),
                        round(s['loss_mean']['logit'], 4), round(s['loss_mean']['riemann'], 4),
                        round(s['loss_mean']['feat'], 4), round(s['loss_mean']['attn'], 4),
                        round(s['loss_nonzero_frac']['logit'], 3),
                        round(s['loss_nonzero_frac']['riemann'], 3),
                        round(s['loss_nonzero_frac']['feat'], 3),
                        round(s['loss_nonzero_frac']['attn'], 3),
                        round(s['teacher_acc'], 4), round(s['student_acc'], 4),
                        round(s['pred_overlap'], 4), round(s['feat_cosine'], 4),
                        # ---- rev2 第 2 步：RSD/CRMA 实际生效指标 ----
                        round(rs.get('w_mean', np.nan), 5),
                        round(rs.get('w_cv', np.nan), 4),
                        round(rs.get('T_eff_mean', np.nan), 4),
                        round(rs.get('T_eff_min', np.nan), 4),
                        round(rs.get('T_eff_max', np.nan), 4),
                        round(rs.get('rel_mean', np.nan), 4),
                        round(rs.get('rel_below_tau', np.nan), 4),
                        round(rs.get('feat_shape_mismatch', np.nan), 1)])
                if verbose and (epoch + 1) in (1, 5, 10, 20, 40):
                    print(f"   [epoch {epoch+1}]")
                    print(format_audit(s))
                    if criterion_kd is not None:
                        print(distill_signal_report(criterion_kd))

        # ---------------- 阶段 2：温度标定（只用 calibT） ----------------
        student.eval()
        calibt_loader = DataLoader(
            TensorDataset(torch.tensor(X_calibT_sub),
                          torch.tensor(y_all[masks['calibT']], dtype=torch.long)),
            batch_size=min(64, len(X_calibT_sub)), shuffle=False)
        scaler = TemperatureScaler(student)
        best_T = max(scaler.fit(calibt_loader, device), 0.05)

        # ---------------- 阶段 3：共形标定（只用 calibCP） ----------------
        calibcp_y = torch.tensor(y_all[masks['calibCP']], dtype=torch.long)
        s_c_logits = _collect_logits(student, DataLoader(
            TensorDataset(torch.tensor(X_calibCP_sub)), batch_size=64, shuffle=False), device)

        # rev2 第 2 步：coverage 模式给出真实标称覆盖率（α=0.10 → 目标 90%），
        # 并用 shrink_lambda/prior_n0 抵抗小标定集。
        conformal = MondrianConformalRejector(alpha=0.10, n_classes=2, mode='coverage',
                                              shrink_lambda=0.5, prior_n0=40.0)
        conformal.fit(s_c_logits, calibcp_y, temperature=best_T)
        conformal_diag = conformal.report()

        # 旧拒判器（对照）
        old_conformal = DeploymentConformalPredictor(alpha=0.10, n_classes=2)
        old_conformal.fit(s_c_logits, calibcp_y, temperature=best_T)

        # ---------------- 阶段 4：测试集推理（纯 2 通道） ----------------
        test_loader_stu = DataLoader(TensorDataset(torch.tensor(X_test_sub)),
                                     batch_size=64, shuffle=False)
        s_t_logits = _collect_logits(student, test_loader_stu, device)
        test_y = torch.tensor(y_all[masks['test']], dtype=torch.long)

        m_before = compute_calibration_metrics(s_t_logits, test_y, temperature=1.0)
        m_after = compute_calibration_metrics(s_t_logits, test_y, temperature=best_T)

        preds, abstain_mask, C_score = conformal.predict(s_t_logits, temperature=best_T)
        preds_np = preds.astype(np.int64)
        y_test_np = test_y.numpy()
        accept_mask = ~abstain_mask

        b_acc = accuracy_score(y_test_np, preds_np)
        cov = float(accept_mask.mean())
        s_acc = (accuracy_score(y_test_np[accept_mask], preds_np[accept_mask])
                 if accept_mask.sum() > 0 else b_acc)
        fcr = (1.0 - s_acc) * cov if cov > 0 else 0.0

        aurc, e_aurc = compute_aurc_from_score(C_score, preds_np, y_test_np)
        risk_06 = compute_risk_at_cov(C_score, preds_np, y_test_np, target_cov=0.6)
        risk_08 = compute_risk_at_cov(C_score, preds_np, y_test_np, target_cov=0.8)

        old_preds, _, old_sets = old_conformal.predict(s_t_logits, temperature=best_T)
        base_acc_argmax = accuracy_score(y_test_np, old_preds.numpy())

        print(f"   [{subj_tag}] Base={b_acc*100:.2f}% | Sel={s_acc*100:.2f}% "
              f"(Cov={cov*100:.2f}%) | τ={conformal.tau:.4f} mode={conformal.mode} "
              f"pooled={conformal.use_pooled} | calibCov={conformal_diag.get('calib_cov', float('nan')):.3f} "
              f"calibRisk={conformal_diag.get('calib_risk', float('nan')):.3f} | "
              f"T={best_T:.3f} | n_test={len(y_test_np)} "
              f"({int(np.bincount(y_test_np, minlength=2)[0])}/{int(np.bincount(y_test_np, minlength=2)[1])}) "
              f"| n_calibCP={len(calibcp_y)}")

        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                subj, b_acc, cov, s_acc, fcr,
                aurc, e_aurc, risk_06, risk_08,
                conformal.alpha, conformal.risk_target, conformal.tau,
                1.0 - conformal.alpha,
                conformal_diag.get('calib_cov'),
                conformal_diag.get('calib_risk'),
                conformal_diag.get('calib_cov_at_tau'),
                conformal.mode, int(conformal.use_pooled),
                float(old_sets.numpy().mean()), base_acc_argmax,
                float(F.softmax(s_t_logits / best_T, dim=1).max(dim=1).values.mean()),
                conformal_diag.get('n_calib_used'), conformal_diag.get('n_pooled'),
                conformal_diag.get('min_class_n'),
                int(masks['calibT'].sum()), int(masks['calibCP'].sum()),
                int(masks['test'].sum()),
                best_T, m_before['ECE'], m_after['ECE']])

        success_cnt += 1

    print(f"\n✅ WBCIC 实验 [{exp_tag}] 结束，有效被试 {success_cnt}")
    print(f"   指标: {csv_path}")
    if audit:
        print(f"   KD 审计: {audit_path}")
    return csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--flags', type=str, default='',
                        help='逗号分隔：no_rvrd,no_rsd,no_crma,no_crld,no_attn,bare_student')
    parser.add_argument('--tag', type=str, default=None)
    parser.add_argument('--subjects', type=str, default=None, help='如 001,002,007')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--out_dir', type=str, default=STUDENT_OUT_DIR)
    parser.add_argument('--teacher_dir', type=str, default=TEACHER_CKPT_DIR)
    parser.add_argument('--motor_channels', type=str, default=MOTOR_CHANNEL_SET,
                        choices=['6', '8'],
                        help="教师电机导联集合，必须与教师权重匹配（默认 '6'）")
    parser.add_argument('--no_audit', action='store_true')
    args = parser.parse_args()

    flags = {}
    tag_parts = []
    if args.flags:
        for f in args.flags.split(','):
            f = f.strip()
            if not f:
                continue
            flags[f] = True
            tag_parts.append(f)
    exp_tag = args.tag or ('Full_FLiDA' if not tag_parts else '_'.join(tag_parts))

    subjects = ([f"{int(s):03d}" for s in args.subjects.split(',')]
                if args.subjects else None)

    run_pipeline(ablation_flags=flags, exp_tag=exp_tag, subjects=subjects,
                 epochs=args.epochs, out_dir=args.out_dir,
                 teacher_dir=args.teacher_dir, audit=not args.no_audit,
                 motor_channel_set=args.motor_channels)


if __name__ == "__main__":
    main()
