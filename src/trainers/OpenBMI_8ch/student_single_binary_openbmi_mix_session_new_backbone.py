#!/usr/bin/env python3
"""
OpenBMI 学生蒸馏与部署测试脚本 (rev2, 8 通道核心运动导联版)

修改清单与其他两组 rev2 完全一致：
  P1  5 路划分：温度标定用 calibT，共形标定用 calibCP（原版共用 calib，覆盖率保证失效）
  P2  MondrianConformalRejector（类条件共形 p 值 + 目标风险反解 τ），
      AURC / Risk@Cov 改由连续不可接受度 C = 1 - p_ŷ 计算，与拒判器同源
  P3  训练期 KD 分量审计（KDAudit，逐 epoch 落盘 CSV）
  P4  学生端 8 通道 → 8 虚拟通道；教师目录独立（原版与双通道版共用目录且
      motor_indices 不同（6 vs 8），权重/ split 互相覆盖、LEM 语义错配）

刻意保留未改：AdaptiveMarginKDLoss 的原始逻辑（含 weight.sum() 硬开关），
以便诊断结果与旧实验直接对照。创新点重设计在第 2 步进行。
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

from teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    expand_runs_to_blocks, compute_reference_covariance, apply_alignment, set_seed,
    assign_blocks, BLOCK_STRATEGY, CHUNKS_PER_CLASS,
    load_or_make_split_5way, split_blocks_to_masks, check_split_balance,
    load_split_5way, TemperatureScaler,
    compute_calibration_metrics,
    MondrianConformalRejector, DeploymentConformalPredictor,
    compute_covariances, compute_riemann_mean,
    matrix_log_euclidean,
    compute_aurc_from_score, compute_risk_at_cov,
    KDAudit, format_audit, STUDENT_CHANNELS_8, N_VIRTUAL_CHANNELS,
    MOTOR_CHANNELS_8, MOTOR_CHANNELS_6,
    # ---- rev2 第 2 步新增 ----
    SubspacePrincipalDirections, log_euclidean_subspace_distance,
    ReliabilitySelectiveDistillLoss, distill_signal_report,
)

DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_teacher_62ch_8motor"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_student_8ch"

FEAT_EEG_DIM = 128

# ---- rev2 第 2 步超参 ----
# 8 通道版的输入秩上限是 8，但学生只有 8 个导联且需要与教师共享子空间；
# 取 k=2 与双通道版保持一致，保证"三组方法论统一"且 LEM 距离可达。
N_SUBSPACE_DIM = 2
T_EFF_MIN = 1.0
T_EFF_MAX = 4.0
BASE_WEIGHT = 0.2
TAU_CONF = 0.7
# 教师电机导联集合：'6' → FC3,C3,CP3,FC4,C4,CP4；'8' → 另加 Cz,CPz
MOTOR_CHANNEL_SET = '8'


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
            nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * y.expand_as(x)


class VirtualRiemannAdapter(nn.Module):
    """
    CRMA 学生侧几何头（8 通道版）。

    原实现用 `Conv1d(8→8)` 做 8×8 协方差再做 LEM —— 实测 eff_rank 只有 6.0~6.9，
    与教师 8 导联满秩之间仍有不可达残差（lem_dist ≈ 10.8）。

    新实现直接在 **输入 8 通道**上算迹归一化协方差，再由
    `SubspacePrincipalDirections` 把教师投影到同一 top-k 子空间（k=2），
    两侧同为 k×k，距离可达且与学生/教师导联数解耦。
    """

    def __init__(self, in_channels=8, virtual_channels=N_VIRTUAL_CHANNELS, debug=False,
                 min_eig=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.virtual_channels = virtual_channels      # 仅保留兼容性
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
    def __init__(self, in_channels=8, num_classes=2, samples=1000,
                 F1=16, D=2, dropout_rate=0.35, use_rvrd=True, use_attn=True,
                 virtual_channels=N_VIRTUAL_CHANNELS, rvrd_debug=False):
        super().__init__()
        self.in_channels = in_channels
        self.use_rvrd = use_rvrd
        self.use_attn = use_attn

        if self.use_rvrd:
            self.rvrd_adapter = VirtualRiemannAdapter(
                in_channels=in_channels, virtual_channels=virtual_channels, debug=rvrd_debug)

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
            nn.BatchNorm2d(32), nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate))

        if self.use_attn:
            self.temporal_attn = nn.Sequential(
                nn.Conv1d(32, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(16), nn.GELU(),
                nn.Conv1d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(16), nn.GELU(),
                nn.Conv1d(16, 1, kernel_size=1, bias=False))
            self.attn_tau = nn.Parameter(torch.tensor(1.0))

        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_channels, samples)
            fb_out = torch.cat([self.conv_alpha(dummy), self.conv_beta(dummy)], dim=1)
            sp_out = self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
            feat_map_dummy = self.sep_conv(self.pool1(sp_out))
            n_ch, n_t = feat_map_dummy.shape[1], feat_map_dummy.shape[-1]
            self.student_feat_dim = n_ch * n_t + n_ch if self.use_attn else n_ch * n_t

        self.adapter_eeg = nn.Sequential(
            nn.Linear(self.student_feat_dim, FEAT_EEG_DIM),
            nn.LayerNorm(FEAT_EEG_DIM), nn.ELU())
        self.classifier = nn.Linear(FEAT_EEG_DIM, num_classes)

    def forward(self, x, return_features=False):
        log_cov_s = self.rvrd_adapter(x) if self.use_rvrd else None

        x_in = x.unsqueeze(1) if x.dim() == 3 else x
        fb_out = torch.cat([self.conv_alpha(x_in), self.conv_beta(x_in)], dim=1)
        sp_out = self.drop1(self.pool1(
            self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))))
        feat_map = self.sep_conv(sp_out)
        flat_feat = feat_map.flatten(start_dim=1)

        if self.use_attn:
            feat_seq = feat_map.squeeze(2)
            attn_logits = self.temporal_attn(feat_seq).squeeze(1)
            s_attn = F.softmax(attn_logits / self.attn_tau.clamp(min=0.1), dim=-1)
            student_features = torch.cat(
                [flat_feat, (feat_seq * s_attn.unsqueeze(1)).sum(dim=-1)], dim=1)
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
    """⚠️ 原始实现，刻意保留（含 weight.sum() 硬开关）；新增 last_loss_dict 供审计。"""

    def __init__(self, alpha_ce=0.35, alpha_logit=0.35, alpha_riemann=0.20,
                 alpha_feat=0.05, alpha_attn=0.05, base_T=2.0,
                 use_crld=True, use_margin_gate=True):
        super().__init__()
        self.alpha_ce, self.alpha_logit = alpha_ce, alpha_logit
        self.alpha_riemann, self.alpha_feat, self.alpha_attn = alpha_riemann, alpha_feat, alpha_attn
        self.base_T = base_T
        self.use_crld, self.use_margin_gate = use_crld, use_margin_gate
        self.ce = nn.CrossEntropyLoss()
        self.last_loss_dict = {}

    def forward(self, s_out, labels, t_out):
        s_logits, s_eeg = s_out['logits'], s_out['features_eeg']
        s_log_cov, s_attn = s_out['s_log_cov'], s_out['attn']
        t_logits, t_eeg = t_out['logits'], t_out['eeg_feature_map']
        t_motor_log_cov, t_attn = t_out['motor_log_cov'], t_out['attn_weights']

        loss_ce = self.ce(s_logits, labels)

        with torch.no_grad():
            t_probs = F.softmax(t_logits, dim=1)
            s_probs = F.softmax(s_logits, dim=1)
            b_idx = torch.arange(labels.size(0), device=labels.device)
            t_correct_prob = t_probs[b_idx, labels]
            s_correct_prob = s_probs[b_idx, labels]
            t_preds = torch.argmax(t_probs, dim=1)

            if self.use_margin_gate:
                weight = (t_preds == labels).float() * torch.clamp(
                    t_correct_prob - s_correct_prob, min=0.0)
            else:
                weight = torch.ones(labels.size(0), device=labels.device)

            if self.use_crld:
                entropy = -torch.sum(t_probs * torch.log(t_probs + 1e-8), dim=1)
                dynamic_T = self.base_T * (1.0 + entropy).unsqueeze(1)
            else:
                dynamic_T = torch.ones(labels.size(0), 1, device=labels.device) * self.base_T

        if weight.sum() > 1e-6:
            kl_per = F.kl_div(F.log_softmax(s_logits / dynamic_T, dim=1),
                              F.softmax(t_logits / dynamic_T, dim=1),
                              reduction='none').sum(dim=1, keepdim=True) * (dynamic_T ** 2)
            loss_logit = (weight.unsqueeze(1) * kl_per).sum() / (weight.sum() + 1e-6)

            if s_log_cov is not None and t_motor_log_cov is not None and self.alpha_riemann > 0:
                loss_riemann = (weight * torch.norm(
                    s_log_cov - t_motor_log_cov, p='fro', dim=(-2, -1))).sum() / (
                    weight.sum() + 1e-6)
            else:
                loss_riemann = torch.tensor(0.0, device=s_logits.device)

            loss_feat = (weight * (1.0 - F.cosine_similarity(s_eeg, t_eeg, dim=1))).sum() / (
                weight.sum() + 1e-6)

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
            'ce': float(loss_ce.detach()), 'logit': float(loss_logit.detach()),
            'riemann': float(loss_riemann.detach()), 'feat': float(loss_feat.detach()),
            'attn': float(loss_attn.detach())}

        return (self.alpha_ce * loss_ce + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


@torch.no_grad()
def _collect_logits(model, loader, device, expect_two=False):
    outs = []
    for batch in loader:
        x = batch[1] if expect_two else batch[0]
        outs.append(model(x.to(device)).cpu())
    return torch.cat(outs)


def run_pipeline(ablation_flags=None, exp_tag="Full_FLiDA", subjects=None,
                 epochs=150, device=None, out_dir=None, teacher_dir=None,
                 audit=True, verbose=True, data_root=DATA_ROOT,
                 motor_channel_set=None, block_strategy=BLOCK_STRATEGY,
                 chunks_per_class=CHUNKS_PER_CLASS):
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
    header = ['Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR',
              'AURC_C', 'E_AURC_C', 'Risk@Cov0.6_C', 'Risk@Cov0.8_C',
              'Alpha_nominal', 'Risk_target', 'Tau', 'CalibCov_nominal',
              'CalibCov_actual', 'CalibRisk_actual', 'CalibCov_at_tau',
              'ConformalMode', 'UsePooled', 'Old_AvgSetSize', 'Base_Acc_argmax',
              'MeanMaxProb_T', 'N_calib_used', 'N_pooled', 'MinClassN',
              'N_calibT', 'N_calibCP', 'N_test', 'Temp_T', 'ECE_Before', 'ECE_After']
    audit_path = os.path.join(out_dir, f"kd_audit_{exp_tag}.csv")
    audit_header = ['Subject', 'Epoch', 'w_zero_frac', 'gate_skipped_frac', 'w_mean',
                    'T_mean', 'T_min', 'T_max', 'loss_ce',
                    'loss_logit', 'loss_riemann', 'loss_feat', 'loss_attn',
                    'nz_logit', 'nz_riemann', 'nz_feat', 'nz_attn',
                    'teacher_acc', 'student_acc', 'pred_overlap', 'feat_cosine']

    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(header)
    if audit:
        with open(audit_path, mode='w', newline='') as f:
            csv.writer(f).writerow(audit_header)

    n_ch_stu = len(STUDENT_CHANNELS_8)
    ch_indices_stu = get_channel_indices(STUDENT_CHANNELS_8)
    if subjects is None:
        subjects = [f"{i:03d}" for i in range(1, 55)]

    print(f"\n==================================================")
    print(f"🚀 OpenBMI 学生 rev2 (8 通道) [{exp_tag}] | 设备: {device}")
    print(f"   RVRD={use_rvrd}, Attn={use_attn}, CRLD={use_crld}, "
          f"RSD={use_rsd}, CRMA={use_crma}, CRLD={use_crld}, "
          f"Attn={use_attn}, Bare={bare_student}")
    print(f"   学生导联({n_ch_stu}): {STUDENT_CHANNELS_8} | epochs={epochs} | "
          f"被试数={len(subjects)}")
    print("==================================================")

    success_cnt = 0
    for subj in subjects:
        subj_tag = f"S{subj}"
        try:
            X_all, y_all, run_all = load_subject_data(data_root, subj)
            if X_all is None:
                continue
        except Exception as e:
            print(f"   [skip] {subj_tag} 读取失败: {e}")
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(teacher_dir, f"split_{subj_tag}.npz")
        teacher_path = os.path.join(teacher_dir, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(split_path) or not os.path.exists(teacher_path):
            print(f"   [skip] {subj_tag} 缺少教师产物")
            continue

        if verbose:
            print(f"\n[{subj_tag}] 数据划分:")
        # rev2 第 1.5 步：优先复用教师产物，但先做**每类**校验；不可用则当场重建。
        masks, blocks, split_info = load_or_make_split_5way(
            split_path, y_all, run_all, min_per_class=12, verbose=verbose,
            strategy=block_strategy, chunks_per_class=chunks_per_class)
        block_all = assign_blocks(run_all, y_all, strategy=block_strategy,
                                  chunks_per_class=chunks_per_class)
        if split_info['regenerated']:
            print(f"   [split] ⚠️ {subj_tag} 使用**重建后**的划分；"
                  f"教师必须用同一套划分重训，否则师生样本集不一致。")
        problems, table = check_split_balance(y_all, block_all, blocks, min_per_class=12)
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

        # 学生局部 8x8 欧氏对齐 (EA)
        R_inv_sqrt_stu = compute_reference_covariance([X_train_sub_raw])
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibT_sub = apply_alignment(X_calibT_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibCP_sub = apply_alignment(X_calibCP_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        teacher = None
        projector = None
        if not bare_student:
            C_ref = compute_riemann_mean(compute_covariances(X_train_full))
            teacher = RiemannTangentConformerTeacher(
                n_chans=X_train_full.shape[1], input_window_samples=X_train_full.shape[2],
                motor_channels=motor_channels).to(device)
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
            teacher.tsm.set_reference(C_ref)

            # ---- CRMA：训练集上估计教师电机 LEM 的共享主子空间 ----
            n_motor = len(motor_channels)
            log_covs = []
            with torch.no_grad():
                for i in range(0, len(X_train_full), 32):
                    xb = torch.tensor(X_train_full[i:i + 32]).to(device)
                    log_covs.append(teacher.tsm(xb)[1].cpu())
            log_covs = torch.cat(log_covs)
            projector = SubspacePrincipalDirections(
                motor_indices=get_channel_indices(motor_channels), n_motor=n_motor,
                subspace_dim=min(N_SUBSPACE_DIM, n_motor)).fit(log_covs).to(device)
            if verbose:
                ang = projector.principal_angles(log_covs.to(device))
                print(f"   [CRMA] 教师电机导联({n_motor})={motor_channels} | "
                      f"共享子空间 k={projector.subspace_dim}")
                print(f"   [CRMA] 教师 LEM 谱={projector.spectrum_report()}")
                print(f"   [CRMA] 主方向夹角余弦={np.round(ang, 4)} (越接近 1 越好)")

        n_train = len(X_train_full)
        train_bs = min(32, n_train)
        drop_last = (n_train > train_bs) and (n_train % train_bs == 1)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_full), torch.tensor(X_train_sub),
                          torch.tensor(y_all[masks['train']], dtype=torch.long)),
            batch_size=train_bs, shuffle=True, drop_last=drop_last)

        student = FBCSPLiteNet(in_channels=n_ch_stu, samples=X_train_sub.shape[2],
                               use_rvrd=use_rvrd, use_attn=use_attn,
                               virtual_channels=N_VIRTUAL_CHANNELS).to(device)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1),
                                                              eta_min=1e-6)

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
                    loss = F.cross_entropy(student(x_sub), y)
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
                        round(s['pred_overlap'], 4), round(s['feat_cosine'], 4)])
                if verbose and (epoch + 1) in (1, 5, 10, 20, 40):
                    print(f"   [epoch {epoch+1}]")
                    print(format_audit(s))

        # ---------------- 阶段 2：温度标定（calibT） ----------------
        student.eval()
        calibt_bs = max(8, min(64, len(X_calibT_sub)))
        calibt_loader = DataLoader(
            TensorDataset(torch.tensor(X_calibT_sub),
                          torch.tensor(y_all[masks['calibT']], dtype=torch.long)),
            batch_size=calibt_bs, shuffle=False)
        scaler = TemperatureScaler(student)
        best_T = max(scaler.fit(calibt_loader, device), 0.05)

        # ---------------- 阶段 3：共形标定（calibCP） ----------------
        calibcp_y = torch.tensor(y_all[masks['calibCP']], dtype=torch.long)
        s_c_logits = _collect_logits(student, DataLoader(
            TensorDataset(torch.tensor(X_calibCP_sub)),
            batch_size=max(8, min(64, len(X_calibCP_sub))), shuffle=False), device)

        # rev2 第 2 步：coverage 模式给出真实的标称覆盖率（α=0.10 → 目标 90%），
        # 并靠 shrink_lambda/prior_n0 抵抗小标定集（D5 实测 calibCP 每类仅约 30 trial）。
        conformal = MondrianConformalRejector(alpha=0.10, n_classes=2, mode='coverage',
                                              shrink_lambda=0.5, prior_n0=40.0)
        conformal.fit(s_c_logits, calibcp_y, temperature=best_T)
        conformal_diag = conformal.report()

        old_conformal = DeploymentConformalPredictor(alpha=0.10, n_classes=2)
        old_conformal.fit(s_c_logits, calibcp_y, temperature=best_T)

        # ---------------- 阶段 4：测试集推理（纯 8 通道） ----------------
        s_t_logits = _collect_logits(student, DataLoader(
            TensorDataset(torch.tensor(X_test_sub)), batch_size=64, shuffle=False), device)
        test_y = torch.tensor(y_all[masks['test']], dtype=torch.long)

        m_before = compute_calibration_metrics(s_t_logits, test_y, temperature=1.0)
        m_after = compute_calibration_metrics(s_t_logits, test_y, temperature=best_T)

        preds, abstain_mask, C_score = conformal.predict(s_t_logits, temperature=best_T)
        preds_np, y_test_np = preds.astype(np.int64), test_y.numpy()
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
        mean_maxp = float(F.softmax(s_t_logits / best_T, dim=1).max(dim=1).values.mean())

        print(f"   [{subj_tag}] Base={b_acc*100:.2f}% | Sel={s_acc*100:.2f}% (Cov={cov*100:.2f}%) "
              f"| τ={conformal.tau:.4f} {conformal.mode} pooled={conformal.use_pooled} "
              f"| calibCov={conformal_diag.get('calib_cov', float('nan')):.3f} "
              f"calibRisk={conformal_diag.get('calib_risk', float('nan')):.3f} "
              f"| T={best_T:.3f} | n_test={len(y_test_np)} n_calibCP={len(calibcp_y)} "
              f"({conformal_diag.get('class_counts')})")

        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                subj, b_acc, cov, s_acc, fcr,
                aurc, e_aurc, risk_06, risk_08,
                conformal.alpha, conformal.risk_target, conformal.tau,
                1.0 - conformal.alpha,
                conformal_diag.get('calib_cov'), conformal_diag.get('calib_risk'),
                conformal_diag.get('calib_cov_at_tau'), conformal.mode,
                int(conformal.use_pooled), float(old_sets.numpy().mean()), base_acc_argmax,
                mean_maxp, conformal_diag.get('n_calib_used'), conformal_diag.get('n_pooled'),
                conformal_diag.get('min_class_n'),
                int(masks['calibT'].sum()), int(masks['calibCP'].sum()),
                int(masks['test'].sum()), best_T, m_before['ECE'], m_after['ECE']])
        success_cnt += 1

    print(f"\n✅ OpenBMI 8 通道实验 [{exp_tag}] 结束，有效被试 {success_cnt}")
    print(f"   指标: {csv_path}")
    if audit:
        print(f"   KD 审计: {audit_path}")
    return csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--flags', type=str, default='',
                        help='no_rvrd,no_rsd,no_crma,no_crld,no_attn,bare_student')
    parser.add_argument('--tag', type=str, default=None)
    parser.add_argument('--subjects', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--out_dir', type=str, default=STUDENT_OUT_DIR)
    parser.add_argument('--teacher_dir', type=str, default=TEACHER_CKPT_DIR)
    parser.add_argument('--motor_channels', type=str, default=MOTOR_CHANNEL_SET,
                        choices=['6', '8'],
                        help="教师电机导联集合，必须与教师权重匹配（默认 '8'）")
    parser.add_argument('--data_root', type=str, default=DATA_ROOT)
    parser.add_argument('--no_audit', action='store_true')
    args = parser.parse_args()

    flags, tag_parts = {}, []
    for f in (args.flags.split(',') if args.flags else []):
        f = f.strip()
        if f:
            flags[f] = True
            tag_parts.append(f)
    exp_tag = args.tag or ('Full_FLiDA' if not tag_parts else '_'.join(tag_parts))
    subjects = ([f"{int(s):03d}" for s in args.subjects.split(',')]
                if args.subjects else None)

    run_pipeline(ablation_flags=flags, exp_tag=exp_tag, subjects=subjects,
                 epochs=args.epochs, out_dir=args.out_dir, teacher_dir=args.teacher_dir,
                 audit=not args.no_audit, data_root=args.data_root,
                 motor_channel_set=args.motor_channels)


if __name__ == "__main__":
    main()
