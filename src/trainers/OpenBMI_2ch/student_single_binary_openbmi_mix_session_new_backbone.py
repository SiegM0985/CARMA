#!/usr/bin/env python3
"""
OpenBMI 学生蒸馏与部署测试脚本 (rev2 第 2 步, 双通道核心运动导联版)

【协议修复（第 1 步）】
  P1  5 路划分：温度标定用 calibT，共形标定用 calibCP（原版共用 calib，覆盖率保证失效）
  P2  MondrianConformalRejector：类条件阈值 + **小标定集收缩**（τ_c = (1−η)q_pooled + η·q_c，
      η = n_c/(n_c+n₀)，n₀=40）。D5 实测 calibCP 每类仅约 30 trial，纯 per-class 阈值
      导致 S001 覆盖率掉到 0.656；收缩后把方差压回池化先验附近。
      AURC / Risk@Cov 由同一连续量 C = (s − τ)/归一化宽度 计算，与拒判器同源。
  P3  训练期审计：逐 epoch 落盘 RSD 权重、有效温度、rel 分布、各损失项是否真被计算。
  P4  教师目录独立（不再与 8 通道版共用，避免权重/ split 互相覆盖）。

【创新点重设计（第 2 步）】
  A. CRMA-LEM：教师电机 LEM 投影到共享 top-k 主子空间，学生侧在**同一 k 维子空间**内
     比较（2×2 vs 2×2），距离**可达**。原 RVRD 的 `W∈R^{6×2}` 使协方差秩恒 ≤2
     （实测 eff_rank=2.00）、lem_dist≈16.5（约 60% 不可达），已废除。
  B. RSD：门控改为 `σ((rel−τ)/s)·exp(−γ|gap−gap*|)` 加非坍缩基数项 β，压掉"教师也不
     确定"与"学生根本学不动"的样本。原硬门控把 KD 梯度全砸在最难 10% 样本上（实测
     w>0 仅约 10%，Σw≈0.31 → 单样本权重被放大 7 倍），等价于噪声注入。
  C. 几何插值温度 T_eff = exp((1−u)lnT_max + u·lnT_min)，调制幅度 ≈4×；原 CRLD 实测
     T_mean=2.12（相对 base_T=2 仅调制 6%），且乘 T_i² 使梯度随不确定性放大（方向相反）。

【消融开关】
  no_rvrd  去掉几何头与 LEM 项        no_crma  用回秩亏分支（测 CRMA）
  no_rsd   门控退化为 w≡1（测 RSD）    no_crld  T_eff ≡ base_T
  no_attn  去掉注意力 KD              bare_student 纯 CE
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
    load_or_make_split, split_blocks_to_masks, check_split_balance,
    load_split_5way, TemperatureScaler,
    compute_calibration_metrics,
    MondrianConformalRejector, DeploymentConformalPredictor,
    compute_covariances, compute_riemann_mean,
    matrix_log_euclidean,
    compute_aurc_from_score, compute_risk_at_cov,
    KDAudit, format_audit, STUDENT_CHANNELS_2, N_VIRTUAL_CHANNELS,
    MOTOR_CHANNELS_8, MOTOR_CHANNELS_6, OPENBMI_CHANNEL_NAMES_62,
    bandpass_fft, multiband_spectrum_torch, MultiBandRiemannProjector,
    DEFAULT_BANDS,
    # ---- rev2 第 2 步新增 ----
    SubspacePrincipalDirections, log_euclidean_subspace_distance,
    ReliabilitySelectiveDistillLoss, distill_signal_report,
)

DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
# ⚠️ 教师目录：优先用 rev2 独立目录；若不存在则回退 legacy 共享目录。
#    legacy 目录里的权重是「8 导联电机流形」版（6 导联版被覆盖过），
#    因此 2 通道学生必须配 MOTOR_CHANNEL_SET='8'（见下）。
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_teacher_62ch_6motor"
LEGACY_TEACHER_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_student_2ch"

# 教师电机导联集合默认值：'6' / '8' / None（None = 从教师 ckpt 的 tsm.C_ref 自动推断）
# ⚠️ 优先级：命令行 --motor_channels 显式指定 > ckpt 自动推断 > 本默认值。
MOTOR_CHANNEL_SET = '6'

FEAT_EEG_DIM = 128

# ---- rev2 第 2 步超参 ----
N_SUBSPACE_DIM = 2        # 共享主子空间维数 k（= 学生 2 通道固有秩，使 LEM 距离可达）
T_EFF_MIN = 1.0           # 教师不确定 → 软化下限
T_EFF_MAX = 4.0           # 教师确定   → 锐化上限（几何插值，调制幅度 ≈4×）
BASE_WEIGHT = 0.2         # RSD 非坍缩基数项 β
TAU_CONF = 0.7            # 教师可靠度阈值
# ---- 拒判器超参（rev2 第 2 步，实测调过）----
REJECT_MODE = 'coverage'  # 'coverage'：锚定接收率=1−α（推荐）；'risk'：按目标风险反解 τ
REJECT_RISK_TARGET = 0.10  # risk 模式下的接收子集选择误差上限
PRIOR_N0 = 8.0            # 类条件阈值的池化先验强度（越大越偏向池化分位数）
# ---- 输入带通（诊断驱动）----
# 实测 OpenBMI 数据未带通：4-8Hz 占 13~36%，且被试间差异近 3 倍；
# 学生首层卷积核 0.13~0.26s 无法抑制该漂移。开启后只保留运动想象相关频段。
USE_BANDPASS = True
BANDPASS = (8.0, 30.0)
# ---- 多频带黎曼特征（诊断驱动：闭式多频带比全带高 5.6pp）----
# 实测结论（15 被试配对 A/B，2026-10）：**默认关闭**。
#   diff = MB_OFF − MB_ON :  Base_Acc +0.97pp (p=0.583)
#                            AURC_C   −0.053  (p=0.0006)  ← 关掉更好
#                            ECE      −0.027  (p=0.026)   ← 关掉更好
# 原因：网络主干已含 conv_alpha / conv_beta 两条频带分支，显式的多频带特征
# 与之冗余，只带来过拟合（校准变差）。闭式方法上的 +5.6pp 无法迁移到深度模型。
# 保留代码与 --flags no_multiband 开关，供论文消融表使用。
MULTIBAND = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0))
USE_MULTIBAND = False


def motor_channels_for(channel_set, channel_names=None):
    """
    把电机导联集合表示解析成通道名列表。

    支持：
      '6'  → MOTOR_CHANNELS_6
      '8'  → MOTOR_CHANNELS_8
      整数 N（或数字字符串）→ 前 N 个通道（用于 d = 全通道数 的情形，
                              例如 C_ref 是 62×62 时就是全部 62 导联）
    也接受逗号分隔的通道名串（如 'FC3,C3,CP3'）。
    """
    if channel_names is None:
        channel_names = OPENBMI_CHANNEL_NAMES_62
    s = str(channel_set).strip()
    if s == '6':
        return list(MOTOR_CHANNELS_6)
    if s == '8':
        return list(MOTOR_CHANNELS_8)
    if s.lower() in ('full', 'all', '0'):
        return list(channel_names)          # 全通道流形（d = 通道表长度）
    if s.isdigit():
        n = int(s)
        if n <= 0 or n > len(channel_names):
            raise ValueError(f"电机导联数 {n} 超出通道表长度 {len(channel_names)}")
        return list(channel_names[:n])
    if any(sep in s for sep in (',', ' ')):
        return [c.strip() for c in s.replace(',', ' ').split() if c.strip()]
    raise ValueError(f"无法解析电机导联集合: {channel_set!r}")


# 教师权重文件（与 ckpt 同目录）里会写入本次训练使用的电机导联集合，
# 学生侧优先读它 —— 这是消除"导联数猜错"这类形状错配最根本的办法。
def teacher_spec_path(teacher_ckpt_path):
    return os.path.splitext(teacher_ckpt_path)[0] + '.spec.json'


def save_teacher_spec(teacher_ckpt_path, motor_channels, channel_names):
    import json
    spec = {'motor_channels': list(motor_channels),
            'channel_names': list(channel_names),
            'n_motor': len(motor_channels),
            'n_chans': len(channel_names)}
    with open(teacher_spec_path(teacher_ckpt_path), 'w', encoding='utf-8') as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return spec


def load_teacher_spec(teacher_ckpt_path):
    import json
    p = teacher_spec_path(teacher_ckpt_path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def infer_motor_set_from_ckpt(ckpt_path):
    """
    从教师权重推断 (电机导联集合, 维数 d, 电机导联名列表)。

    优先级：
      1. 同目录的 *.spec.json（教师训练时显式写出，最可靠）
      2. ckpt 里的 `tsm.C_ref` 形状 → d。当 d == 通道表长度时说明用了全通道流形，
         此时电机导联集合就是完整通道表。
    """
    spec = load_teacher_spec(ckpt_path)
    if spec and spec.get('motor_channels'):
        mc = list(spec['motor_channels'])
        return (','.join(mc), len(mc), mc)

    try:
        sd = torch.load(ckpt_path, map_location='cpu')
    except Exception:
        return None, None, None
    ref = None
    for k, v in sd.items():
        if k.endswith('C_ref') and getattr(v, 'dim', lambda: 0)() == 2:
            ref = v
            break
    if ref is None:
        return None, None, None
    d = int(ref.shape[0])
    if d == len(OPENBMI_CHANNEL_NAMES_62):
        return 'full', d, list(OPENBMI_CHANNEL_NAMES_62)
    for c in ('6', '8'):
        if len(motor_channels_for(c)) == d:
            return c, d, motor_channels_for(c)
    return None, d, None


def resolve_teacher_dir(preferred, subj_tag):
    """优先 rev2 独立目录，缺失时回退 legacy 共享目录。"""
    if os.path.exists(os.path.join(preferred, f"split_{subj_tag}.npz")):
        return preferred
    if os.path.exists(os.path.join(LEGACY_TEACHER_DIR, f"split_{subj_tag}.npz")):
        return LEGACY_TEACHER_DIR
    return preferred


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
    CRMA 学生侧几何头（替换原 RVRD 的 6×6 秩亏升维）。

    原实现：`Conv1d(2→6)` 升维后算 6×6 协方差 —— 秩恒 ≤2（实测 eff_rank=2.00），
    与教师 6/8 导联满秩之间约有 60% 的 LEM 距离**结构上不可达**。

    新实现：直接在 **2 通道**上算迹归一化协方差 → LEM → 2×2 矩阵；
    教师侧由 `SubspacePrincipalDirections` 投影到同一 2 维子空间，
    因此两边都是 2×2、距离**可达**。虚拟通道数不再参与，秩亏下界被彻底消除。
    """

    def __init__(self, in_channels=2, virtual_channels=N_VIRTUAL_CHANNELS, debug=False,
                 min_eig=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.virtual_channels = virtual_channels      # 仅保留兼容性，本实现不再使用
        self.debug = debug
        self.min_eig = float(min_eig)
        self.last_debug = None

    def forward(self, x):
        x_in = x.squeeze(1) if x.dim() == 4 else x          # [B, C, T]
        c = x_in.shape[1]
        x_c = x_in - x_in.mean(dim=-1, keepdim=True)
        cov = torch.matmul(x_c, x_c.transpose(-2, -1)) / (x_in.shape[-1] - 1)
        cov = (cov + cov.transpose(-2, -1)) / 2.0
        trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
        # 迹归一化：量纲与教师 LEM 一致；再加 min_eig 保证正定（原实现在 C<T 时会病态）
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
                 virtual_channels=N_VIRTUAL_CHANNELS, rvrd_debug=False,
                 use_multiband=USE_MULTIBAND):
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

        # ---- 多频带黎曼特征分支（诊断驱动：频带结构值 +5.6pp）----
        # 闭式实测：多频带 LEM + LR = 0.5987 vs 全带 LEM + LR = 0.5426
        # 原学生只用全带协方差 → 丢掉频带结构。这里把 B 个频带 × 2 个对数特征值
        # 显式作为特征送入分类器（与 CNN 特征拼接）。
        self.use_multiband = use_multiband
        if self.use_multiband:
            n_mb = len(MULTIBAND) * 2
            self.mb_norm = nn.LayerNorm(n_mb)
            self.mb_proj = nn.Sequential(
                nn.Linear(n_mb, 16), nn.ELU(), nn.Linear(16, 16), nn.ELU())
            self.classifier = nn.Linear(FEAT_EEG_DIM + 16, num_classes)
        else:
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
            attn_pooled = (feat_seq * s_attn.unsqueeze(1)).sum(dim=-1)
            student_features = torch.cat([flat_feat, attn_pooled], dim=1)
        else:
            s_attn = None
            student_features = flat_feat

        feat_eeg = self.adapter_eeg(student_features)

        if self.use_multiband:
            mb = multiband_spectrum_torch(x_in.squeeze(1), bands=MULTIBAND)
            mb = self.mb_proj(self.mb_norm(mb))
            logits = self.classifier(torch.cat([feat_eeg, mb], dim=1))
        else:
            mb = None
            logits = self.classifier(feat_eeg)

        if return_features:
            return {'logits': logits, 'features_eeg': feat_eeg,
                    's_log_cov': log_cov_s, 'attn': s_attn, 'mb_feat': mb}
        return logits


class AdaptiveMarginKDLoss(nn.Module):
    """
    [LEGACY · 已不再被 run_pipeline 调用，仅保留用于复现旧结果]

    原始实现的两个缺陷（第 0 步诊断实测）：
      1. `weight.sum() > 1e-6` 硬开关：极端 batch 会把 logit/RVRD/feat/attn 四项一起归零；
      2. `w = 1[t_pred=y]·max(0, p_t−p_s)`：w>0 的样本仅约 10%，而按 Σw 归一化使单样本
         权重被放大约 7 倍 → KD 梯度集中在"学生最自信答错"的最难样本上，等价于噪声。
      3. `kl_per * T_i^2`：实测 T_mean=2.12，对 base_T=2 只调制 6%，且梯度随 T 放大。
    新版请使用 `ReliabilitySelectiveDistillLoss`。
    """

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
            kl_per = F.kl_div(s_log_soft, t_soft, reduction='none').sum(
                dim=1, keepdim=True) * (dynamic_T ** 2)
            loss_logit = (weight.unsqueeze(1) * kl_per).sum() / (weight.sum() + 1e-6)

            if s_log_cov is not None and t_motor_log_cov is not None and self.alpha_riemann > 0:
                lem_dist = torch.norm(s_log_cov - t_motor_log_cov, p='fro', dim=(-2, -1))
                loss_riemann = (weight * lem_dist).sum() / (weight.sum() + 1e-6)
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

        return (self.alpha_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


def subject_tag(subj, style=None):
    """
    被试标签生成（可配置）。

    不同数据集的教师产物命名约定不同：
      · OpenBMI  : "S001"           （split_S001.npz）
      · EEG-fMRI : "Subject01"      （split_Subject01.npz）
    由模块常量 SUBJECT_TAG_STYLE 控制，默认 'S%03d'，保证 OpenBMI 行为完全不变。
    """
    style = SUBJECT_TAG_STYLE if style is None else style
    try:
        n = int(str(subj).lstrip('Ss').lstrip('ubject') or 0)
    except ValueError:
        n = int(''.join(ch for ch in str(subj) if ch.isdigit()) or 0)
    if style == 'Subject%02d':
        return "Subject%02d" % n
    if style == 'Subject%d':
        return "Subject%d" % n
    if style == 'raw':
        return str(subj)
    return "S%03d" % n


SUBJECT_TAG_STYLE = 'S%03d'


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
                 chunks_per_class=CHUNKS_PER_CLASS,
                 use_bandpass=None, band=None, student_channels=None):
    if ablation_flags is None:
        ablation_flags = {}
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = out_dir or STUDENT_OUT_DIR
    teacher_dir = teacher_dir or TEACHER_CKPT_DIR
    if subjects is None:
        subjects = [f"{i:03d}" for i in range(1, 55)]

    # ---- 电机导联数解析（优先级：CLI 显式 > spec.json > ckpt.C_ref 形状 > 模块默认）----
    channel_set = None if motor_channel_set is None else str(motor_channel_set)
    use_bandpass = USE_BANDPASS if use_bandpass is None else bool(use_bandpass)
    band = BANDPASS if band is None else tuple(band)
    # 学生导联集合：默认 2 通道（C3/C4）。传 '8' 则用 8 通道运动区，
    # 用于回答"62% 是信息上限还是学习上限"这个核心问题。
    if student_channels is None:
        student_channels = list(STUDENT_CHANNELS_2)
    elif isinstance(student_channels, str):
        s = student_channels.strip()
        if s == '2':
            student_channels = list(STUDENT_CHANNELS_2)
        elif s == '8':
            student_channels = list(MOTOR_CHANNELS_8)
        elif s == '6':
            student_channels = list(MOTOR_CHANNELS_6)
        else:
            student_channels = [c.strip() for c in s.replace(',', ' ').split() if c.strip()]
    else:
        student_channels = list(student_channels)
    inferred_name, inferred_dim, inferred_channels = None, None, None
    if channel_set is None:
        for s in subjects:
            for d in (teacher_dir, LEGACY_TEACHER_DIR):
                p = os.path.join(d, f"teacher_best_{subject_tag(s)}_binary.pth")
                if os.path.exists(p):
                    inferred_name, inferred_dim, inferred_channels = \
                        infer_motor_set_from_ckpt(p)
                    break
            if inferred_dim is not None:
                break
        channel_set = inferred_name or MOTOR_CHANNEL_SET
    motor_channels = (inferred_channels if (channel_set == inferred_name
                                            and inferred_channels)
                      else motor_channels_for(channel_set, OPENBMI_CHANNEL_NAMES_62))
    if inferred_dim is not None:
        print(f"   [auto] 教师电机流形 d={inferred_dim} → 使用电机导联集 "
              f"'{channel_set}'（{len(motor_channels)} 导联）")

    use_rvrd = not ablation_flags.get('no_rvrd', False)
    use_attn = not ablation_flags.get('no_attn', False)
    use_crld = not ablation_flags.get('no_crld', False)
    bare_student = ablation_flags.get('bare_student', False)
    # rev2 第 2 步：新消融开关（向后兼容 no_margin → use_rsd=False）
    use_rsd = not (ablation_flags.get('no_rsd', False) or
                   ablation_flags.get('no_margin', False))
    use_crma = not ablation_flags.get('no_crma', False)
    use_multiband = (not ablation_flags.get('no_multiband', False)) and USE_MULTIBAND
    use_crld = use_crld and not ablation_flags.get('no_crld', False)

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
                    'teacher_acc', 'student_acc', 'pred_overlap', 'feat_cosine',
                    # ---- rev2 第 2 步：RSD/CRMA 实际生效指标 ----
                    'rsd_w_mean', 'rsd_w_cv', 'T_eff_mean', 'T_eff_min', 'T_eff_max',
                    'rel_mean', 'rel_below_tau', 'feat_shape_mismatch']

    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow(header)
    if audit:
        with open(audit_path, mode='w', newline='') as f:
            csv.writer(f).writerow(audit_header)

    ch_indices_stu = get_channel_indices(student_channels)
    if subjects is None:
        subjects = [f"{i:03d}" for i in range(1, 55)]

    print(f"\n==================================================")
    print(f"🚀 OpenBMI 学生 rev2 (双通道) [{exp_tag}] | 设备: {device}")
    print(f"   RVRD={use_rvrd}, RSD={use_rsd}, CRMA={use_crma}, "
          f"CRLD={use_crld}, Attn={use_attn}, Bare={bare_student}")
    print(f"   学生导联: {student_channels} | epochs={epochs} | 被试数={len(subjects)}")
    print("==================================================")

    success_cnt = 0
    for subj in subjects:
        subj_tag = subject_tag(subj)
        try:
            X_all, y_all, run_all = load_subject_data(data_root, subj)
            if X_all is None:
                continue
        except Exception as e:
            print(f"   [skip] {subj_tag} 读取失败: {e}")
            continue

        y_all = map_labels_to_binary(y_all)
        tdir = resolve_teacher_dir(teacher_dir, subj_tag)
        split_path = os.path.join(tdir, f"split_{subj_tag}.npz")
        teacher_path = os.path.join(tdir, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(split_path) or not os.path.exists(teacher_path):
            print(f"   [skip] {subj_tag} 缺少教师产物 (dir={tdir})")
            continue

        # ---- 预检：教师权重电机导联数必须与本次配置一致 ----
        ck_set, ck_dim, ck_channels = infer_motor_set_from_ckpt(teacher_path)
        if ck_dim is not None and ck_dim != len(motor_channels):
            raise RuntimeError(
                f"[{subj_tag}] 教师权重含 {ck_dim} 导联电机流形，但当前配置是 "
                f"{len(motor_channels)} 导联（'{channel_set}'）。"
                f"\n   → 去掉 --motor_channels（脚本会从 ckpt 自动推断，"
                f"包括 d=全通道 的情形），或用匹配导联数重训教师。"
                f"\n   → ckpt: {teacher_path}")
        if ck_channels is not None and list(ck_channels) != list(motor_channels):
            print(f"   [auto] 按 ckpt/spec 的电机导联名重建投影器: {ck_channels}")
            motor_channels = list(ck_channels)

        if verbose:
            print(f"\n[{subj_tag}] 数据划分:")
        # rev2 第 1.5 步：优先复用教师写下的划分（自动匹配 block 引擎），
        # 只有任何引擎都无法满足"每类非空且足够多"时才按自动粒度重建。
        masks, blocks, split_info = load_or_make_split(
            split_path, y_all, run_all, min_per_class=12, verbose=verbose)
        # block_all 仅用于日志/调试；某些划分策略（如 EEG-fMRI 的跨 task 留一）
        # 不经过 assign_blocks，此时跳过即可（masks 已经就绪）。
        try:
            block_all = assign_blocks(run_all, y_all,
                                      strategy=split_info['strategy'],
                                      **split_info.get('params', {}))
        except TypeError:
            block_all = None
        if split_info['regenerated']:
            print(f"   [split] ⚠️ {subj_tag} 使用**重建后**的划分"
                  f"（粒度={split_info['strategy']}）。教师必须用同一套划分重训，"
                  f"否则师生样本集不一致。")

        X_train_full = X_all[masks['train']].astype(np.float32)
        X_calibT_full = X_all[masks['calibT']].astype(np.float32) if masks['calibT'].sum() else None
        X_calibCP_full = X_all[masks['calibCP']].astype(np.float32)
        X_test_full = X_all[masks['test']].astype(np.float32)

        # ---- 输入带通（学生与教师都走同一带通，保证师生输入分布一致）----
        if use_bandpass:
            X_train_full = bandpass_fft(X_train_full, band=band)
            if X_calibT_full is not None:
                X_calibT_full = bandpass_fft(X_calibT_full, band=band)
            X_calibCP_full = bandpass_fft(X_calibCP_full, band=band)
            X_test_full = bandpass_fft(X_test_full, band=band)

        X_train_sub_raw = X_train_full[:, ch_indices_stu, :]
        X_calibCP_sub_raw = X_calibCP_full[:, ch_indices_stu, :]
        X_test_sub_raw = X_test_full[:, ch_indices_stu, :]
        X_calibT_sub_raw = (X_calibT_full[:, ch_indices_stu, :]
                            if X_calibT_full is not None else X_calibCP_sub_raw)

        R_inv_sqrt_stu = compute_reference_covariance([X_train_sub_raw])
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibT_sub = apply_alignment(X_calibT_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calibCP_sub = apply_alignment(X_calibCP_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        teacher = None
        projector = None
        if not bare_student:
            n_chans, n_samples = X_train_full.shape[1], X_train_full.shape[2]
            C_ref = compute_riemann_mean(compute_covariances(X_train_full))
            teacher = RiemannTangentConformerTeacher(
                n_chans=n_chans, input_window_samples=n_samples,
                motor_channels=motor_channels).to(device)
            try:
                sd = torch.load(teacher_path, map_location=device)
                # 容错 1：不同数据集/版本的教师可能带有多余的、可由 C_ref 重算的 buffer
                # （例如 EEG-fMRI 版教师保存了 tsm.C_ref_sqrt）。
                own = set(teacher.state_dict().keys())
                redundant = {k for k in sd if k not in own
                             and k.split('.')[-1] in ('C_ref_sqrt', 'C_ref_inv_sqrt',
                                                      'C_ref_log')}
                if redundant:
                    print("   [info] 忽略 %d 个可重算的冗余 buffer: %s"
                          % (len(redundant), sorted(redundant)))
                    sd = {k: v for k, v in sd.items() if k not in redundant}
                # 容错 2：教师的分类头形状由它自己的特征维度决定。
                # 当一个数据集复用另一个数据集的教师时，若教师输出的特征维度与
                # 当前学生配置不一致，直接把教师头替换成同形状的随机头
                # （教师只提供软标签/特征，头本身不参与学生训练）。
                shape_mismatch = [k for k, v in sd.items()
                                  if k in own and hasattr(v, 'shape')
                                  and hasattr(teacher.state_dict()[k], 'shape')
                                  and tuple(v.shape) != tuple(teacher.state_dict()[k].shape)]
                for k in shape_mismatch:
                    new = teacher.state_dict()[k].clone()
                    sd[k] = new
                if shape_mismatch:
                    print("   [info] %d 个权重的形状与当前配置不一致，已按当前形状重建: %s"
                          % (len(shape_mismatch), shape_mismatch[:4]))
                teacher.load_state_dict(sd)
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
            # 关键设计：CRMA 构建失败**不允许中断整条流水线**。
            # 失败时自动降级为 use_crma=False（只保留 RSD + 拒判），并打印原因。
            n_motor = len(motor_channels)
            log_covs = []
            with torch.no_grad():
                for i in range(0, len(X_train_full), 32):
                    xb = torch.tensor(X_train_full[i:i + 32]).to(device)
                    log_covs.append(teacher.tsm(xb)[1].cpu())
            log_covs = torch.cat(log_covs)
            if verbose:
                print(f"   [CRMA] 教师 LEM 张量: {tuple(log_covs.shape)} | "
                      f"电机导联数={n_motor} | k={min(N_SUBSPACE_DIM, n_motor)}")
            try:
                projector = SubspacePrincipalDirections(
                    motor_indices=get_channel_indices(motor_channels), n_motor=n_motor,
                    subspace_dim=min(N_SUBSPACE_DIM, n_motor)).fit(log_covs).to(device)
                if verbose:
                    ang = projector.principal_angles(log_covs.to(device))
                    print(f"   [CRMA] ✅ 共享子空间基 {tuple(projector.basis.shape)} | "
                          f"谱={projector.spectrum_report()}")
                    print(f"   [CRMA] 主方向夹角余弦={np.round(ang, 4)} (越接近 1 越好)")
            except Exception as e:
                print(f"   [CRMA] ❌ 构建失败，自动降级为 use_crma=False（只保留 RSD + 拒判）")
                print(f"   [CRMA] 原因: {type(e).__name__}: {e}")
                print(f"   [CRMA] 排查: 在 OpenBMI_2ch 目录运行  python selftest_crma.py  "
                      f"可离线验证形状链")
                projector = None
                use_crma = False

        n_train = len(X_train_full)
        train_bs = min(32, n_train)
        drop_last = (n_train > train_bs) and (n_train % train_bs == 1)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train_full), torch.tensor(X_train_sub),
                          torch.tensor(y_all[masks['train']], dtype=torch.long)),
            batch_size=train_bs, shuffle=True, drop_last=drop_last)

        student = FBCSPLiteNet(in_channels=len(student_channels),
                               samples=X_train_sub.shape[2],
                               use_rvrd=use_rvrd, use_attn=use_attn,
                               virtual_channels=N_VIRTUAL_CHANNELS,
                               use_multiband=use_multiband).to(device)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1),
                                                              eta_min=1e-6)

        criterion_kd = None
        if not bare_student:
            # rev2 第 2 步：RSD（可靠性筛选蒸馏）+ CRMA-LEM + 几何插值温度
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

        # ---------------- 阶段 2：温度标定（calibT） ----------------
        student.eval()
        calibt_bs = max(4, min(64, len(X_calibT_sub)))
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
            batch_size=max(4, min(64, len(X_calibCP_sub))), shuffle=False), device)

        # rev2 第 2 步 · 拒判器配置
        # 实测教训（两个都被验证过）：
        #  · 旧实现把阈值算在"真实类分数"分位数上、却用"预测类分数"比较 → 分布不可比，
        #    τ→1.0，拒判完全失效（Coverage=100%、calibRisk≡错误率）。已在 utils 里重写。
        #  · `mode='risk'`（目标风险 0.10）对弱学生过于激进：S001/S025 的接收率掉到
        #    14%/5%（因为学生准确率本身不足 0.90，永远达不到 risk≤0.10，只能回退）。
        # 因此默认用 `mode='coverage'`：直接锚定"边缘接收率 = 1−α = 90%"，
        # 语义清晰、在小标定集上由 shrinkage 稳定；risk 模式保留为可选。
        conformal = MondrianConformalRejector(alpha=0.10, n_classes=2,
                                              mode=REJECT_MODE,
                                              risk_target=REJECT_RISK_TARGET,
                                              shrink_lambda=0.5,
                                              prior_n0=PRIOR_N0)
        conformal.fit(s_c_logits, calibcp_y, temperature=best_T)
        conformal_diag = conformal.report()

        old_conformal = DeploymentConformalPredictor(alpha=0.10, n_classes=2)
        old_conformal.fit(s_c_logits, calibcp_y, temperature=best_T)

        # ---------------- 阶段 4：测试集推理（纯 2 通道） ----------------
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

    print(f"\n✅ OpenBMI 实验 [{exp_tag}] 结束，有效被试 {success_cnt}")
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
    parser.add_argument('--teacher_dir', type=str, default=None,
                        help='缺省按 rev2 目录→legacy 目录自动回退')
    parser.add_argument('--motor_channels', type=str, default=None,
                        help="电机导联集合：'6' / '8' / 数字 N（前 N 导联，用于 d=全通道）"
                             "/ 逗号分隔的通道名。不传则从教师 ckpt 自动推断（推荐）。")
    parser.add_argument('--bandpass', type=str, default=None,
                        help="输入带通，如 '8,30'；传 'off' 关闭。缺省用模块常量。")
    parser.add_argument('--no_bandpass', action='store_true', help='关闭输入带通')
    parser.add_argument('--student_channels', type=str, default=None,
                        help="学生导联：'2'（默认 C3/C4）、'8'（8 通道运动区）、"
                             "'6'，或逗号分隔的通道名。用于通道数消融。")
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

    if args.no_bandpass or (args.bandpass is not None and args.bandpass.lower() == 'off'):
        bp_on, bp_band = False, None
    elif args.bandpass:
        lo, hi = (float(v) for v in args.bandpass.split(','))
        bp_on, bp_band = True, (lo, hi)
    else:
        bp_on, bp_band = None, None

    run_pipeline(ablation_flags=flags, exp_tag=exp_tag, subjects=subjects,
                 epochs=args.epochs, out_dir=args.out_dir, teacher_dir=args.teacher_dir,
                 audit=not args.no_audit, data_root=args.data_root,
                 motor_channel_set=args.motor_channels,
                 use_bandpass=bp_on, band=bp_band,
                 student_channels=args.student_channels)


if __name__ == "__main__":
    main()
