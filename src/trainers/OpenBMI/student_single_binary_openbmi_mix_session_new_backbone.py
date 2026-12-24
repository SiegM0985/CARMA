#!/usr/bin/env python3
"""
OpenBMI 学生蒸馏与部署测试脚本 (8 通道核心运动想象版)
统一落地：
  1. 创新点 1 (RVRD): 8 通道核心运动导联 -> 8 虚拟运动导联 -> 迹归一化 Log-Euclidean 流形对齐
  2. 创新点 2 (CRLD): 真实类正向边际压差加权 + 教师熵调制动态温度 T_i，梯度精准乘 (T_i)^2
  3. 时间注意力图对齐蒸馏 (Attention Map KD，带线性 warm-up)
  4. 纯净自主共形拒判：测试集完全摆脱对 62 通道教师依赖，无机械覆盖率保底
  5. 完备的消融接口：支持 run_pipeline(ablation_flags) 进行严谨的多模块解耦验证
"""

import os
import csv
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
    load_split_4way_from_teacher, TemperatureScaler,
    compute_calibration_metrics,
    DeploymentConformalPredictor,
    compute_covariances, compute_riemann_mean,
    matrix_log_euclidean, compute_aurc_metrics, compute_risk_at_cov,
    MOTOR_CHANNELS_8
)

DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Student_new_backbone_wo_EA"

FEAT_EEG_DIM = 128

# 8 个核心运动想象导联 (前/中/后三层 + 中线)
STUDENT_CHANNELS = MOTOR_CHANNELS_8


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
    RVRD 虚拟参考黎曼投影器 (8 通道核心运动想象版)
    - 空间点卷积将 8 真实运动导联重构为 8 虚拟运动导联
    - 可学习 W ∈ R^{8x8} 重新加权/混合核心运动区信号
    - 迹归一化消除幅值尺度漂移，保持与教师 8x8 LEM 度量量纲一致
    - 兼容 3D [B, C, T] 或 4D [B, 1, C, T] 输入
    """
    def __init__(self, in_channels=8, virtual_channels=8):
        super().__init__()
        self.virtual_channels = virtual_channels
        self.recon_spatial = nn.Conv1d(in_channels, virtual_channels, kernel_size=1, bias=False)
        self.register_buffer('reg_eye', torch.eye(virtual_channels).unsqueeze(0) * 1e-4)

    def forward(self, x):
        if x.dim() == 4:
            x_in = x.squeeze(1)
        else:
            x_in = x

        x_recon = self.recon_spatial(x_in)  # [B, virtual_channels, T]
        x_c = x_recon - x_recon.mean(dim=-1, keepdim=True)
        cov = torch.matmul(x_c, x_c.transpose(-2, -1)) / (x_in.shape[-1] - 1)
        cov = (cov + cov.transpose(-2, -1)) / 2.0
        # 迹归一化 (动态虚拟通道数)
        trace = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-8
        cov_norm = cov / trace * self.virtual_channels + self.reg_eye.to(device=x.device, dtype=cov.dtype)
        return matrix_log_euclidean(cov_norm)


class FBCSPLiteNet(nn.Module):
    def __init__(self, in_channels=8, num_classes=2, samples=1000,
                 F1=16, D=2, dropout_rate=0.35, use_rvrd=True, use_attn=True):
        super().__init__()
        self.in_channels = in_channels
        self.use_rvrd = use_rvrd
        self.use_attn = use_attn

        if self.use_rvrd:
            self.rvrd_adapter = VirtualRiemannAdapter(
                in_channels=in_channels, virtual_channels=in_channels
            )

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
            if self.use_attn:
                self.student_feat_dim = n_ch * n_t + n_ch
            else:
                self.student_feat_dim = n_ch * n_t

        self.adapter_eeg = nn.Sequential(
            nn.Linear(self.student_feat_dim, FEAT_EEG_DIM),
            nn.LayerNorm(FEAT_EEG_DIM),
            nn.ELU()
        )
        self.classifier = nn.Linear(FEAT_EEG_DIM, num_classes)

    def forward(self, x, return_features=False):
        log_cov_s = self.rvrd_adapter(x) if self.use_rvrd else None

        if x.dim() == 3:
            x_in = x.unsqueeze(1)
        else:
            x_in = x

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
            return {
                'logits': logits,
                'features_eeg': feat_eeg,
                's_log_cov': log_cov_s,
                'attn': s_attn
            }
        return logits


class AdaptiveMarginKDLoss(nn.Module):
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
                lem_diff = s_log_cov - t_motor_log_cov
                lem_dist = torch.norm(lem_diff, p='fro', dim=(-2, -1))
                loss_riemann = (weight * lem_dist).sum() / (weight.sum() + 1e-6)
            else:
                loss_riemann = torch.tensor(0.0, device=s_logits.device)

            cos_eeg = 1.0 - F.cosine_similarity(s_eeg, t_eeg, dim=1)
            loss_feat = (weight * cos_eeg).sum() / (weight.sum() + 1e-6)

            if s_attn is not None and t_attn is not None and self.alpha_attn > 0:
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
                loss_attn = (weight * kl_attn).sum() / (weight.sum() + 1e-6)
            else:
                loss_attn = torch.tensor(0.0, device=s_logits.device)
        else:
            loss_logit = torch.tensor(0.0, device=s_logits.device)
            loss_riemann = torch.tensor(0.0, device=s_logits.device)
            loss_feat = torch.tensor(0.0, device=s_logits.device)
            loss_attn = torch.tensor(0.0, device=s_logits.device)

        return (self.alpha_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


def run_pipeline(ablation_flags=None, exp_tag="Full_FLiDA"):
    if ablation_flags is None:
        ablation_flags = {}

    use_rvrd = not ablation_flags.get('no_rvrd', False)
    use_attn = not ablation_flags.get('no_attn', False)
    use_crld = not ablation_flags.get('no_crld', False)
    use_margin_gate = not ablation_flags.get('no_margin', False)
    bare_student = ablation_flags.get('bare_student', False)

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(STUDENT_OUT_DIR, exist_ok=True)

    csv_path = os.path.join(STUDENT_OUT_DIR, f"student_evaluation_{exp_tag}.csv")
    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow([
            'Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR',
            'AURC', 'E_AURC', 'Risk@Cov0.6', 'Risk@Cov0.8', 'Risk@Cov1.0',
            'Avg_Set_Size', 'ECE_Before', 'ECE_After', 'Temp_T'
        ])

    student_channels = STUDENT_CHANNELS  # 8 个核心运动想象导联
    ch_indices_stu = get_channel_indices(student_channels)
    n_student_ch = len(student_channels)
    subject_list = [f"{i:03d}" for i in range(1, 55)]

    print(f"\n==================================================")
    print(f"🚀 OpenBMI 学生蒸馏与部署 (8 通道核心运动想象) [{exp_tag}] | 设备: {device}")
    print(f"   学生导联: {student_channels}")
    print(f"   RVRD={use_rvrd}, Attn={use_attn}, CRLD={use_crld}, Margin={use_margin_gate}, Bare={bare_student}")
    print(f"==================================================")

    success_cnt = 0

    for subj in subject_list:
        subj_tag = f"S{subj}"
        try:
            X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj)
            if X_all is None:
                continue
        except Exception:
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(split_path) or not os.path.exists(teacher_path):
            continue

        train_blocks, val_blocks, calib_blocks, test_blocks = load_split_4way_from_teacher(split_path)
        block_all = expand_runs_to_blocks(run_all, trials_per_block=8)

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

        # 局部 8x8 欧氏对齐 (EA)
        R_inv_sqrt_stu = compute_reference_covariance([X_train_sub_raw])
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calib_sub = apply_alignment(X_calib_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        if not bare_student:
            n_chans = X_train_full.shape[1]
            n_samples = X_train_full.shape[2]
            covs_train = compute_covariances(X_train_full)
            C_ref = compute_riemann_mean(covs_train)

            teacher = RiemannTangentConformerTeacher(
                n_chans=n_chans, input_window_samples=n_samples
            ).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(C_ref)
        else:
            teacher = None

        n_train = len(X_train_full)
        train_bs = min(32, n_train)
        drop_last = (n_train > train_bs) and (n_train % train_bs == 1)

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_full),
                torch.tensor(X_train_sub),
                torch.tensor(y_all[train_mask], dtype=torch.long)
            ),
            batch_size=train_bs, shuffle=True, drop_last=drop_last
        )

        student = FBCSPLiteNet(
            in_channels=n_student_ch,
            samples=X_train_sub.shape[2],
            use_rvrd=use_rvrd, use_attn=use_attn
        ).to(device)

        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=1e-6)

        if bare_student:
            criterion_kd = None
        else:
            criterion_kd = AdaptiveMarginKDLoss(
                alpha_ce=0.35, alpha_logit=0.35,
                alpha_riemann=0.20 if use_rvrd else 0.0,
                alpha_feat=0.05,
                alpha_attn=0.05 if use_attn else 0.0,
                base_T=2.0,
                use_crld=use_crld,
                use_margin_gate=use_margin_gate
            )

        student.train()
        for epoch in range(150):
            if criterion_kd is not None and use_attn:
                criterion_kd.alpha_attn = 0.05 * min(1.0, (epoch + 1) / 50.0)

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
                loss.backward()
                optimizer.step()
            scheduler.step()

        # 阶段 2：温度校准
        student.eval()
        calib_bs = max(8, min(64, len(X_calib_sub)))
        calib_loader_stu = DataLoader(
            TensorDataset(torch.tensor(X_calib_sub), torch.tensor(y_all[calib_mask], dtype=torch.long)),
            batch_size=calib_bs, shuffle=False
        )
        scaler = TemperatureScaler(student)
        best_T = scaler.fit(calib_loader_stu, device)
        best_T = max(best_T, 0.05)

        # 阶段 3：Conformal 阈值拟合
        calib_y = torch.tensor(y_all[calib_mask], dtype=torch.long)
        s_c_logits_l = []
        with torch.no_grad():
            for x_sub, _ in calib_loader_stu:
                s_c_logits_l.append(student(x_sub.to(device)).cpu())
        s_c_logits = torch.cat(s_c_logits_l)

        conformal = DeploymentConformalPredictor(alpha=0.10, n_classes=2)
        conformal.fit(s_c_logits, calib_y, temperature=best_T)

        # 阶段 4：纯 8 通道测试
        test_loader_stu = DataLoader(
            TensorDataset(torch.tensor(X_test_sub)),
            batch_size=64, shuffle=False
        )
        s_t_logits_l = []
        with torch.no_grad():
            for (x_sub,) in test_loader_stu:
                s_t_logits_l.append(student(x_sub.to(device)).cpu())
        s_t_logits = torch.cat(s_t_logits_l)
        test_y = torch.tensor(y_all[test_mask], dtype=torch.long)

        m_before = compute_calibration_metrics(s_t_logits, test_y, temperature=1.0)
        m_after = compute_calibration_metrics(s_t_logits, test_y, temperature=best_T)

        preds, abstain_mask, set_sizes = conformal.predict(s_t_logits, temperature=best_T)

        accept_mask = ~abstain_mask.numpy()
        preds_np = preds.numpy()
        y_test_np = test_y.numpy()

        b_acc = accuracy_score(y_test_np, preds_np)
        cov = float(accept_mask.mean())
        if accept_mask.sum() > 0:
            s_acc = accuracy_score(y_test_np[accept_mask], preds_np[accept_mask])
        else:
            s_acc = b_acc
        fcr = (1.0 - s_acc) * cov if cov > 0 else 0.0

        test_probs = F.softmax(s_t_logits.float() / best_T, dim=1).numpy()
        aurc, e_aurc = compute_aurc_metrics(test_probs, preds_np, y_test_np)
        risk_at_06 = compute_risk_at_cov(test_probs, preds_np, y_test_np, target_cov=0.6)
        risk_at_08 = compute_risk_at_cov(test_probs, preds_np, y_test_np, target_cov=0.8)
        risk_at_10 = float(1.0 - b_acc)
        avg_set_size = float(set_sizes.numpy().mean())

        print(f"  [{subj_tag}] Base Acc: {b_acc*100:.2f}% | Sel Acc: {s_acc*100:.2f}% (Cov: {cov*100:.2f}%) | Risk@0.8: {risk_at_08*100:.2f}%")

        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                subj, b_acc, cov, s_acc, fcr,
                aurc, e_aurc, risk_at_06, risk_at_08, risk_at_10,
                avg_set_size, m_before['ECE'], m_after['ECE'], best_T
            ])
        success_cnt += 1

    print(f"\n✅ OpenBMI 实验 [{exp_tag}] 运行结束，有效被试: {success_cnt}，已保存至: {csv_path}")


if __name__ == "__main__":
    run_pipeline(ablation_flags={}, exp_tag="Full_FLiDA")