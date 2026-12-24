#!/usr/bin/env python3
"""
EEG-fMRI 学生蒸馏与部署（方案 C + 注意力图一致性）
改进：
  1. 双头适配器：EEG 头 128 + TSM 头 256
  2. 双头特征蒸馏
  3. 学生时间注意力模块 + 注意力图蒸馏
     - 主特征 = 展平特征(352) + 注意力池化特征(32) 拼接 => 384 维
  4. 软门控（教师置信度 + 学生不确定性）
  5. 师生一致性（含注意力一致性）驱动的 conformal 拒判
  6. 可部署安全防护（覆盖率兜底 + 选择精度兜底）
  7. 严格 4 路划分 train/val/calib/test
"""

import os
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score

from teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher
from eegfmri_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    compute_reference_covariance, apply_alignment, set_seed,
    load_split_4way_from_teacher, TemperatureScaler,
    compute_calibration_metrics,
    TeacherStudentConformalPredictor,
    apply_safety_guard,
    compute_covariances, compute_riemann_mean
)

DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
STUDENT_OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Student_new_backbone_wo_EA"

FEAT_EEG_DIM = 128
FEAT_TSM_DIM = 256
TEACHER_FEAT_DIM = FEAT_EEG_DIM + FEAT_TSM_DIM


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
# 学生模型 FBCSP-LiteNet
# 方案 C：展平特征(32*T_s) + 注意力池化特征(32) 拼接
# ==========================================
class FBCSPLiteNet(nn.Module):
    def __init__(self, in_channels=2, num_classes=2, samples=750,
                 F1=16, D=2, dropout_rate=0.3):
        super().__init__()
        # 多频段时域滤波器组
        self.conv_alpha = nn.Conv2d(1, F1 // 2, (1, 32), padding=(0, 16), bias=False)
        self.conv_beta = nn.Conv2d(1, F1 // 2, (1, 16), padding=(0, 8), bias=False)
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

        # 时间注意力模块（带时间上下文）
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
            feat_map_dummy = self.sep_conv(self.pool1(sp_out))    # [1, 32, 1, T_s]
            n_ch = feat_map_dummy.shape[1]                        # 32
            n_t = feat_map_dummy.shape[-1]                        # T_s
            # 方案 C：展平(32*T_s) + 注意力池化(32)
            self.student_feat_dim = n_ch * n_t + n_ch

        # 双头适配器
        self.adapter_eeg = nn.Sequential(
            nn.Linear(self.student_feat_dim, FEAT_EEG_DIM),
            nn.LayerNorm(FEAT_EEG_DIM),
            nn.ELU()
        )
        self.adapter_tsm = nn.Sequential(
            nn.Linear(self.student_feat_dim, FEAT_TSM_DIM),
            nn.LayerNorm(FEAT_TSM_DIM),
            nn.ELU()
        )
        self.classifier = nn.Linear(FEAT_EEG_DIM + FEAT_TSM_DIM, num_classes)

    def forward(self, x, return_features=False):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        fb_out = torch.cat([self.conv_alpha(x), self.conv_beta(x)], dim=1)
        sp_out = self.drop1(self.pool1(
            self.se_spat(F.elu(self.bn_spat(self.spatial_conv(self.bn_fb(fb_out)))))
        ))
        feat_map = self.sep_conv(sp_out)                # [B, 32, 1, T_s]
        feat_seq = feat_map.squeeze(2)                  # [B, 32, T_s]

        # 时间注意力分布
        attn_logits = self.temporal_attn(feat_seq).squeeze(1)          # [B, T_s]
        s_attn = F.softmax(attn_logits / self.attn_tau.clamp(min=0.1), dim=-1)

        # 方案 C：双尺度特征拼接
        flat_feat = feat_map.flatten(start_dim=1)                      # [B, 32*T_s]
        attn_pooled = (feat_seq * s_attn.unsqueeze(1)).sum(dim=-1)     # [B, 32]
        student_features = torch.cat([flat_feat, attn_pooled], dim=1)  # [B, 32*T_s+32]

        feat_eeg = self.adapter_eeg(student_features)
        feat_tsm = self.adapter_tsm(student_features)
        combined = torch.cat([feat_eeg, feat_tsm], dim=1)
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
# 鲁棒知识蒸馏 Loss（软门控 + 双头特征 + 注意力图）
# ==========================================
class RobustKDLoss(nn.Module):
    def __init__(self, alpha_logit=0.05, alpha_feat=0.45, alpha_attn=0.05,
                 kd_T=2.5, conf_thresh=0.7, student_thresh=0.9, tau=0.1,
                 feat_weight_eeg=0.33, feat_weight_tsm=0.67):
        super().__init__()
        self.alpha_logit = alpha_logit
        self.alpha_feat = alpha_feat
        self.alpha_attn = alpha_attn
        self.kd_T = kd_T
        self.conf_thresh = conf_thresh
        self.student_thresh = student_thresh
        self.tau = tau
        self.feat_weight_eeg = feat_weight_eeg
        self.feat_weight_tsm = feat_weight_tsm
        self.ce = nn.CrossEntropyLoss()

    def forward(self, s_out, labels, t_out):
        s_logits = s_out['logits']
        s_eeg = s_out['features_eeg']
        s_tsm = s_out['features_tsm']
        s_attn = s_out['attn']
        t_logits = t_out['logits']
        t_eeg = t_out['eeg_feature_map']
        t_tsm = t_out['riemann_embedding']
        t_attn = t_out['attn_weights']

        loss_ce = self.ce(s_logits, labels)

        with torch.no_grad():
            t_probs = F.softmax(t_logits, dim=1)
            t_conf, t_preds = torch.max(t_probs, dim=1)
            s_probs = F.softmax(s_logits, dim=1)
            s_conf, _ = torch.max(s_probs, dim=1)

            correctness = (t_preds == labels).float()
            gate_t = torch.sigmoid((t_conf - self.conf_thresh) / self.tau)
            gate_s = torch.sigmoid((self.student_thresh - s_conf) / self.tau)
            w = correctness * gate_t * gate_s

        if w.sum() > 1e-6:
            # logit KD
            s_log_soft = F.log_softmax(s_logits / self.kd_T, dim=1)
            t_soft = F.softmax(t_logits / self.kd_T, dim=1)
            kl_per = F.kl_div(s_log_soft, t_soft, reduction='none').sum(dim=1) * (self.kd_T ** 2)
            loss_logit = (w * kl_per).sum() / (w.sum() + 1e-6)

            # 双头特征 KD
            cos_eeg = 1.0 - F.cosine_similarity(s_eeg, t_eeg, dim=1)
            cos_tsm = 1.0 - F.cosine_similarity(s_tsm, t_tsm, dim=1)
            loss_feat_eeg = (w * cos_eeg).sum() / (w.sum() + 1e-6)
            loss_feat_tsm = (w * cos_tsm).sum() / (w.sum() + 1e-6)
            loss_feat = self.feat_weight_eeg * loss_feat_eeg + self.feat_weight_tsm * loss_feat_tsm

            # 注意力图 KD
            t_attn_dist = t_attn.mean(dim=1)                       # [B, T']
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
            loss_logit = torch.tensor(0.0, device=s_logits.device)
            loss_feat = torch.tensor(0.0, device=s_logits.device)
            loss_attn = torch.tensor(0.0, device=s_logits.device)

        weight_ce = 1.0 - self.alpha_logit - self.alpha_feat - self.alpha_attn
        return (weight_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


# ==========================================
# 主控流水线
# ==========================================
def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(STUDENT_OUT_DIR, exist_ok=True)

    csv_path = os.path.join(STUDENT_OUT_DIR, "student_evaluation.csv")
    with open(csv_path, mode='w', newline='') as f:
        csv.writer(f).writerow([
            'Subject', 'Base_Acc', 'Coverage', 'Sel_Acc', 'FCR',
            'Abstain_Total', 'Target_Alpha', 'Temp_T', 'Avg_Set_Size',
            'ECE_Before', 'ECE_After',
            'Calib_Base_Acc', 'Calib_Sel_Acc', 'Guard_Triggered'
        ])

    student_channels = ['C3', 'C4']
    subject_list = [f"{i:02d}" for i in range(1, 18)]

    print("==================================================")
    print(f"🚀 EEG-fMRI 学生蒸馏与部署（方案C + 注意力蒸馏 + 师生一致性 conformal）| {device}")
    print("==================================================")

    for subj in subject_list:
        subj_tag = f"Subject{subj}"
        print(f"\n━━━━━━━━━━━━━━━━━━━━━━ {subj_tag} ━━━━━━━━━━━━━━━━━━━━━━")

        X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj)
        if X_all is None:
            print(f"  ⚠️ 未找到 {subj_tag} 数据，跳过。")
            continue

        y_all = map_labels_to_binary(y_all)
        split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
        if not os.path.exists(split_path):
            print(f"  ⚠️ 未找到 {subj_tag} 划分文件，跳过。")
            continue

        train_blocks, val_blocks, calib_blocks, test_blocks = load_split_4way_from_teacher(split_path)
        ch_indices_stu = get_channel_indices(student_channels, ch_names)

        train_mask = np.isin(block_all, train_blocks)
        calib_mask = np.isin(block_all, calib_blocks)
        test_mask = np.isin(block_all, test_blocks)

        if train_mask.sum() == 0 or calib_mask.sum() == 0 or test_mask.sum() == 0:
            print(f"  ⚠️ {subj_tag} 划分样本不足，跳过。")
            continue

        X_train_full = X_all[train_mask].astype(np.float32)
        X_calib_full = X_all[calib_mask].astype(np.float32)
        X_test_full = X_all[test_mask].astype(np.float32)

        X_train_sub_raw = X_train_full[:, ch_indices_stu, :]
        X_calib_sub_raw = X_calib_full[:, ch_indices_stu, :]
        X_test_sub_raw = X_test_full[:, ch_indices_stu, :]

        # 学生局部 2x2 EA
        R_inv_sqrt_stu = compute_reference_covariance(X_train_sub_raw)
        X_train_sub = apply_alignment(X_train_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_calib_sub = apply_alignment(X_calib_sub_raw, R_inv_sqrt_stu).astype(np.float32)
        X_test_sub = apply_alignment(X_test_sub_raw, R_inv_sqrt_stu).astype(np.float32)

        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if not os.path.exists(teacher_path):
            print(f"  ⚠️ 未找到 {subj_tag} 教师权重，跳过。")
            continue

        n_chans = X_train_full.shape[1]
        n_samples = X_train_full.shape[2]

        # 训练集黎曼均值用于教师 TSM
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

        # -------- 阶段 1：蒸馏训练 --------
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_full),
                torch.tensor(X_train_sub),
                torch.tensor(y_all[train_mask], dtype=torch.long)
            ),
            batch_size=32, shuffle=True, num_workers=2, pin_memory=True
        )

        student = FBCSPLiteNet(in_channels=2, samples=n_samples).to(device)
        print(f"  🔎 学生特征维度 student_feat_dim = {student.student_feat_dim}")

        optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120, eta_min=1e-5)
        criterion_kd = RobustKDLoss(
            alpha_logit=0.05, alpha_feat=0.45, alpha_attn=0.05,
            kd_T=2.5, conf_thresh=0.7, student_thresh=0.9, tau=0.1,
            feat_weight_eeg=FEAT_EEG_DIM / TEACHER_FEAT_DIM,
            feat_weight_tsm=FEAT_TSM_DIM / TEACHER_FEAT_DIM
        )

        print(f"  ⏳ [阶段 1/3] 学生蒸馏训练（120 epoch）...")
        student.train()
        for epoch in range(1, 121):
            # 注意力蒸馏 warm-up：前 40 epoch 线性升到目标权重
            criterion_kd.alpha_attn = 0.05 * min(1.0, epoch / 40.0)

            for x_full, x_sub, y in train_loader:
                x_full, x_sub, y = x_full.to(device), x_sub.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.no_grad():
                    t_out = teacher(x_full, return_all=True)
                s_out = student(x_sub, return_features=True)
                loss = criterion_kd(s_out, y, t_out)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
            if epoch % 20 == 0 or epoch == 1:
                print(f"      -> Epoch [{epoch:03d}/120] | alpha_attn={criterion_kd.alpha_attn:.3f}")

        student_best_path = os.path.join(STUDENT_OUT_DIR, f"student_best_{subj_tag}_binary.pth")
        torch.save(student.state_dict(), student_best_path)
        print(f"  💾 学生权重: {student_best_path}")

        # -------- 阶段 2：温度校准（只 calib）--------
        print(f"  🌡 [阶段 2/3] 温度校准...")
        student.eval()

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

        # 校准前后 ECE
        calib_loader_full = DataLoader(
            TensorDataset(
                torch.tensor(X_calib_full),
                torch.tensor(X_calib_sub),
                torch.tensor(y_all[calib_mask], dtype=torch.long)
            ),
            batch_size=64, shuffle=False
        )
        calib_logits, calib_labels = [], []
        with torch.no_grad():
            for x_full, x_sub, y in calib_loader_full:
                calib_logits.append(student(x_sub.to(device)).cpu())
                calib_labels.append(y)
        c_logits = torch.cat(calib_logits)
        c_labels = torch.cat(calib_labels)
        m_before = compute_calibration_metrics(c_logits, c_labels, temperature=1.0)
        m_after = compute_calibration_metrics(c_logits, c_labels, temperature=best_T)
        print(f"      T = {best_T:.4f} | ECE before {m_before['ECE']:.4f} → after {m_after['ECE']:.4f}")

        # -------- 阶段 3：conformal + 安全防护 --------
        print(f"  ⚡ [阶段 3/3] 师生一致性 conformal + 安全防护...")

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
                    s_tsm_l.append(s_out['features_tsm'].cpu())
                    s_attn_l.append(s_out['attn'].cpu())
                    t_logits_l.append(t_out['logits'].cpu())
                    t_eeg_l.append(t_out['eeg_feature_map'].cpu())
                    t_tsm_l.append(t_out['riemann_embedding'].cpu())
                    t_attn_l.append(t_out['attn_weights'].cpu())
            return (torch.cat(s_logits_l), torch.cat(s_eeg_l),
                    torch.cat(s_tsm_l), torch.cat(s_attn_l),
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

        ALPHA = 0.10
        conformal = TeacherStudentConformalPredictor(
            alpha=ALPHA, n_classes=2,
            w_kl=0.3, w_cos=0.3, w_attn=0.3
        )
        s_c_feats = torch.cat([s_c_eeg, s_c_tsm], dim=1)
        t_c_feats = torch.cat([t_c_eeg, t_c_tsm], dim=1)
        s_t_feats = torch.cat([s_t_eeg, s_t_tsm], dim=1)
        t_t_feats = torch.cat([t_t_eeg, t_t_tsm], dim=1)

        conformal.fit(s_c_logits, t_c_logits, s_c_feats, t_c_feats,
                      s_c_attn, t_c_attn, calib_y, temperature=best_T)

        # calib 上评估拒判是否值得
        calib_preds, calib_abstain, _ = conformal.predict(
            s_c_logits, t_c_logits, s_c_feats, t_c_feats,
            s_c_attn, t_c_attn, temperature=best_T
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

        # 测试集 conformal
        preds, abstain_mask, set_sizes = conformal.predict(
            s_t_logits, t_t_logits, s_t_feats, t_t_feats,
            s_t_attn, t_t_attn, temperature=best_T
        )
        test_probs = F.softmax(
            s_t_logits.float() / max(best_T, 0.05), dim=1
        ).numpy()

        accept_mask = apply_safety_guard(
            test_probs, preds.numpy(), abstain_mask.numpy(),
            target_min_coverage=0.80,
            calib_sel_acc=calib_sel_acc,
            calib_base_acc=calib_base_acc
        )
        preds_np = preds.numpy()
        y_test_np = test_y.numpy()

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
        if calib_sel_acc < calib_base_acc:
            guard_triggered = 2
        elif cov < 0.80 and cov > 0:
            guard_triggered = 1

        print(f"  📊 终审成绩单:")
        print(f"      - Base Acc:   {b_acc*100:.2f}%")
        print(f"      - Sel Acc:    {s_acc*100:.2f}%")
        print(f"      - Coverage:   {cov*100:.2f}%")
        print(f"      - FCR:        {fcr*100:.2f}%")
        print(f"      - Avg Set:    {avg_set_size:.3f}")
        print(f"      - Calib: base {calib_base_acc*100:.2f}% / sel {calib_sel_acc*100:.2f}%")
        print(f"      - Guard:      {guard_triggered}")

        with open(csv_path, mode='a', newline='') as f:
            csv.writer(f).writerow([
                subj, b_acc, cov, s_acc, fcr, abstain_total,
                ALPHA, best_T, avg_set_size,
                m_before['ECE'], m_after['ECE'],
                calib_base_acc, calib_sel_acc, guard_triggered
            ])

    print("\n🏁 EEG-fMRI 学生蒸馏与部署全部完成！")


if __name__ == "__main__":
    main()