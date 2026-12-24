#!/usr/bin/env python3
"""
CRMA 端到端数值验证（真实教师权重 + 真实数据，不需要 GPU 训练很久）。

验证 4 件事：
  1. 投影器能成功构建（不再有形状错误）；
  2. `project` 在真实教师输出上数值有限、量纲合理；
  3. **CRMA 重建误差**（教师谱 vs 学生谱）随训练**下降** → 说明这一项真的在优化；
  4. 学生/教师特征余弦随训练上升 → 说明蒸馏整体在起作用。

用法（OpenBMI_2ch 目录）：
    python verify_crma.py --subjects 001 --epochs 30
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import student_single_binary_openbmi_mix_session_new_backbone as S
from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    expand_runs_to_blocks, compute_reference_covariance, apply_alignment,
    load_or_make_split, assign_blocks, compute_covariances, compute_riemann_mean,
    SubspacePrincipalDirections, log_spectrum_distance,
    MOTOR_CHANNELS_8, MOTOR_CHANNELS_6, OPENBMI_CHANNEL_NAMES_62,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='001')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--report_every', type=int, default=5)
    ap.add_argument('--teacher_dir', type=str, default=None)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subj = args.subjects.split(',')[0].strip()
    subj_tag = f"S{subj}"
    tdir = args.teacher_dir or S.TEACHER_CKPT_DIR
    if not os.path.exists(os.path.join(tdir, f"split_{subj_tag}.npz")):
        tdir = S.LEGACY_TEACHER_DIR
    ckpt = os.path.join(tdir, f"teacher_best_{subj_tag}_binary.pth")
    print(f"教师目录: {tdir}")
    print(f"权重: {ckpt}  存在={os.path.exists(ckpt)}")

    # ---------- 电机导联集合（从 ckpt 自动推断）----------
    name, dim, channels = S.infer_motor_set_from_ckpt(ckpt)
    motor_channels = channels or list(OPENBMI_CHANNEL_NAMES_62)
    print(f"电机导联集: '{name}' d={dim} → 使用 {len(motor_channels)} 个导联")

    # ---------- 数据 ----------
    X_all, y_all, run_all = load_subject_data(S.DATA_ROOT, subj)
    y_all = map_labels_to_binary(y_all)
    masks, blocks, info = load_or_make_split(
        os.path.join(tdir, f"split_{subj_tag}.npz"), y_all, run_all,
        min_per_class=12, verbose=True)
    block_all = assign_blocks(run_all, y_all, strategy=info['strategy'],
                              **info.get('params', {}))

    ch_stu = get_channel_indices(S.STUDENT_CHANNELS_2)
    X_train_full = X_all[masks['train']].astype(np.float32)
    X_train_sub_raw = X_train_full[:, ch_stu, :]
    R = compute_reference_covariance([X_train_sub_raw])
    X_train_sub = apply_alignment(X_train_sub_raw, R).astype(np.float32)

    # ---------- 教师 ----------
    C_ref = compute_riemann_mean(compute_covariances(X_train_full))
    teacher = S.RiemannTangentConformerTeacher(
        n_chans=X_train_full.shape[1], input_window_samples=X_train_full.shape[2],
        motor_channels=motor_channels).to(device)
    teacher.load_state_dict(torch.load(ckpt, map_location=device))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.tsm.set_reference(C_ref)

    # ---------- 投影器 ----------
    log_covs = []
    with torch.no_grad():
        for i in range(0, len(X_train_full), 32):
            xb = torch.tensor(X_train_full[i:i + 32]).to(device)
            log_covs.append(teacher.tsm(xb)[1].cpu())
    log_covs = torch.cat(log_covs)
    print(f"教师 LEM 张量: {tuple(log_covs.shape)}")
    k = min(S.N_SUBSPACE_DIM, len(motor_channels))
    proj = SubspacePrincipalDirections(
        motor_indices=get_channel_indices(motor_channels),
        n_motor=len(motor_channels), subspace_dim=k).fit(log_covs).to(device)
    print(f"✅ 投影器构建成功 | basis={tuple(proj.basis.shape)}")
    print(f"   谱(前8) = {proj.spectrum_report()}")
    ang = proj.principal_angles(log_covs.to(device))
    print(f"   主方向夹角余弦 = {np.round(ang, 4)}")

    with torch.no_grad():
        t_spec = proj.project(log_covs.to(device))
    print(f"   教师对数谱: shape={tuple(t_spec.shape)} "
          f"mean={t_spec.mean(0).cpu().numpy().round(4)} "
          f"std={t_spec.std(0).cpu().numpy().round(4)} "
          f"finite={bool(torch.isfinite(t_spec).all())}")

    # ---------- 学生 ----------
    student = S.FBCSPLiteNet(in_channels=2, samples=X_train_sub.shape[2],
                             use_rvrd=True, use_attn=True,
                             virtual_channels=S.N_VIRTUAL_CHANNELS).to(device)
    criterion = S.ReliabilitySelectiveDistillLoss(
        projector=proj, use_rsd=True, use_crld=True, use_crma=True,
        alpha_ce=0.5, alpha_logit=0.3, alpha_riemann=0.15, alpha_feat=0.05,
        alpha_attn=0.05, base_T=2.0, T_min=S.T_EFF_MIN, T_max=S.T_EFF_MAX,
        base_weight=S.BASE_WEIGHT, tau_conf=S.TAU_CONF)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train_full), torch.tensor(X_train_sub),
                      torch.tensor(y_all[masks['train']], dtype=torch.long)),
        batch_size=min(32, len(X_train_full)), shuffle=True, drop_last=False)

    print(f"\n开始训练 {args.epochs} epoch（监控 CRMA 重建误差与特征余弦）")
    print(f"{'ep':>4} | {'CE':>7} | {'logitKD':>8} | {'LEM':>7} | {'featCos':>8} | {'T_eff':>6}")
    print("-" * 62)
    hist = []
    for ep in range(args.epochs):
        student.train()
        ce_l, lg_l, lem_l, cos_l, te_l, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for xf, xs, y in loader:
            xf, xs, y = xf.to(device), xs.to(device), y.to(device)
            opt.zero_grad()
            with torch.no_grad():
                t_out = teacher(xf, return_all=True)
            s_out = student(xs, return_features=True)
            loss = criterion(s_out, y, t_out)
            loss.backward()
            opt.step()
            ld = criterion.last_loss_dict
            st = criterion.last_stats
            ce_l += ld['ce']; lg_l += ld['logit']; lem_l += ld['riemann']
            cos_l += float(F.cosine_similarity(
                s_out['features_eeg'], t_out['eeg_feature_map'], dim=1).mean())
            te_l += st['T_eff_mean']; nb += 1
        rec = dict(ep=ep + 1, ce=ce_l / nb, logit=lg_l / nb, lem=lem_l / nb,
                   cos=cos_l / nb, teff=te_l / nb)
        hist.append(rec)
        if (ep + 1) % args.report_every == 0 or ep == 0:
            print(f"{rec['ep']:>4} | {rec['ce']:>7.4f} | {rec['logit']:>8.4f} | "
                  f"{rec['lem']:>7.4f} | {rec['cos']:>8.4f} | {rec['teff']:>6.3f}")

    # ---------- 结论 ----------
    first, last = hist[0], hist[-1]
    print("\n" + "=" * 62)
    print(f"LEM 损失:  {first['lem']:.4f} → {last['lem']:.4f}  "
          f"({'✅ 下降' if last['lem'] < first['lem'] * 0.98 else '⚠️ 未明显下降'})")
    print(f"特征余弦:  {first['cos']:.4f} → {last['cos']:.4f}  "
          f"({'✅ 上升' if last['cos'] > first['cos'] + 1e-3 else '⚠️ 未上升'})")
    print(f"CE:        {first['ce']:.4f} → {last['ce']:.4f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
