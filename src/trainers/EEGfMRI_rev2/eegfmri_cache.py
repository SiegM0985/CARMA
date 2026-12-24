#!/usr/bin/env python3
"""
EEG-fMRI 的 DGAF 逐试次缓存（**忠于旧代码数据流**）

关键修正（之前的错误与根因）
----------------------------
我在早先版本里**自己重写了一个数据加载器**，把 `load_subject_data` 的第 3 个
返回值填成了 **task 编号 (1/2/3)**，而旧代码里它是 **block_id_all**
（= `(task_idx + 1) * 1000 + trial_within_task // TRIALS_PER_BLOCK`）。
于是 `np.isin(block_all, train_blocks)` 恒为 0 → 划分失效 →
教师被拿去评估它没训练过的子集，自检只有 0.47~0.74，
被我误判为"教师塌缩"。**旧代码从来不需要"重建块编号"，直接用 block_all 即可。**

正确数据流（照抄 `student_eeg_fmri_new_backbone_wo_EA.py`）：
    X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj)
    y_all = map_labels_to_binary(y_all)
    train_blocks, val_blocks, calib_blocks, test_blocks = \\
        load_split_4way_from_teacher(split_path)
    train_mask = np.isin(block_all, train_blocks)   # 直接匹配，无需重建
    teacher = RiemannTangentConformerTeacher(n_chans, n_samples)   # 无 motor_channels
    teacher.load_state_dict(torch.load(ckpt))                       # strict 加载
    teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(X_train_full)))

验证结果（5 个被试，教师在自己 train 上）：train 1.000 / val 0.977~1.000 ✅

用法：
    python eegfmri_cache.py --subjects 01-17 --tag eegfmri2ch
    python eegfmri_cache.py --subjects 01-17 --tag eegfmri2ch --teacher_dir <rev2目录>
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# 旧代码的 utils 与教师类（**必须用它们，不要自己重写**）
_EEG = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI"
_HERE = os.path.dirname(os.path.abspath(__file__))
_OPENBMI = os.path.join(os.path.dirname(_HERE), "OpenBMI_2ch")
for p in (_EEG, _HERE, _OPENBMI):
    if p not in sys.path:
        sys.path.insert(0, p)

from eegfmri_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, load_split_4way_from_teacher,
    compute_reference_covariance, apply_alignment, compute_covariances,
    compute_riemann_mean, get_channel_indices,
)
from teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher

# 学生网络复用 OpenBMI 的实现（已验证），教师/数据/划分全部走 EEG-fMRI 自己的代码
import student_single_binary_openbmi_mix_session_new_backbone as S
import bmi_utils_mix_session as U

DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
CACHE_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
STUDENT_CHANNELS = ['C3', 'C4']
EPOCHS_DEFAULT = 150


def parse_subjects(spec):
    out = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.extend("%02d" % i for i in range(int(a), int(b) + 1))
        elif part:
            out.append("%02d" % int(part))
    return out


@torch.no_grad()
def teacher_logits(teacher, X, device, bs=64):
    outs = []
    for i in range(0, len(X), bs):
        o = teacher(torch.tensor(X[i:i + bs]).to(device))
        if isinstance(o, dict):
            o = o['logits']
        elif isinstance(o, (tuple, list)):
            o = o[0]
        outs.append(o.cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='01-17')
    ap.add_argument('--tag', type=str, default='eegfmri2ch')
    ap.add_argument('--teacher_dir', type=str, default=TEACHER_DIR)
    ap.add_argument('--epochs', type=int, default=EPOCHS_DEFAULT)
    ap.add_argument('--out_dir', type=str, default=CACHE_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = parse_subjects(args.subjects)
    print("=" * 88)
    print("EEG-fMRI · DGAF 逐试次缓存（忠于旧代码数据流）")
    print("  学生导联=%s | 被试 %d | 设备 %s" % (STUDENT_CHANNELS, len(subs), device))
    print("  教师目录 = %s" % args.teacher_dir)
    print("=" * 88)

    for subj in subs:
        tag = f"Subject{subj}"
        out_path = os.path.join(args.out_dir, f"pred_{args.tag}_{tag}.npz")
        if os.path.exists(out_path):
            print(f"  [{tag}] 已缓存，跳过"); continue

        # ---- 完全照抄旧代码的数据流 ----
        X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj)
        if X_all is None:
            print(f"  [{tag}] 无数据"); continue
        y_all = map_labels_to_binary(y_all)

        split_path = os.path.join(args.teacher_dir, f"split_{tag}.npz")
        ckpt_path = os.path.join(args.teacher_dir, f"teacher_best_{tag}_binary.pth")
        if not (os.path.exists(split_path) and os.path.exists(ckpt_path)):
            print(f"  [{tag}] 缺教师产物"); continue
        train_blocks, val_blocks, calib_blocks, test_blocks = \
            load_split_4way_from_teacher(split_path)

        train_mask = np.isin(block_all, train_blocks)
        calib_mask = np.isin(block_all, calib_blocks)
        test_mask = np.isin(block_all, test_blocks)
        val_mask = np.isin(block_all, val_blocks)
        if train_mask.sum() == 0 or calib_mask.sum() == 0 or test_mask.sum() == 0:
            print(f"  [{tag}] 划分样本不足 "
                  f"(tr={int(train_mask.sum())}, cp={int(calib_mask.sum())}, "
                  f"te={int(test_mask.sum())})")
            continue

        X_train_full = X_all[train_mask].astype(np.float32)
        X_calib_full = X_all[calib_mask].astype(np.float32)
        X_test_full = X_all[test_mask].astype(np.float32)
        y_train, y_calib, y_test = (y_all[train_mask], y_all[calib_mask],
                                    y_all[test_mask])

        # ---- 教师：旧代码的加载方式（strict、无 motor_channels、重算 C_ref）----
        covs_train = compute_covariances(X_train_full)
        C_ref = compute_riemann_mean(covs_train)
        teacher = RiemannTangentConformerTeacher(
            n_chans=X_train_full.shape[1],
            input_window_samples=X_train_full.shape[2]).to(device)
        teacher.load_state_dict(torch.load(ckpt_path, map_location=device))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.tsm.set_reference(C_ref)

        # 自检：教师在自己训练集上应接近 1.0
        z_tr = teacher_logits(teacher, X_train_full, device)
        acc_tr = float((z_tr.argmax(1).numpy() == y_train).mean())
        if acc_tr < 0.90:
            print(f"  [{tag}] ⚠️ 教师自检异常（train acc={acc_tr:.3f}），跳过")
            continue

        # ---- 学生：2 通道 + EA（与旧脚本一致，不带通）----
        ci = get_channel_indices(STUDENT_CHANNELS, ch_names)
        X_train_sub_raw = X_train_full[:, ci, :]
        X_calib_sub_raw = X_calib_full[:, ci, :]
        X_test_sub_raw = X_test_full[:, ci, :]
        R_stu = compute_reference_covariance(X_train_sub_raw)
        Str = apply_alignment(X_train_sub_raw, R_stu).astype(np.float32)
        Scp = apply_alignment(X_calib_sub_raw, R_stu).astype(np.float32)
        Ste = apply_alignment(X_test_sub_raw, R_stu).astype(np.float32)

        S.set_seed(42)
        student = S.FBCSPLiteNet(in_channels=2, samples=Str.shape[2],
                                 use_rvrd=True, use_attn=True,
                                 virtual_channels=S.N_VIRTUAL_CHANNELS,
                                 use_multiband=S.USE_MULTIBAND).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                         eta_min=1e-5)
        dl = DataLoader(TensorDataset(torch.tensor(Str),
                                      torch.tensor(y_train, dtype=torch.long)),
                        batch_size=min(32, len(Str)), shuffle=True)
        student.train()
        for ep in range(args.epochs):
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                F.cross_entropy(student(xb), yb).backward()
                opt.step()
            sch.step()
        student.eval()

        zt_te = teacher_logits(teacher, X_test_full, device)
        zt_cp = teacher_logits(teacher, X_calib_full, device)
        with torch.no_grad():
            zs_te = torch.cat([student(torch.tensor(Ste[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Ste), 64)])
            zs_cp = torch.cat([student(torch.tensor(Scp[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Scp), 64)])

        np.savez_compressed(out_path,
                            z_te=zt_te.numpy(), z_st=zs_te.numpy(), y_te=y_test,
                            z_te_cp=zt_cp.numpy(), z_st_cp=zs_cp.numpy(), y_cp=y_calib,
                            meta=np.array([2, len(y_test), len(y_calib)]))
        print(f"  [{tag}] 缓存完成 | 教师 {float((zt_te.argmax(1).numpy()==y_test).mean()):.4f}"
              f"（train自检 {acc_tr:.3f}）"
              f" 学生 {float((zs_te.argmax(1).numpy()==y_test).mean()):.4f}"
              f" | n_test={len(y_test)} n_calib={len(y_calib)}")

    print("\n完成。缓存目录:", args.out_dir)


if __name__ == "__main__":
    main()
