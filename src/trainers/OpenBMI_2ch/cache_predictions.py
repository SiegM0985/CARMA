#!/usr/bin/env python3
"""
缓存每个被试的学生模型 + 逐试次预测（师生协作模块的基础设施）

为什么需要：现有管线只写汇总 CSV，不保存学生权重、也不保存逐试次 logits，
导致无法做"逐试次级"的融合/仲裁/弃权分析。本脚本把这两个都落盘。

产物（每个被试一个 .npz）：
    z_te   教师 test logits [N,2]（62 通道）
    z_st   学生 test logits [N,2]（2 通道）
    y_te   标签
    z_te_cp / z_st_cp / y_cp   标定集（calibCP）上的同样内容
    （仲裁器只能在 calibCP 上训练，test 严格不可见）

用法：
    python cache_predictions.py --subjects 001-054 --tag cache2ch
    python cache_predictions.py --subjects 001-054 --student_channels 8 --tag cache8ch
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import student_single_binary_openbmi_mix_session_new_backbone as S
from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    load_or_make_split, compute_reference_covariance, apply_alignment,
    compute_covariances, compute_riemann_mean, bandpass_fft,
    MOTOR_CHANNELS_8, STUDENT_CHANNELS_2, OPENBMI_CHANNEL_NAMES_62,
)

CACHE_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"


def parse_subjects(spec):
    out = []
    for part in spec.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.extend("%03d" % i for i in range(int(a), int(b) + 1))
        elif part:
            out.append("%03d" % int(part))
    return out


@torch.no_grad()
def teacher_logits(teacher, X, device, bs=64):
    outs = []
    for i in range(0, len(X), bs):
        o = teacher(torch.tensor(X[i:i + bs]).to(device))
        o = o[0] if isinstance(o, (tuple, list)) else o
        outs.append(o.cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='001-054')
    ap.add_argument('--student_channels', type=str, default='2')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--tag', type=str, default='cache2ch')
    ap.add_argument('--out_dir', type=str, default=CACHE_DIR)
    ap.add_argument('--use_bandpass', action='store_true', default=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = parse_subjects(args.subjects)

    ch_names = (list(STUDENT_CHANNELS_2) if str(args.student_channels) == '2'
                else list(MOTOR_CHANNELS_8))
    print("=" * 84)
    print("缓存师生逐试次预测 | 学生导联=%s | 被试 %d 个 | 设备 %s"
          % (ch_names, len(subs), device))
    print("=" * 84)

    for subj in subs:
        tag = S.subject_tag(subj)
        out_path = os.path.join(args.out_dir, f"pred_{args.tag}_{tag}.npz")
        if os.path.exists(out_path):
            print(f"  [{tag}] 已缓存，跳过")
            continue
        X, y, run = load_subject_data(S.DATA_ROOT, subj)
        if X is None:
            print(f"  [{tag}] 无数据"); continue
        y = map_labels_to_binary(y)
        td = S.TEACHER_CKPT_DIR
        sp = os.path.join(td, f"split_{tag}.npz")
        ck = os.path.join(td, f"teacher_best_{tag}_binary.pth")
        if not os.path.exists(sp):
            td = S.LEGACY_TEACHER_DIR
            sp, ck = os.path.join(td, f"split_{tag}.npz"), os.path.join(td, f"teacher_best_{tag}_binary.pth")
        if not (os.path.exists(sp) and os.path.exists(ck)):
            print(f"  [{tag}] 缺教师产物"); continue
        try:
            masks, blocks, info = S.load_or_make_split(sp, y, run, verbose=False)
        except Exception as e:
            print(f"  [{tag}] 划分失败: {str(e)[:60]}"); continue

        Xtr = bandpass_fft(X[masks['train']].astype(np.float32))
        Xcp = bandpass_fft(X[masks['calibCP']].astype(np.float32))
        Xte = bandpass_fft(X[masks['test']].astype(np.float32))
        ytr, ycp, yte = y[masks['train']], y[masks['calibCP']], y[masks['test']]
        if min(np.bincount(yte, minlength=2)) < 3 or min(np.bincount(ytr, minlength=2)) < 3:
            print(f"  [{tag}] 类别不足"); continue

        try:
            _n, dim, mc = S.infer_motor_set_from_ckpt(ck)
            if mc is None or dim != Xtr.shape[1]:
                mc = list(OPENBMI_CHANNEL_NAMES_62)
            teacher = S.RiemannTangentConformerTeacher(
                n_chans=Xtr.shape[1], input_window_samples=Xtr.shape[2],
                motor_channels=mc).to(device)
            sd = torch.load(ck, map_location=device)
            own = set(teacher.state_dict().keys())
            teacher.load_state_dict({k: v for k, v in sd.items()
                                     if k in own and
                                     tuple(v.shape) == tuple(teacher.state_dict()[k].shape)},
                                    strict=False)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(Xtr)))
        except Exception as e:
            print(f"  [{tag}] 教师加载失败: {str(e)[:70]}"); continue

        # ---- 学生（纯 CE 训练，与主管线同超参；不做蒸馏以便干净对照）----
        ci = get_channel_indices(ch_names)
        R = compute_reference_covariance([Xtr[:, ci, :]])
        Str = apply_alignment(Xtr[:, ci, :], R).astype(np.float32)
        Scp = apply_alignment(Xcp[:, ci, :], R).astype(np.float32)
        Ste = apply_alignment(Xte[:, ci, :], R).astype(np.float32)

        S.set_seed(42)
        student = S.FBCSPLiteNet(in_channels=len(ch_names), samples=Str.shape[2],
                                 use_rvrd=True, use_attn=True,
                                 virtual_channels=S.N_VIRTUAL_CHANNELS,
                                 use_multiband=S.USE_MULTIBAND).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        loader = DataLoader(TensorDataset(torch.tensor(Str), torch.tensor(ytr, dtype=torch.long)),
                            batch_size=min(32, len(Str)), shuffle=True)
        student.train()
        for ep in range(args.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                F.cross_entropy(student(xb), yb).backward()
                opt.step()
            sch.step()
        student.eval()

        zt_te = teacher_logits(teacher, Xte, device)
        zt_cp = teacher_logits(teacher, Xcp, device)
        with torch.no_grad():
            zs_te = torch.cat([student(torch.tensor(Ste[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Ste), 64)])
            zs_cp = torch.cat([student(torch.tensor(Scp[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Scp), 64)])

        np.savez_compressed(
            out_path,
            z_te=zt_te.numpy(), z_st=zs_te.numpy(), y_te=yte,
            z_te_cp=zt_cp.numpy(), z_st_cp=zs_cp.numpy(), y_cp=ycp,
            meta=np.array([len(ch_names), len(yte), len(ycp)]))
        acc_t = float((zt_te.argmax(1).numpy() == yte).mean())
        acc_s = float((zs_te.argmax(1).numpy() == yte).mean())
        print(f"  [{tag}] 缓存完成 | 教师 {acc_t:.4f} 学生 {acc_s:.4f} | n_test={len(yte)}")

    print("\n完成。缓存目录:", args.out_dir)


if __name__ == "__main__":
    main()
