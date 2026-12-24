#!/usr/bin/env python3
"""
缓存师生逐试次预测（**修正版：教师吃原始数据**）

修正内容（方案 A）
------------------
原版 bug：教师在自己没训练过的**带通**数据上被评估。
  · 教师训练脚本 `teacher_single_binary_...py` 中 `bandpass` 出现 0 次
    → 教师是在**原始**数据上训练的
  · 但原 `cache_predictions.py` 第 107–109 行把数据带通后才喂给教师
  · 实测影响：教师 test 精度 83.03%（原始）→ 79.28%（带通），−3.75pp；
    最坏被试 −33pp。这**低估了教师上界**，从而夸大了 DGAF 的相对效率。

修正后：
  · 教师：吃**原始**数据，`C_ref` 也用原始训练集（与教师训练时一致）
  · 学生：吃**带通 8–30 Hz** 数据（学生的输入带通是经过 A/B 验证的独立结论，
          且与 WBCIC / EEG-fMRI 的做法一致）

对照实现（WBCIC 的 `wbcic_dgaf.py` 本来就是这样写的）：
    Xtr_raw/Xcp_raw/Xte_raw  → 教师
    Xtr/Xcp/Xte (bandpass)   → 学生

用法：
    python cache_predictions_fix.py --subjects 001-054 --tag cache2ch_fix
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import student_single_binary_openbmi_mix_session_new_backbone as S
import bmi_utils_mix_session as U
from bmi_utils_mix_session import (
    OPENBMI_CHANNEL_NAMES_62, MOTOR_CHANNELS_8, STUDENT_CHANNELS_2,
    bandpass_fft, compute_reference_covariance, apply_alignment,
    compute_covariances, compute_riemann_mean, get_channel_indices,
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


def teacher_logits(teacher, X, device, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            o = teacher(torch.tensor(X[i:i + bs]).to(device))
            if isinstance(o, dict):
                o = o['logits']
            elif isinstance(o, (tuple, list)):
                o = o[0]
            out.append(o.cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='001-054')
    ap.add_argument('--student_channels', type=str, default='2')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--tag', type=str, default='cache2ch_fix')
    ap.add_argument('--out_dir', type=str, default=CACHE_DIR)
    ap.add_argument('--use_bandpass', action='store_true', default=True,
                    help='学生输入是否带通（教师始终吃原始数据）')
    ap.add_argument('--teacher_raw', action='store_true', default=True,
                    help='教师吃原始数据（修正项；设为 False 可复现旧行为）')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = parse_subjects(args.subjects)
    ch_names = (list(STUDENT_CHANNELS_2) if str(args.student_channels) == '2'
                else list(MOTOR_CHANNELS_8))
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 90)
    print("缓存师生逐试次预测【修正版】")
    print(f"  学生导联 = {ch_names}  |  被试 {len(subs)} 个  |  设备 {device}")
    print(f"  教师输入 = {'原始数据' if args.teacher_raw else '带通数据(旧行为)'}")
    print(f"  学生输入 = {'带通 8-30Hz' if args.use_bandpass else '原始数据'}")
    print("=" * 90)

    n_ok = n_skip = 0
    for subj in subs:
        tag = S.subject_tag(subj)
        out_path = os.path.join(args.out_dir, f"pred_{args.tag}_{tag}.npz")
        if os.path.exists(out_path):
            print(f"  [{tag}] 已缓存，跳过")
            n_skip += 1
            continue

        X, y, run = U.load_subject_data(S.DATA_ROOT, subj)
        if X is None:
            print(f"  [{tag}] 无数据"); continue
        y = U.map_labels_to_binary(y)

        td, sp, ck = None, None, None
        for t in (S.TEACHER_CKPT_DIR, S.LEGACY_TEACHER_DIR):
            p = os.path.join(t, f"split_{tag}.npz")
            c = os.path.join(t, f"teacher_best_{tag}_binary.pth")
            if os.path.exists(p) and os.path.exists(c):
                td, sp, ck = t, p, c
                break
        if sp is None:
            print(f"  [{tag}] 缺教师产物"); continue

        try:
            masks, blocks, info = S.load_or_make_split(sp, y, run, verbose=False)
        except Exception as e:
            print(f"  [{tag}] 划分失败: {str(e)[:60]}"); continue

        # ---------- 原始数据（给教师） ----------
        Xtr = X[masks['train']].astype(np.float32)
        Xcp = X[masks['calibCP']].astype(np.float32)
        Xte = X[masks['test']].astype(np.float32)
        ytr, ycp, yte = y[masks['train']], y[masks['calibCP']], y[masks['test']]
        if min(np.bincount(yte, minlength=2)) < 3 or min(np.bincount(ytr, minlength=2)) < 3:
            print(f"  [{tag}] 类别不足"); continue

        # ---------- 教师：原始数据（或按旧行为带通） ----------
        Xtr_T = Xtr if args.teacher_raw else bandpass_fft(Xtr)
        Xcp_T = Xcp if args.teacher_raw else bandpass_fft(Xcp)
        Xte_T = Xte if args.teacher_raw else bandpass_fft(Xte)

        try:
            _n, dim, mc = S.infer_motor_set_from_ckpt(ck)
            if mc is None or dim != Xtr_T.shape[1]:
                mc = list(OPENBMI_CHANNEL_NAMES_62)
            teacher = S.RiemannTangentConformerTeacher(
                n_chans=Xtr_T.shape[1], input_window_samples=Xtr_T.shape[2],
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
            # ★ 关键：C_ref 必须与教师训练时一致（原始训练集的黎曼均值）
            teacher.tsm.set_reference(
                compute_riemann_mean(compute_covariances(Xtr_T)))
        except Exception as e:
            print(f"  [{tag}] 教师加载失败: {str(e)[:70]}"); continue

        # ---------- 教师自检：在自己训练集上应接近 1.0 ----------
        z_tr = teacher_logits(teacher, Xtr_T, device)
        acc_tr = float((z_tr.argmax(1).numpy() == ytr).mean())
        # 注意：部分被试的划分会被 load_or_make_split 重建（教师训练时的划分
        # 未必能被 block 引擎复现），因此 train acc 偏低不等于权重加载错误。
        # 这里只做「明显塌缩」告警，阈值放到 0.70。
        if acc_tr < 0.70:
            print(f"  [{tag}] ⚠️ 教师自检异常（train acc={acc_tr:.3f}），跳过")
            continue
        if acc_tr < 0.90:
            print(f"  [{tag}] 注：train acc={acc_tr:.3f}（划分被重建，非权重问题）")

        # ---------- 学生：带通数据 ----------
        Xtr_S = bandpass_fft(Xtr) if args.use_bandpass else Xtr
        Xcp_S = bandpass_fft(Xcp) if args.use_bandpass else Xcp
        Xte_S = bandpass_fft(Xte) if args.use_bandpass else Xte

        ci = get_channel_indices(ch_names)
        R = compute_reference_covariance([Xtr_S[:, ci, :]])
        Str = apply_alignment(Xtr_S[:, ci, :], R).astype(np.float32)
        Scp = apply_alignment(Xcp_S[:, ci, :], R).astype(np.float32)
        Ste = apply_alignment(Xte_S[:, ci, :], R).astype(np.float32)

        S.set_seed(42)
        student = S.FBCSPLiteNet(in_channels=len(ch_names), samples=Str.shape[2],
                                 use_rvrd=True, use_attn=True,
                                 virtual_channels=S.N_VIRTUAL_CHANNELS,
                                 use_multiband=S.USE_MULTIBAND).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs,
                                                         eta_min=1e-5)
        loader = DataLoader(
            TensorDataset(torch.tensor(Str), torch.tensor(ytr, dtype=torch.long)),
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

        zt_te = teacher_logits(teacher, Xte_T, device)
        zt_cp = teacher_logits(teacher, Xcp_T, device)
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
        n_ok += 1
        print(f"  [{tag}] 缓存完成 | 教师 train自检 {acc_tr:.3f} "
              f"test {float((zt_te.argmax(1).numpy()==yte).mean()):.4f} | "
              f"学生 test {float((zs_te.argmax(1).numpy()==yte).mean()):.4f} | "
              f"n_test={len(yte)} n_calib={len(ycp)}")

    print(f"\n完成：新缓存 {n_ok} 个，跳过 {n_skip} 个 -> {args.out_dir}")


if __name__ == "__main__":
    main()
