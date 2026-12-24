#!/usr/bin/env python3
"""
WBCIC 的 DGAF 逐试次缓存（正确版）

关键教训（本轮踩过的坑，务必保留）
----------------------------------
1. **必须用 WBCIC 自己的教师类 `RiemannEEGConformerTeacher`**。
   它与 OpenBMI 的 `RiemannTangentConformerTeacher` 的 state_dict key 几乎相同
   （只差 aux 头），但 **forward 实现不同** —— 用 OpenBMI 的类加载 WBCIC 权重，
   教师在自己训练集上只有 53% 准确率（随机水平）。**不要跨数据集复用教师类。**
2. WBCIC 的 `TangentSpaceMapping.forward` 依赖 `C_ref_inv_sqrt`；
   必须按原脚本那样 `set_reference(compute_riemann_mean(compute_covariances(X_train)))`。
3. `WBCIC_CHANNEL_NAMES_58` 只有 57 个名字但数据有 58 通道 → 补占位名。
4. run_id = session*100 + 块号，grain = 每 40 试次一块；trial 数 = 3 ses × 200。

划分沿用教师的 4 路划分（实测 train 360 与 calib/test 80 完全不重叠，
因此教师 logits 在 calib/test 上是诚实的，无需重训教师）。
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPENBMI = os.path.join(os.path.dirname(_HERE), "OpenBMI_2ch")
_WBCIC_SRC = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC"
for p in (_WBCIC_SRC, _HERE, _OPENBMI):
    if p not in sys.path:
        sys.path.insert(0, p)

# 学生网络复用 OpenBMI 的实现（已验证）
import student_single_binary_openbmi_mix_session_new_backbone as S
import bmi_utils_mix_session as U
# 教师与数据用 WBCIC 自己的
import wbcic_utils_new_backbone as W
from teacher_single_binary_new_backbone import RiemannEEGConformerTeacher

WBCIC_DATA = r"D:\Coding\WBCIC"
WBCIC_TEACHER = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
CACHE_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
STUDENT_CHANNELS_2 = ['C3', 'C4']
BANDPASS = (8.0, 30.0)
N_CHANS = 58


def wbcic_montage():
    names = list(W.WBCIC_CHANNEL_NAMES_58)
    if len(names) < N_CHANS:
        names = names + [f"CH{i+1:02d}" for i in range(len(names), N_CHANS)]
    return names[:N_CHANS]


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
        if isinstance(o, dict):
            o = o['logits']
        elif isinstance(o, (tuple, list)):
            o = o[0]
        outs.append(o.cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='001-051')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--tag', type=str, default='wbcic2ch')
    ap.add_argument('--out_dir', type=str, default=CACHE_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = parse_subjects(args.subjects)
    ch58 = wbcic_montage()
    print("=" * 84)
    print("WBCIC · DGAF 逐试次缓存 | 学生导联=%s | 被试 %d | 设备 %s"
          % (STUDENT_CHANNELS_2, len(subs), device))
    print("=" * 84)

    for subj in subs:
        tag = f"sub-{subj}"
        out_path = os.path.join(args.out_dir, f"pred_{args.tag}_{tag}.npz")
        if os.path.exists(out_path):
            print(f"  [{tag}] 已缓存，跳过"); continue
        try:
            X, y, run = W.load_subject_data(WBCIC_DATA, subj)
        except Exception as e:
            print(f"  [{tag}] 读取失败 {type(e).__name__}: {str(e)[:60]}"); continue
        if X is None:
            print(f"  [{tag}] 无数据"); continue
        y = W.map_labels_to_binary(y)

        sp = os.path.join(WBCIC_TEACHER, f"split_{tag}.npz")
        ck = os.path.join(WBCIC_TEACHER, f"teacher_best_{tag}_binary.pth")
        if not (os.path.exists(sp) and os.path.exists(ck)):
            print(f"  [{tag}] 缺教师产物"); continue
        tb, vb, cb, teb = W.load_split_4way_from_teacher(sp)
        m_tr, m_cp, m_te = (np.isin(run, tb), np.isin(run, cb), np.isin(run, teb))

        # 关键（实测教训）：**WBCIC 教师是在“原始输入”上训练的**。
        # 实测：教师在自己训练集上 raw=1.000（51/51 全部 >0.9），
        #       但输入做 8-30Hz 带通后掉到 0.628（中位）→ 带通会毁掉教师。
        # 因此这里**教师吃原始**、**学生吃带通**：
        #   · 教师：保持它所训练时的输入分布
        #   · 学生：带通是已证有效的预处理（OpenBMI 上 +2.26pp, p=0.0036）
        # 这不是不公平：DGAF 要测的是“低通道学生 vs 全通道教师”的协作，
        # 各自用自己最优的输入是合理设定。
        Xtr_raw = X[m_tr].astype(np.float32)
        Xcp_raw = X[m_cp].astype(np.float32)
        Xte_raw = X[m_te].astype(np.float32)
        Xtr = U.bandpass_fft(Xtr_raw, band=BANDPASS)
        Xcp = U.bandpass_fft(Xcp_raw, band=BANDPASS)
        Xte = U.bandpass_fft(Xte_raw, band=BANDPASS)
        ytr, ycp, yte = y[m_tr], y[m_cp], y[m_te]
        if min(np.bincount(yte, minlength=2)) < 5 or min(np.bincount(ytr, minlength=2)) < 5:
            print(f"  [{tag}] 类别不足"); continue

        # ---- 教师：WBCIC 自己的类 + 原脚本的 set_reference 流程（原始输入）----
        try:
            teacher = RiemannEEGConformerTeacher(n_chans=Xtr_raw.shape[1]).to(device)
            teacher.load_state_dict(torch.load(ck, map_location=device))
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False
            teacher.tsm.set_reference(
                W.compute_riemann_mean(W.compute_covariances(Xtr_raw)))
        except Exception as e:
            print(f"  [{tag}] 教师加载失败 {type(e).__name__}: {str(e)[:70]}"); continue

        # 自检：教师在自己的训练集上应显著高于随机（预期 >0.9）
        z_tr = teacher_logits(teacher, Xtr_raw, device)
        acc_tr = float((z_tr.argmax(1).numpy() == ytr).mean())
        if acc_tr < 0.75:
            print(f"  [{tag}] ⚠️ 教师自检异常（train acc={acc_tr:.3f}），跳过以免污染缓存")
            continue

        # ---- 学生（2 通道，纯 CE，与 OpenBMI 缓存协议一致）----
        ci = U.get_channel_indices(STUDENT_CHANNELS_2, ch58)
        R = U.compute_reference_covariance([Xtr[:, ci, :]])
        Str = U.apply_alignment(Xtr[:, ci, :], R).astype(np.float32)
        Scp = U.apply_alignment(Xcp[:, ci, :], R).astype(np.float32)
        Ste = U.apply_alignment(Xte[:, ci, :], R).astype(np.float32)

        S.set_seed(42)
        student = S.FBCSPLiteNet(in_channels=2, samples=Str.shape[2],
                                 use_rvrd=True, use_attn=True,
                                 virtual_channels=S.N_VIRTUAL_CHANNELS,
                                 use_multiband=S.USE_MULTIBAND).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        loader = DataLoader(TensorDataset(torch.tensor(Str),
                                          torch.tensor(ytr, dtype=torch.long)),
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

        zt_te = teacher_logits(teacher, Xte_raw, device)
        zt_cp = teacher_logits(teacher, Xcp_raw, device)
        with torch.no_grad():
            zs_te = torch.cat([student(torch.tensor(Ste[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Ste), 64)])
            zs_cp = torch.cat([student(torch.tensor(Scp[i:i + 64]).to(device)).cpu()
                               for i in range(0, len(Scp), 64)])

        np.savez_compressed(out_path,
                            z_te=zt_te.numpy(), z_st=zs_te.numpy(), y_te=yte,
                            z_te_cp=zt_cp.numpy(), z_st_cp=zs_cp.numpy(), y_cp=ycp,
                            meta=np.array([2, len(yte), len(ycp)]))
        acc_t = float((zt_te.argmax(1).numpy() == yte).mean())
        acc_s = float((zs_te.argmax(1).numpy() == yte).mean())
        print(f"  [{tag}] 缓存完成 | 教师 {acc_t:.4f}（train自检 {acc_tr:.3f}）"
              f" 学生 {acc_s:.4f} | n_test={len(yte)}")

    print("\n完成。缓存目录:", args.out_dir)


if __name__ == "__main__":
    main()
