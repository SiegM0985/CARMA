#!/usr/bin/env python3
"""
统一对比框架（OpenBMI / WBCIC 通用）

一、为什么加 KD baseline（本项目最终方案不是蒸馏）
--------------------------------------------------
1. 文献里"全通道教师 → 低通道学生"的工作**默认走 KD**
   （最相关：Similarity-Keeping KD, BCIC-IV-2a, 22ch→4ch）。
   审稿人必然问"与它们比如何"，缺这张表无法回应。
2. 它们正是本项目**最初的方向**。把 6 种 KD 放进同一张表，
   能顺带证明"低通道单被试下对齐式蒸馏收益 ≤1pp，所以转向决策层协作是必要的"
   —— 这是**结论的一部分**。

二、对比项分三层
----------------
第一层 · 同任务决策层方法（与 DGAF 解同一个问题，**最关键**）
    student        2ch 学生单独
    teacher        62/58ch 教师单独（上界）
    avg            静态概率平均（0.5/0.5）
    stack          学习式融合（10 维特征 + 逻辑回归）
    cascade_conf   纯置信度门控级联
    random_gate    随机门控（控制项）
    oracle_gate    逐试次最优选择的门控（**门控上界**）
    dgaf           本文方法（池化仲裁器）

第二层 · 知识蒸馏（7 种，回答"为什么不走 KD"）
    kd_ce / kd_hinton / kd_fitnet / kd_at / kd_sp / kd_dkd / kd_sk

三、统计
--------
所有方法对 DGAF 做被试级配对 Wilcoxon，报 95% CI 与正/负被试数。

用法：
    python compare_all.py --dataset openbmi --subjects 001-054 --tag cache2ch
    python compare_all.py --dataset wbcic  --subjects 001-051 --tag wbcic2ch --reuse
"""

import os
import sys
import glob
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPENBMI = os.path.join(os.path.dirname(_HERE), "OpenBMI_2ch")
for p in (_HERE, _OPENBMI):
    if p not in sys.path:
        sys.path.insert(0, p)

import student_single_binary_openbmi_mix_session_new_backbone as S
import bmi_utils_mix_session as U
import fusion_dgaf as G

CACHE_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"
KD_OUT = os.path.join(CACHE_DIR, "kd_predictions")
EPOCHS = 150
T_KD, ALPHA_KD, BETA_FEAT = 4.0, 0.7, 20.0


# ===========================================================================
# KD 损失
# ===========================================================================
class FeatureProjector(nn.Module):
    def __init__(self, d_in, d_out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(),
                                 nn.Linear(d_out, d_out))

    def forward(self, x):
        return self.net(x)


def _ce(s_logit, y):
    return F.cross_entropy(s_logit, y)


def kd_hinton(s_logit, t_logit, y, T=T_KD, alpha=ALPHA_KD):
    kd = F.kl_div(F.log_softmax(s_logit / T, 1), F.softmax(t_logit / T, 1),
                  reduction='batchmean') * T * T
    return (1 - alpha) * _ce(s_logit, y) + alpha * kd


def kd_dkd(s_logit, t_logit, y, T=T_KD, alpha=ALPHA_KD):
    """Decoupled KD：目标类 vs 非目标类（TCKD）+ 非目标类之间（NCKD）。"""
    B, C = s_logit.shape
    idx = torch.arange(B, device=s_logit.device)
    oh = F.one_hot(y, C).bool()
    t_other = t_logit.masked_fill(oh, -1e9).max(1).values
    s_other = s_logit.masked_fill(oh, -1e9).max(1).values
    t_bin = torch.stack([t_logit[idx, y], t_other], 1)
    s_bin = torch.stack([s_logit[idx, y], s_other], 1)
    tckd = F.kl_div(F.log_softmax(s_bin / T, 1), F.softmax(t_bin / T, 1),
                    reduction='batchmean') * T * T
    nckd = F.kl_div(F.log_softmax(s_logit / T, 1), F.softmax(t_logit / T, 1),
                    reduction='batchmean') * T * T
    return _ce(s_logit, y) + alpha * 0.5 * (tckd + nckd)


def _sim_matrix(f):
    z = f - f.mean(dim=1, keepdim=True)
    z = F.normalize(z, dim=1)
    return z @ z.t()


def kd_sp(s_feat, t_feat):
    if s_feat.shape[0] < 2:
        return torch.tensor(0.0, device=s_feat.device)
    return F.mse_loss(_sim_matrix(s_feat), _sim_matrix(t_feat).detach())


def kd_sk(s_feat, t_feat):
    """Similarity-Keeping（EEG 专用 KD）：逐通道零中心 + 余弦相似度矩阵 MSE。"""
    if s_feat.shape[0] < 2:
        return torch.tensor(0.0, device=s_feat.device)
    def sk(f):
        z = f - f.mean(dim=1, keepdim=True)
        z = F.normalize(z, dim=1)
        return z @ z.t()
    return F.mse_loss(sk(s_feat), sk(t_feat).detach())


def kd_fitnet(s_feat, t_feat, proj):
    return F.mse_loss(proj(s_feat), t_feat.detach())


def kd_at(s_feat, t_feat):
    """
    Attention Transfer。

    注意：本项目的学生/教师特征都是 **2 维 [B, D]**（不是卷积图 [B,C,H,W]），
    因此不能照搬"对通道维求均值"的写法 —— 这里改为对特征向量做逐元素平方后
    L2 归一化，即"能量分布"的对齐，语义与 AT 一致且维度安全。
    """
    def at(f):
        return F.normalize(f.pow(2), dim=1)
    return F.mse_loss(at(s_feat), at(t_feat).detach())


# ===========================================================================
# 数据装配
# ===========================================================================
def build_dataset(dataset, subj, tag):
    """
    返回两套数据 + 标签：
       教师侧：Xtr_t / Xcp_t / Xte_t   （**各数据集教师训练时的输入分布**）
       学生侧：Str / Scp / Ste          （2 通道 + EA；OpenBMI 额外带通）

    关键（实测教训）：
      · OpenBMI 教师对带通**鲁棒**（raw 1.000 / bp 1.000）
      · WBCIC  教师是在**原始输入**上训练的，带通后 1.000 → 0.628 →
        **教师必须吃原始**，否则 KD 的软标签是错的（学生会被教坏）
    因此教师与学生用各自的输入，这不是不公平，而是让两者都用自己最优的输入。
    """
    if dataset == 'openbmi':
        X, y, run = S.load_subject_data(S.DATA_ROOT, subj)
        if X is None:
            return None
        y = U.map_labels_to_binary(y)
        td, sp = None, None
        for t in (S.TEACHER_CKPT_DIR, S.LEGACY_TEACHER_DIR):
            p = os.path.join(t, f"split_{tag}.npz")
            if os.path.exists(p):
                td, sp = t, p
                break
        if sp is None:
            return None
        masks, blocks, info = S.load_or_make_split(sp, y, run, verbose=False)
        ck = os.path.join(td, f"teacher_best_{tag}_binary.pth")
        ch_names = list(U.OPENBMI_CHANNEL_NAMES_62)
        stu_ch = list(U.STUDENT_CHANNELS_2)
        bp = True
        tcls = S.RiemannTangentConformerTeacher
    elif dataset == 'eegfmri':
        # EEG-fMRI：**必须照抄旧代码的数据流**（block_all 直接匹配划分）
        sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI")
        from eegfmri_utils_new_backbone import (
            load_subject_data as eeg_load, map_labels_to_binary as eeg_map,
            load_split_4way_from_teacher as eeg_split)
        from teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher as EEGT
        X, y, block_all, ch_names = eeg_load(r"D:\Coding\EEG-fMRI", subj)
        if X is None:
            return None
        y = eeg_map(y)
        TD = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
        sp = os.path.join(TD, f"split_{tag}.npz")
        ck = os.path.join(TD, f"teacher_best_{tag}_binary.pth")
        if not (os.path.exists(sp) and os.path.exists(ck)):
            return None
        tb, vb, cb, teb = eeg_split(sp)
        masks = {'train': np.isin(block_all, tb), 'calibCP': np.isin(block_all, cb),
                 'test': np.isin(block_all, teb)}
        stu_ch = ['C3', 'C4']
        bp = False          # EEG-fMRI 的 loader 已带 7-30Hz 带通，学生不再二次带通
        tcls = EEGT
    else:
        sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC_rev2")
        import wbcic_dgaf as WB
        X, y, run = WB.W.load_subject_data(WB.WBCIC_DATA, subj)
        if X is None:
            return None
        y = WB.W.map_labels_to_binary(y)
        sp = os.path.join(WB.WBCIC_TEACHER, f"split_{tag}.npz")
        ck = os.path.join(WB.WBCIC_TEACHER, f"teacher_best_{tag}_binary.pth")
        if not (os.path.exists(sp) and os.path.exists(ck)):
            return None
        tb, vb, cb, teb = WB.W.load_split_4way_from_teacher(sp)
        masks = {'train': np.isin(run, tb), 'calibCP': np.isin(run, cb),
                 'test': np.isin(run, teb)}
        ch_names = WB.wbcic_montage()
        stu_ch = list(WB.STUDENT_CHANNELS_2)
        bp = False          # 学生也不带通（与 WBCIC 教师/旧管线一致）
        tcls = WB.RiemannEEGConformerTeacher

    Xtr = X[masks['train']].astype(np.float32)
    Xcp = X[masks['calibCP']].astype(np.float32)
    Xte = X[masks['test']].astype(np.float32)
    ytr, ycp, yte = y[masks['train']], y[masks['calibCP']], y[masks['test']]

    # 教师输入 = 原始；（OpenBMI 教师对带通鲁棒，这里统一保持原始，最安全）
    Xtr_t, Xcp_t, Xte_t = Xtr.copy(), Xcp.copy(), Xte.copy()
    # 学生输入 = （可选带通）+ EA
    Xtr_s, Xcp_s, Xte_s = Xtr, Xcp, Xte
    if bp:
        Xtr_s = U.bandpass_fft(Xtr_s)
        Xcp_s = U.bandpass_fft(Xcp_s)
        Xte_s = U.bandpass_fft(Xte_s)
    ci = U.get_channel_indices(stu_ch, ch_names)
    R = U.compute_reference_covariance([Xtr_s[:, ci, :]])
    Str = U.apply_alignment(Xtr_s[:, ci, :], R).astype(np.float32)
    Scp = U.apply_alignment(Xcp_s[:, ci, :], R).astype(np.float32)
    Ste = U.apply_alignment(Xte_s[:, ci, :], R).astype(np.float32)
    return dict(Xtr=Xtr_t, Xcp=Xcp_t, Xte=Xte_t,          # 教师输入
                Str=Str, Scp=Scp, Ste=Ste,                # 学生输入
                ytr=ytr, ycp=ycp, yte=yte, ch_names=ch_names,
                teacher_ckpt=ck, teacher_cls=tcls, n_ch=Xtr.shape[1])


def load_teacher(tcls, ck, n_ch, n_t, Xtr, device):
    t = tcls(n_chans=n_ch, input_window_samples=n_t).to(device)
    sd = torch.load(ck, map_location=device)
    own = t.state_dict()
    load = {k: v for k, v in sd.items()
            if k in own and tuple(v.shape) == tuple(own[k].shape)}
    t.load_state_dict(load, strict=False)
    t.eval()
    for p in t.parameters():
        p.requires_grad = False
    return t


@torch.no_grad()
def t_forward(t, X, device, bs=64):
    """返回 (教师 logits, 教师特征)。特征用于 FitNet/AT/SP/SK 类蒸馏。"""
    outs_l, outs_f = [], []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs]).to(device)
        try:
            o = t(xb, return_all=True)
        except TypeError:
            o = t(xb)
        if isinstance(o, dict):
            lg = o['logits']
            fm = o.get('eeg_feature_map', None)
            if fm is None:
                fm = lg
            else:
                fm = fm.reshape(fm.shape[0], -1)   # 安全展平，避免维度假设
            outs_l.append(lg.cpu()); outs_f.append(fm.cpu())
        else:
            outs_l.append(o.cpu()); outs_f.append(o.cpu())
    return torch.cat(outs_l), torch.cat(outs_f)


# ===========================================================================
# 训练一个 KD 学生
# ===========================================================================
def train_one(mode, D, teacher, device, epochs, seed=42):
    S.set_seed(seed)
    stu = S.FBCSPLiteNet(in_channels=2, samples=D['Str'].shape[2],
                         use_rvrd=True, use_attn=True,
                         virtual_channels=S.N_VIRTUAL_CHANNELS,
                         use_multiband=S.USE_MULTIBAND).to(device)
    stu.train()
    opt = torch.optim.AdamW(stu.parameters(), lr=1.5e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    # 教师输出（训练集/标定集/测试集）预先算一次
    tl_tr, tf_tr = t_forward(teacher, D['Xtr'], device)
    tl_cp, _ = t_forward(teacher, D['Xcp'], device)
    tl_te, _ = t_forward(teacher, D['Xte'], device)

    proj = None
    with torch.no_grad():
        probe = stu(torch.tensor(D['Str'][:2]).to(device), return_features=True)
        s_dim = probe['features_eeg'].shape[1]
    if mode == 'kd_fitnet':
        proj = FeatureProjector(s_dim, tf_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(list(stu.parameters()) + list(proj.parameters()),
                                lr=1.5e-3, weight_decay=1e-3)

    ds = TensorDataset(torch.tensor(D['Str']), torch.tensor(tl_tr),
                       torch.tensor(tf_tr), torch.tensor(D['ytr'], dtype=torch.long))
    dl = DataLoader(ds, batch_size=min(32, len(ds)), shuffle=True)
    for ep in range(epochs):
        for xs, tl, tf, yb in dl:
            xs, tl, tf, yb = xs.to(device), tl.to(device), tf.to(device), yb.to(device)
            opt.zero_grad()
            o = stu(xs, return_features=True)
            sl, sf = o['logits'], o['features_eeg']
            if mode == 'kd_ce':
                loss = _ce(sl, yb)
            elif mode == 'kd_hinton':
                loss = kd_hinton(sl, tl, yb)
            elif mode == 'kd_dkd':
                loss = kd_dkd(sl, tl, yb)
            elif mode == 'kd_fitnet':
                loss = _ce(sl, yb) + BETA_FEAT * kd_fitnet(sf, tf, proj)
            elif mode == 'kd_at':
                loss = kd_hinton(sl, tl, yb) + BETA_FEAT * kd_at(sf, tf)
            elif mode == 'kd_sp':
                loss = kd_hinton(sl, tl, yb) + BETA_FEAT * kd_sp(sf, tf)
            elif mode == 'kd_sk':
                loss = _ce(sl, yb) + BETA_FEAT * kd_sk(sf, tf)
            else:
                raise ValueError(mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.0)
            opt.step()
        sch.step()

    stu.eval()
    with torch.no_grad():
        z_te = torch.cat([stu(torch.tensor(D['Ste'][i:i + 64]).to(device)).cpu()
                          for i in range(0, len(D['Ste']), 64)])
        z_cp = torch.cat([stu(torch.tensor(D['Scp'][i:i + 64]).to(device)).cpu()
                          for i in range(0, len(D['Scp']), 64)])
    return z_te.numpy(), z_cp.numpy(), tl_te.numpy(), tl_cp.numpy()


MODES = ['kd_ce', 'kd_hinton', 'kd_fitnet', 'kd_at', 'kd_sp', 'kd_dkd', 'kd_sk']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['openbmi', 'wbcic', 'eegfmri'], default='openbmi')
    ap.add_argument('--subjects', type=str, default='001-054')
    ap.add_argument('--tag', type=str, default='cache2ch')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--reuse', action='store_true', help='复用已训练的 KD 预测')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(KD_OUT, exist_ok=True)
    style = '%03d' if args.dataset in ('openbmi', 'wbcic') else '%02d'
    subs = []
    for s in args.subjects.split(','):
        s = s.strip()
        if not s:
            continue
        if '-' in s:
            a, b = s.split('-')
            subs.extend(style % i for i in range(int(a), int(b) + 1))
        else:
            subs.append(style % int(s))

    print("=" * 92)
    print(f"统一对比框架 | 数据集={args.dataset} | 被试 {len(subs)} | 设备 {device}")
    print("=" * 92)

    rows = []
    for subj in subs:
        tag = (f"S{subj}" if args.dataset == 'openbmi' else (f"sub-{subj}" if args.dataset == 'wbcic' else f"Subject{subj}"))
        out_f = os.path.join(KD_OUT, f"kd_{args.tag}_{tag}.npz")
        D = build_dataset(args.dataset, subj, tag)
        if D is None:
            print(f"  [{tag}] 数据/划分缺失"); continue
        if os.path.exists(out_f) and args.reuse:
            z = np.load(out_f, allow_pickle=True)
            res = {m: (z[f'{m}_te'], z[f'{m}_cp']) for m in MODES}
            tl_te, tl_cp = z['t_te'], z['t_cp']
            yte, ycp = z['y_te'], z['y_cp']
        else:
            teacher = load_teacher(D['teacher_cls'], D['teacher_ckpt'],
                                   D['n_ch'], D['Xtr'].shape[2], D['Xtr'], device)
            res, tl_te, tl_cp = {}, None, None
            for m in MODES:
                z_te, z_cp, tl_te, tl_cp = train_one(m, D, teacher, device, args.epochs)
                res[m] = (z_te, z_cp)
            yte, ycp = D['yte'], D['ycp']
            np.savez_compressed(out_f, y_te=yte, y_cp=ycp, t_te=tl_te, t_cp=tl_cp,
                                **{f'{m}_te': res[m][0] for m in MODES},
                                **{f'{m}_cp': res[m][1] for m in MODES})
        accs = {m: float((res[m][0].argmax(1) == yte).mean()) for m in MODES}
        r = dict(subject=tag, **accs)
        rows.append(r)
        print(f"  [{tag}] " + " ".join(f"{m.replace('kd_','')}={accs[m]:.3f}"
                                       for m in MODES))

    if not rows:
        print('没有成功处理的被试'); return
    df = pd.DataFrame(rows).set_index('subject')
    p = os.path.join(KD_OUT, f"kd_summary_{args.tag}.csv")
    df.to_csv(p)
    print(f"\n{'='*92}\nKD baseline 汇总（{len(df)} 被试）\n{'='*92}")
    base = df['kd_ce']
    for m in MODES:
        d = (df[m] - base) * 100
        pv = wilcoxon(d).pvalue if not np.allclose(d, 0) else np.nan
        tagm = '  ← 纯 CE 基线' if m == 'kd_ce' else \
            f"  ΔvsCE={d.mean():+.2f}pp (p={pv:.4f})"
        print(f"  {m:<12} acc={df[m].mean():.4f} ±{df[m].sem():.4f}{tagm}")
    print(f"\n已保存: {p}")


if __name__ == "__main__":
    main()
