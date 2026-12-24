#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补算四个公开基线的 Recall / F1 / kappa（三数据集），协议与主实验一致"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
import bmi_utils_mix_session as U  # noqa: E402
import student_single_binary_openbmi_mix_session_new_backbone as S  # noqa: E402
sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC")
import wbcic_utils_new_backbone as W  # noqa: E402
sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI")
import eegfmri_utils_new_backbone as E  # noqa: E402

OUT = r"D:\deepseekdsh\exp_results"
SEED = 42


class EEGNet2(nn.Module):
    def __init__(self, n_ch=2, F1=8, D=2, F2=16):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop = nn.Dropout(0.25)
        self.conv3 = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.conv4 = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.n_out = F2

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x)); x = self.bn2(self.conv2(x))
        x = self.pool1(F.elu(x)); x = self.drop(x); x = self.conv3(x)
        x = self.bn3(self.conv4(x)); x = self.pool2(F.elu(x))
        return x.mean(dim=(2, 3))


class ShallowConvNet2(nn.Module):
    def __init__(self, n_ch=2, F1=40):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 25), bias=False)
        self.conv2 = nn.Conv2d(F1, F1, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(F1)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        self.n_out = F1

    def forward(self, x):
        x = x.unsqueeze(1); x = self.conv2(self.conv1(x)); x = self.bn(x)
        x = x * x; x = self.pool(x); x = torch.log(torch.clamp(x, min=1e-6))
        x = self.drop(x)
        return x.mean(dim=(2, 3))


class Wrap(nn.Module):
    def __init__(self, bb):
        super().__init__(); self.bb = bb; self.fc = nn.Linear(bb.n_out, 2)

    def forward(self, x):
        return self.fc(self.bb(x))


@torch.no_grad()
def ev(m, X, bs=128):
    dev = next(m.parameters()).device
    m.eval(); ps = []
    for i in range(0, len(X), bs):
        xb = torch.tensor(X[i:i + bs], dtype=torch.float32).to(dev)
        ps.append(torch.softmax(m(xb), 1).cpu().numpy())
    p = np.concatenate(ps)
    return p, p.argmax(1)


def train(bb, Xtr, ytr, Xva, yva, epochs=150, lr=1e-3):
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = Wrap(bb).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xa = torch.tensor(Xtr, dtype=torch.float32); ya = torch.tensor(ytr, dtype=torch.long)
    best, bs_ = -1, None
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(xa))
        for i in range(0, len(xa), 32):
            idx = perm[i:i + 32]; opt.zero_grad()
            F.cross_entropy(m(xa[idx].to(dev)), ya[idx].to(dev)).backward(); opt.step()
        sch.step()
        if ep % 5 == 4 or ep == epochs - 1:
            _, pd_ = ev(m, Xva); a = float((pd_ == yva).mean())
            if a > best:
                best = a; bs_ = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if bs_:
        m.load_state_dict(bs_)
    return m


def metr(y, pred):
    return (recall_score(y, pred, average="macro", zero_division=0),
            f1_score(y, pred, average="macro", zero_division=0),
            cohen_kappa_score(y, pred))


def run(ds):
    if ds == "openbmi":
        root, loader = S.DATA_ROOT, U.load_subject_data
        subs = [f"{i:03d}" for i in range(1, 55)]
        ck, bp, lab = S.TEACHER_CKPT_DIR, (8.0, 30.0), U
        names = list(U.OPENBMI_CHANNEL_NAMES_62)
        split = lambda sub: [os.path.join(ck, f"split_S{sub}.npz"),
                             os.path.join(S.LEGACY_TEACHER_DIR, f"split_S{sub}.npz")]
    elif ds == "wbcic":
        root, loader = r"D:\Coding\WBCIC", W.load_subject_data
        subs = [f"{i:03d}" for i in range(1, 52)]
        ck, bp, lab = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1", (8.0, 30.0), W
        names = list(W.WBCIC_CHANNEL_NAMES_58)
        split = lambda sub: [os.path.join(ck, f"split_sub-{sub}.npz")]
    else:
        root, loader = r"D:\Coding\EEG-fMRI", E.load_subject_data
        subs = [f"{i:02d}" for i in range(1, 18)]
        ck, bp, lab = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone", None, E
        names = None
        split = lambda sub: [os.path.join(ck, f"split_Subject{sub}.npz")]

    rows = []
    for si, sub in enumerate(subs, 1):
        r = loader(root, sub)
        X, y = r[0], r[1]
        if X is None:
            continue
        blk = r[2] if len(r) > 2 else None
        if ds == "hb" and len(r) > 3:
            nm = list(r[3]); ci = [nm.index(c) for c in ("C3", "C4")]
        else:
            ci = [names.index(c) for c in ("C3", "C4")]
        y = (W.map_labels_to_binary(y) if ds == "wbcic" else
             E.map_labels_to_binary(y) if ds == "hb" else U.map_labels_to_binary(y))
        sp = next((p for p in split(sub) if os.path.exists(p)), None)
        if sp is None:
            continue
        masks, _, _ = lab.load_or_make_split(sp, y, blk, verbose=False) if hasattr(lab, "load_or_make_split") else U.load_or_make_split(sp, y, blk, verbose=False)
        X2 = X[:, ci, :].astype(np.float32)
        tr, te = masks["train"], masks["test"]
        va = masks.get("val")
        if va is None or va.sum() < 10:
            idx = np.flatnonzero(tr); np.random.default_rng(SEED).shuffle(idx)
            k = max(10, int(0.2 * len(idx)))
            va = np.zeros_like(tr); va[idx[:k]] = True; tr = tr.copy(); tr[idx[:k]] = False
        if bp:
            X2 = U.bandpass_fft(X2, fs=250.0, band=bp).astype(np.float32)
        R = U.compute_reference_covariance([X2[tr]])
        Xa = U.apply_alignment(X2, R).astype(np.float32)
        Xtr, ytr, Xva, yva, Xte, yte = Xa[tr], y[tr], Xa[va], y[va], Xa[te], y[te]
        rec = {"dataset": ds, "subject": sub}
        from mne.decoding import CSP
        c = CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False,
                transform_into="average_power")
        A = c.fit_transform(Xtr, ytr)
        svm = SVC(kernel="rbf", probability=True, random_state=SEED).fit(A, ytr)
        pred = svm.predict(c.transform(Xte))
        rec["csp_recall"], rec["csp_f1"], rec["csp_kappa"] = metr(yte, pred)
        bands = ((8, 13), (13, 20), (20, 26), (26, 30))
        Ftr, Fte = [], []
        for lo, hi in bands:
            cc = CSP(n_components=2, reg="ledoit_wolf", log=True, norm_trace=False,
                     transform_into="average_power")
            Ftr.append(cc.fit_transform(U.bandpass_fft(Xtr, 250.0, band=(lo, hi)), ytr))
            Fte.append(cc.transform(U.bandpass_fft(Xte, 250.0, band=(lo, hi))))
        lda = LDA().fit(np.concatenate(Ftr, 1), ytr)
        pred = lda.predict(np.concatenate(Fte, 1))
        rec["fbcsp_recall"], rec["fbcsp_f1"], rec["fbcsp_kappa"] = metr(yte, pred)
        for tag, ctor in [("eegnet", EEGNet2), ("shallow", ShallowConvNet2)]:
            m = train(ctor(n_ch=2), Xtr, ytr, Xva, yva)
            _, pred = ev(m, Xte)
            rec[f"{tag}_recall"], rec[f"{tag}_f1"], rec[f"{tag}_kappa"] = metr(yte, pred)
        rows.append(rec)
        print(f"  {si}/{len(subs)} {sub} done", flush=True)
        pd.DataFrame(rows).to_csv(rf"{OUT}\ext_metrics_{ds}.csv", index=False)
    print("[OK]", ds, len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True)
    run(ap.parse_args().ds)
