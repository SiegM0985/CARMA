#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新增三个对比基线（不改动任何已有脚本）：
  EEG Conformer (Song 2023)、ATCNet (Altaheri 2023)、FBCSP+Riemannian TSM
协议与 run_comparison_rev3.py 完全一致：同一切分、EA 只在训练集拟合、2 通道。
输出：outputs/comparison_new/<dataset>/per_subject.csv
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BANDS = ((8.0, 13.0), (13.0, 20.0), (20.0, 26.0), (26.0, 30.0))


# ---------------- 模型 ----------------
class EEGConformer(nn.Module):
    def __init__(self, n_ch=2, n_t=1000, d=40, heads=4, depth=2, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(d), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.proj = nn.Conv2d(d, d, (n_ch, 1))
        self.pos = None
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, depth)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(d * (n_t // 4), 2))

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))
        x = self.proj(x).squeeze(2)          # B,d,T
        x = x.transpose(1, 2)                # B,T,d
        x = self.enc(x)
        x = x.transpose(1, 2)                # B,d,T
        return self.fc(x)


class ATCNet(nn.Module):
    def __init__(self, n_ch=2, n_t=1000, f=16, drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, f, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(f), nn.ELU())
        self.spat = nn.Sequential(
            nn.Conv2d(f, f * 2, (n_ch, 1), groups=f, bias=False),
            nn.BatchNorm2d(f * 2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        self.tcn = nn.Sequential(
            nn.Conv1d(f * 2, f * 2, 5, padding=2, groups=f * 2),
            nn.BatchNorm1d(f * 2), nn.ELU(),
            nn.Conv1d(f * 2, f * 2, 1), nn.ELU())
        self.att = nn.Conv1d(f * 2, 1, 1)
        self.fc = nn.Linear(f * 2, 2)

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))
        x = self.spat(x).squeeze(2)          # B,C,T
        x = self.tcn(x)
        w = torch.softmax(self.att(x).squeeze(1), dim=1)
        z = (x * w.unsqueeze(1)).sum(-1)
        return self.fc(z)


def train_torch(model, Xtr, ytr, Xva, yva, epochs=120, lr=1e-3, bs=32):
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    xv = torch.tensor(Xva, dtype=torch.float32).to(DEV)
    yv = torch.tensor(yva, dtype=torch.long).to(DEV)
    best, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(xt))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(xt[b].to(DEV)), yt[b].to(DEV))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xv), yv).item()
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return model


def eval_torch(model, X, y):
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            ps.append(torch.softmax(model(torch.tensor(X[i:i + 64], dtype=torch.float32).to(DEV)), 1).cpu().numpy())
    p = np.concatenate(ps)
    return p, p.argmax(1), float((p.argmax(1) == y).mean())


# ---------------- Riemannian TSM ----------------
def riemann_tsm(Xtr, ytr, Xte):
    sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
    import bmi_utils_mix_session as U
    feats_tr, feats_te = [], []
    for lo, hi in BANDS:
        btr = U.bandpass_fft(Xtr, fs=250.0, band=(lo, hi))
        bte = U.bandpass_fft(Xte, fs=250.0, band=(lo, hi))
        Ctr = U.compute_covariances(btr)
        Cte = U.compute_covariances(bte)
        Cref = Ctr.mean(0)
        def tsm(C):
            d = C.shape[1]
            C = C + 1e-3 * np.trace(C, axis1=1, axis2=2)[:, None, None] / d * np.eye(d)
            w, V = np.linalg.eigh(Cref)
            R = V @ np.diag(w ** -0.5) @ V.T
            S = R[None] @ C @ R[None]
            w2, V2 = np.linalg.eigh(S)
            L = np.einsum("nij,nj,nkj->nik", V2, np.log(np.clip(w2, 1e-8, None)), V2)
            iu = np.triu_indices(d)
            return L[:, iu[0], iu[1]]
        feats_tr.append(tsm(Ctr))
        feats_te.append(tsm(Cte))
    A, B = np.concatenate(feats_tr, 1), np.concatenate(feats_te, 1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    clf.fit(A, ytr)
    return clf.predict_proba(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="OpenBMI")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")
    import student_single_binary_openbmi_mix_session_new_backbone as S
    import bmi_utils_mix_session as U

    OUT = rf"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new\{args.dataset}"
    os.makedirs(OUT, exist_ok=True)
    names = list(U.OPENBMI_CHANNEL_NAMES_62)
    ci = [names.index(c) for c in U.STUDENT_CHANNELS_2]
    subs = [f"%03d" % i for i in range(1, 55)]
    if args.limit:
        subs = subs[:args.limit]

    rows = []
    for si, subj in enumerate(subs, 1):
        X, y, run = U.load_subject_data(S.DATA_ROOT, subj)
        if X is None:
            continue
        y = U.map_labels_to_binary(y)
        sp = os.path.join(S.TEACHER_CKPT_DIR, f"split_S{subj}.npz")
        if not os.path.exists(sp):
            sp = os.path.join(S.LEGACY_TEACHER_DIR, f"split_S{subj}.npz")
        if not os.path.exists(sp):
            continue
        masks, _, _ = U.load_or_make_split(sp, y, run, verbose=False)
        X2 = X[:, ci, :].astype(np.float32)
        tr, te = masks["train"], masks["test"]
        va = masks.get("val")
        if va is None or va.sum() < 10:
            idx = np.flatnonzero(tr)
            rng = np.random.default_rng(SEED)
            rng.shuffle(idx)
            k = max(10, int(0.2 * len(idx)))
            va = np.zeros_like(tr)
            va[idx[:k]] = True
            tr = tr.copy()
            tr[idx[:k]] = False
        R = U.compute_reference_covariance([X2[tr]])
        Xa = U.apply_alignment(X2, R).astype(np.float32)
        Xtr, ytr, Xva, yva, Xte, yte = Xa[tr], y[tr], Xa[va], y[va], Xa[te], y[te]

        rec = dict(subject=f"S{subj}", n=len(yte))
        for tag, ctor in (("conformer", EEGConformer), ("atcnet", ATCNet)):
            try:
                m = train_torch(ctor(n_ch=2, n_t=Xtr.shape[-1]), Xtr, ytr, Xva, yva)
                p, pred, acc = eval_torch(m, Xte, yte)
                rec[f"{tag}_acc"] = acc
                rec[f"{tag}_auc"] = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(yte, p.max(1)))
            except Exception as e:
                print("  fail", tag, e)
        try:
            p = riemann_tsm(Xtr, ytr, Xte)
            rec["tsm_acc"] = float((p.argmax(1) == yte).mean())
            rec["tsm_auc"] = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(yte, p.max(1)))
        except Exception as e:
            print("  fail tsm", e)

        rows.append(rec)
        print(f"  {si}/{len(subs)} S{subj} " + " ".join(
            f"{k}:{v*100:.1f}" for k, v in rec.items() if k.endswith("_acc")), flush=True)
        with open(os.path.join(OUT, "per_subject.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[OK] {OUT}  n={len(rows)}")
    for tag in ("conformer", "atcnet", "tsm"):
        v = [r[f"{tag}_acc"] for r in rows if f"{tag}_acc" in r]
        if v:
            v = np.array(v) * 100
            print(f"  {tag:10s} {v.mean():6.2f} ± {v.std(ddof=1)/np.sqrt(len(v)):.2f}")


if __name__ == "__main__":
    main()
