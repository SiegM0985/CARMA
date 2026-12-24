#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ATCNet 与 FBCSP+Riemannian TSM 在 WBCIC / HB 上运行（与 OpenBMI 同协议）"""
import argparse
import csv
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch

BANDS = ((8., 13.), (13., 20.), (20., 26.), (26., 30.))
WBC = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC"
HBD = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI"
sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch")


def bandpower(X, fs=250.0):
    f, p = welch(X, fs=fs, nperseg=256, axis=-1)
    return np.concatenate([np.log(np.clip(p[:, :, (f >= lo) & (f <= hi)].mean(-1), 1e-12, None))
                           for lo, hi in BANDS], 1)


def tsm_predict(Xtr, ytr, Xte, U):
    Ftr, Fte = [], []
    for lo, hi in BANDS:
        btr = U.bandpass_fft(Xtr, fs=250.0, band=(lo, hi))
        bte = U.bandpass_fft(Xte, fs=250.0, band=(lo, hi))
        Ctr, Cte = U.compute_covariances(btr), U.compute_covariances(bte)
        Cref = Ctr.mean(0)
        d = Ctr.shape[1]
        w, V = np.linalg.eigh(Cref)
        Rm = V @ np.diag(w ** -0.5) @ V.T

        def tsm(C):
            C = C + 1e-3 * np.trace(C, axis1=1, axis2=2)[:, None, None] / d * np.eye(d)
            S = Rm[None] @ C @ Rm[None]
            w2, V2 = np.linalg.eigh(S)
            L = np.einsum("nij,nj,nkj->nik", V2, np.log(np.clip(w2, 1e-8, None)), V2)
            iu = np.triu_indices(d)
            return L[:, iu[0], iu[1]]
        Ftr.append(tsm(Ctr))
        Fte.append(tsm(Cte))
    A, B = np.concatenate(Ftr, 1), np.concatenate(Fte, 1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    clf.fit(A, ytr)
    return clf.predict_proba(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="WBCIC", choices=["WBCIC", "HB"])
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(42)
    np.random.seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class ATCNet(nn.Module):
        def __init__(self, n_ch=2, n_t=1000, f=16, drop=0.3):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(1, f, (1, 16), padding=(0, 8), bias=False),
                                      nn.BatchNorm2d(f), nn.ELU())
            self.spat = nn.Sequential(nn.Conv2d(f, f * 2, (n_ch, 1), groups=f, bias=False),
                                      nn.BatchNorm2d(f * 2), nn.ELU(),
                                      nn.AvgPool2d((1, 8)), nn.Dropout(drop))
            self.tcn = nn.Sequential(nn.Conv1d(f * 2, f * 2, 5, padding=2, groups=f * 2),
                                     nn.BatchNorm1d(f * 2), nn.ELU(),
                                     nn.Conv1d(f * 2, f * 2, 1), nn.ELU())
            self.att = nn.Conv1d(f * 2, 1, 1)
            self.fc = nn.Linear(f * 2, 2)

        def forward(self, x):
            x = self.conv(x.unsqueeze(1))
            x = self.spat(x).squeeze(2)
            x = self.tcn(x)
            w = torch.softmax(self.att(x).squeeze(1), dim=1)
            return self.fc((x * w.unsqueeze(1)).sum(-1))

    def train(model, Xtr, ytr, Xva, yva, epochs=120, lr=1e-3, bs=32):
        model = model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        lossf = nn.CrossEntropyLoss()
        xt = torch.tensor(Xtr, dtype=torch.float32)
        yt = torch.tensor(ytr, dtype=torch.long)
        xv = torch.tensor(Xva, dtype=torch.float32).to(dev)
        yv = torch.tensor(yva, dtype=torch.long).to(dev)
        best, best_state = 1e9, None
        for _ in range(epochs):
            model.train()
            idx = torch.randperm(len(xt))
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                opt.zero_grad()
                lossf(model(xt[b].to(dev)), yt[b].to(dev)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = lossf(model(xv), yv).item()
            if vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        return model

    if a.dataset == "WBCIC":
        sys.path.insert(0, WBC)
        from wbcic_utils_new_backbone import (WBCIC_CHANNEL_NAMES_58 as NAMES, apply_alignment,
                                              compute_reference_covariance,
                                              load_split_4way_from_teacher, load_subject_data,
                                              map_labels_to_binary)
        import bmi_utils_mix_session as U
        root = r"D:\Coding\WBCIC"
        ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
        subs = [f.split("-")[1] for f in sorted(os.listdir(root)) if f.startswith("sub-")]
        split = lambda x: os.path.join(ck, f"split_sub-{x}.npz")
    else:
        sys.path.insert(0, HBD)
        from eegfmri_utils_new_backbone import (apply_alignment, compute_reference_covariance,
                                                load_split_4way_from_teacher, load_subject_data,
                                                map_labels_to_binary)
        import bmi_utils_mix_session as U
        root = r"D:\Coding\EEG-fMRI"
        ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
        subs = [f"Subject{d}" for d in range(1, 18)]
        split = lambda x: os.path.join(ck, f"split_{x}.npz")

    OUT = rf"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new\{a.dataset}"
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for subj in subs:
        sid = subj.replace("Subject", "") if a.dataset == "HB" else subj
        out = load_subject_data(root, sid)
        if a.dataset == "HB":
            X, y, blk, names = out
        else:
            X, y, blk = out
            names = list(NAMES)
        if X is None:
            continue
        y = map_labels_to_binary(y)
        sp = split(subj)
        if not os.path.exists(sp):
            continue
        btr, bva, bca, bte = load_split_4way_from_teacher(sp)
        blk = np.asarray(blk)
        tr, te = np.isin(blk, btr), np.isin(blk, bte)
        va = np.isin(blk, bva)
        if va.sum() < 10:
            va = np.isin(blk, list(bva) + list(bca))
        names = list(names)
        ci = [names.index("C3"), names.index("C4")]
        X2 = X[:, ci, :].astype(np.float32)
        R = compute_reference_covariance([X2[tr]])
        Xa = apply_alignment(X2, R).astype(np.float32)

        rec = dict(subject=str(subj), n=int(te.sum()))
        m = train(ATCNet(n_ch=2, n_t=Xa.shape[-1]), Xa[tr], y[tr], Xa[va], y[va])
        ps = []
        with torch.no_grad():
            for i in range(0, len(Xa[te]), 64):
                ps.append(torch.softmax(m(torch.tensor(Xa[te][i:i + 64]).to(dev)), 1).cpu().numpy())
        p = np.concatenate(ps)
        rec["atcnet_acc"] = float((p.argmax(1) == y[te]).mean())
        rec["atcnet_auc"] = float(roc_auc_score(y[te], p.max(1)))
        try:
            q = tsm_predict(Xa[tr], y[tr], Xa[te], U)
            rec["tsm_acc"] = float((q.argmax(1) == y[te]).mean())
            rec["tsm_auc"] = float(roc_auc_score(y[te], q.max(1)))
        except Exception as e:
            print("  tsm fail", e)
        rows.append(rec)
        print(f"  {subj} atcnet {rec['atcnet_acc']*100:.1f} tsm {rec.get('tsm_acc', float('nan'))*100:.1f}", flush=True)
        with open(os.path.join(OUT, "per_subject.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    for tag in ("atcnet", "tsm"):
        v = np.array([r[f"{tag}_acc"] for r in rows if f"{tag}_acc" in r]) * 100
        if len(v):
            print(f"  {tag:8s} {v.mean():6.2f} ± {v.std(ddof=1)/np.sqrt(len(v)):.2f}  n={len(v)}")


if __name__ == "__main__":
    main()
