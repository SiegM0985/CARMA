#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ATCNet 与 FBCSP+Riemannian TSM：三数据集、逐被试保存 acc/auc/recall/f1"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDS = ((8., 13.), (13., 20.), (20., 26.), (26., 30.))
WBC = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\WBCIC"
HBD = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI"
OBD = r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\OpenBMI_2ch"
torch.manual_seed(42)
np.random.seed(42)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss()
    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    xv = torch.tensor(Xva, dtype=torch.float32).to(DEV)
    yv = torch.tensor(yva, dtype=torch.long).to(DEV)
    best, state = 1e9, None
    for _ in range(epochs):
        model.train()
        idx = torch.randperm(len(xt))
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            opt.zero_grad()
            lossf(model(xt[b].to(DEV)), yt[b].to(DEV)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xv), yv).item()
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    if state:
        model.load_state_dict(state)
    model.eval()
    return model


def predict(model, X):
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            ps.append(torch.softmax(model(torch.tensor(X[i:i + 64]).to(DEV)), 1).cpu().numpy())
    return np.concatenate(ps)


def metrics(p, y):
    pred = p.argmax(1)
    correct = (pred == y).astype(int)
    return dict(acc=float(correct.mean()),
                auc=float(roc_auc_score(correct, p.max(1))) if 0 < correct.sum() < len(correct) else np.nan,
                recall=float(recall_score(y, pred, average="macro", zero_division=0)),
                f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                kappa=float(cohen_kappa_score(y, pred)))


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
        Cref, d = Ctr.mean(0), Ctr.shape[1]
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
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    clf.fit(np.concatenate(Ftr, 1), ytr)
    return clf.predict_proba(np.concatenate(Fte, 1))


def load(ds):
    if ds == "OpenBMI":
        sys.path.insert(0, OBD)
        import student_single_binary_openbmi_mix_session_new_backbone as S
        import bmi_utils_mix_session as U
        items = []
        for i in range(1, 55):
            subj = "%03d" % i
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
            items.append((f"S{subj}", X, y, masks, list(U.OPENBMI_CHANNEL_NAMES_62), U))
        return items
    if ds == "WBCIC":
        sys.path.insert(0, WBC)
        from wbcic_utils_new_backbone import WBCIC_CHANNEL_NAMES_58 as N
        from wbcic_utils_new_backbone import load_split_4way_from_teacher, load_subject_data, map_labels_to_binary
        sys.path.insert(0, OBD)
        import bmi_utils_mix_session as U
        ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
        items = []
        for f in sorted(os.listdir(r"D:\Coding\WBCIC")):
            if not f.startswith("sub-"):
                continue
            subj = f.split("-")[1]
            X, y, blk = load_subject_data(r"D:\Coding\WBCIC", subj)
            if X is None:
                continue
            y = map_labels_to_binary(y)
            sp = os.path.join(ck, f"split_sub-{subj}.npz")
            if not os.path.exists(sp):
                continue
            btr, bva, bca, bte = load_split_4way_from_teacher(sp)
            blk = np.asarray(blk)
            masks = dict(train=np.isin(blk, btr), test=np.isin(blk, bte),
                         val=np.isin(blk, list(bva) + list(bca)))
            items.append((f"sub-{subj}", X, y, masks, list(N), U))
        return items
    sys.path.insert(0, HBD)
    from eegfmri_utils_new_backbone import (load_split_4way_from_teacher, load_subject_data,
                                            map_labels_to_binary)
    sys.path.insert(0, OBD)
    import bmi_utils_mix_session as U
    ck = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
    items = []
    for i in range(1, 18):
        subj = f"Subject{i:02d}"
        out = load_subject_data(r"D:\Coding\EEG-fMRI", f"{i:02d}")
        X, y, blk, names = out
        if X is None:
            print("  skip", subj, "no data")
            continue
        y = map_labels_to_binary(y)
        sp = os.path.join(ck, f"split_{subj}.npz")
        if not os.path.exists(sp):
            print("  skip", subj, "no split")
            continue
        btr, bva, bca, bte = load_split_4way_from_teacher(sp)
        blk = np.asarray(blk)
        masks = dict(train=np.isin(blk, btr), test=np.isin(blk, bte),
                     val=np.isin(blk, list(bva) + list(bca)))
        items.append((subj, X, y, masks, list(names), U))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["OpenBMI", "WBCIC", "HB"])
    a = ap.parse_args()

    items = load(a.dataset)
    print(f"{a.dataset}: {len(items)} 名被试")
    OUT = rf"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison_new\{a.dataset}"
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, X, y, masks, names, U in items:
        tr, te = masks["train"], masks["test"]
        va = masks.get("val")
        if va is None or va.sum() < 10:
            idx = np.flatnonzero(tr)
            rng = np.random.default_rng(42)
            rng.shuffle(idx)
            k = max(10, int(0.2 * len(idx)))
            va = np.zeros_like(tr)
            va[idx[:k]] = True
            tr = tr.copy()
            tr[idx[:k]] = False
        if te.sum() < 5:
            print("  skip", name, "test 太小")
            continue
        ci = [names.index("C3"), names.index("C4")]
        X2 = X[:, ci, :].astype(np.float32)
        from scipy.linalg import fractional_matrix_power
        if a.dataset != "HB":
            X2 = U.bandpass_fft(X2, fs=250.0, band=(8.0, 30.0)).astype(np.float32)
        _Rc = U.compute_reference_covariance([X2[tr]])
        Xa = U.apply_alignment(X2, _Rc).astype(np.float32)

        rec = dict(subject=name, n=int(te.sum()))
        try:
            m = train(ATCNet(n_ch=2, n_t=Xa.shape[-1]), Xa[tr], y[tr], Xa[va], y[va])
            mt = metrics(predict(m, Xa[te]), y[te])
            rec.update({f"atcnet_{k}": v for k, v in mt.items()})
        except Exception as e:
            print("  atcnet fail", name, e)
        try:
            q = tsm_predict(Xa[tr], y[tr], Xa[te], U)
            mt = metrics(q, y[te])
            rec.update({f"tsm_{k}": v for k, v in mt.items()})
        except Exception as e:
            print("  tsm fail", name, e)
        rows.append(rec)
        print(f"  {name} " + " ".join(f"{k}:{v:.2f}" for k, v in rec.items() if k != "subject"),
              flush=True)
        with open(os.path.join(OUT, "per_subject_full_bp.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"[OK] n={len(rows)}")
    for tag in ("atcnet", "tsm"):
        for metric in ("acc", "auc", "recall", "f1", "kappa"):
            v = np.array([r[f"{tag}_{metric}"] for r in rows if f"{tag}_{metric}" in r])
            if len(v):
                print(f"  {tag:7s} {metric:7s} {v.mean()*(100 if metric!="kappa" else 1):6.3f}")


if __name__ == "__main__":
    main()
