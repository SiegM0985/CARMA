#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四个经典基线重跑：AUC 改为「置信度预测正确性」口径，并记录 acc/auc/f1/recall/kappa"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import fractional_matrix_power
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score
from sklearn.svm import SVC

sys.path.insert(0, r"D:\deepseekdsh")
import run_two_full as R  # 复用数据集加载器

torch.manual_seed(42)
np.random.seed(42)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BANDS = ((8., 13.), (13., 20.), (20., 26.), (26., 30.))


class EEGNet2(nn.Module):
    def __init__(self, n_ch=2, n_t=1000, n_cls=2, F1=8, D=2, F2=16):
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
        self.fc = None

    def forward(self, x):
        x = self.conv1(x.unsqueeze(1))
        x = self.bn2(self.conv2(self.bn1(x)))
        x = self.pool1(F.elu(x))
        x = self.drop(x)
        x = self.bn3(self.conv4(self.conv3(x)))
        x = self.pool2(F.elu(x))
        return torch.full((x.shape[0], 2), 0.0, device=x.device) if False else \
            self._head(x)

    def _head(self, x):
        if self.fc is None:
            self.fc = nn.Linear(x.flatten(1).shape[1], 2).to(x.device)
        return self.fc(x.flatten(1))


class ShallowConvNet2(nn.Module):
    def __init__(self, n_ch=2, n_t=1000, n_cls=2, F1=40, D=2, F2=40):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 25), padding=(0, 12), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_ch, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        self.fc = None

    def forward(self, x):
        x = self.conv1(x.unsqueeze(1))
        x = self.bn2(self.conv2(self.bn1(x)))
        x = x ** 2
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.drop(x)
        if self.fc is None:
            self.fc = nn.Linear(x.flatten(1).shape[1], 2).to(x.device)
        return self.fc(x.flatten(1))


def train_torch(model, Xtr, ytr, Xva, yva, epochs=120, lr=1e-3, bs=32):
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
            ps.append(torch.softmax(model(torch.tensor(X[i:i + 64], dtype=torch.float32).to(DEV)), 1).cpu().numpy())
    return np.concatenate(ps)


def metrics(p, y):
    pred = p.argmax(1)
    correct = (pred == y).astype(int)
    auc = float(roc_auc_score(correct, p.max(1))) if 0 < correct.sum() < len(correct) else np.nan
    return dict(acc=float(correct.mean()), auc=auc,
                recall=float(recall_score(y, pred, average="macro", zero_division=0)),
                f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                kappa=float(cohen_kappa_score(y, pred)))


def bandpass(X, lo, hi, U):
    return U.bandpass_fft(X, fs=250.0, band=(lo, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["OpenBMI", "WBCIC", "HB"])
    a = ap.parse_args()
    items = R.load(a.dataset)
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
            continue
        ci = [names.index("C3"), names.index("C4")]
        X2 = X[:, ci, :].astype(np.float32)
        if a.dataset != "HB":
            X2 = U.bandpass_fft(X2, fs=250.0, band=(8.0, 30.0)).astype(np.float32)
        _Rc = U.compute_reference_covariance([X2[tr]])
        Xa = U.apply_alignment(X2, _Rc).astype(np.float32)

        rec = dict(subject=name, n=int(te.sum()))
        # CSP + SVM
        try:
            from mne.decoding import CSP
            csp = CSP(n_components=4, reg="ledoit_wolf", log=True, norm_trace=False,
                      transform_into="average_power")
            A = csp.fit_transform(Xa[tr], y[tr])
            p = SVC(kernel="rbf", probability=True, random_state=42).fit(A, y[tr]).predict_proba(csp.transform(Xa[te]))
            rec.update({f"csp_{k}": v for k, v in metrics(p, y[te]).items()})
        except Exception as e:
            print("  csp fail", name, e)
        # FBCSP + LDA
        try:
            from mne.decoding import CSP
            Atr, Ate = [], []
            for lo, hi in BANDS:
                c = CSP(n_components=2, reg="ledoit_wolf", log=True, norm_trace=False,
                        transform_into="average_power")
                Atr.append(c.fit_transform(bandpass(Xa[tr], lo, hi, U), y[tr]))
                Ate.append(c.transform(bandpass(Xa[te], lo, hi, U)))
            p = LDA().fit(np.concatenate(Atr, 1), y[tr]).predict_proba(np.concatenate(Ate, 1))
            rec.update({f"fbcsp_{k}": v for k, v in metrics(p, y[te]).items()})
        except Exception as e:
            print("  fbcsp fail", name, e)
        # EEGNet / ShallowConvNet
        for tag, ctor in (("eegnet", EEGNet2), ("shallow", ShallowConvNet2)):
            try:
                m = train_torch(ctor(n_ch=2, n_t=Xa.shape[-1]), Xa[tr], y[tr], Xa[va], y[va])
                rec.update({f"{tag}_{k}": v for k, v in metrics(predict(m, Xa[te]), y[te]).items()})
            except Exception as e:
                print(f"  {tag} fail", name, e)
        rows.append(rec)
        print(f"  {name} " + " ".join(f"{k}:{v:.2f}" for k, v in rec.items() if k != "subject"), flush=True)
        with open(os.path.join(OUT, "classic_full_bp.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"[OK] n={len(rows)}")
    for tag in ("csp", "fbcsp", "eegnet", "shallow"):
        for metric in ("acc", "auc", "f1", "recall", "kappa"):
            v = np.array([r[f"{tag}_{metric}"] for r in rows if f"{tag}_{metric}" in r and not np.isnan(r[f"{tag}_{metric}"])])
            if len(v):
                scale = 100 if metric != "kappa" else 1
                print(f"  {tag:8s} {metric:7s} {v.mean()*scale:6.3f}")


if __name__ == "__main__":
    main()
