#!/usr/bin/env python3
"""
EEG-fMRI 教师重训（方案 A）

为什么重训：现有 `EEGfMRI_Teacher_new_backbone` 的权重在多个被试上无法复现
其记录的 Val_Acc（自己训练集上只有 0.54~0.74），原因排查到"block id 编号空间
不一致导致的划分错配"这一实现细节层面。与其继续考古，不如用**干净、自检**的
流程重训一遍，得到一个可信、可复现的 EEG-fMRI 教师。

重训协议（与 OpenBMI/WBCIC 统一，便于 DGAF 跨数据集复现）
----------------------------------------------------------
· 数据：`eegfmri_utils_new_backbone.load_subject_data`（自带 7-30Hz 带通）
· 划分：`block_level_split_4way`（工具自带），并**额外切出 calibT**
· C_ref：训练集黎曼均值（与 DGAT/学生侧 EA 同源）
· 训练：AdamW + CosineAnnealing + label smoothing 0.05 + 类平衡权重
· 早停：val_acc，PATIENCE=60
· **自检门槛**：训练集准确率必须 >0.95，否则标记该被试为不合格（不保存）

产物目录：`outputs/checkpoints/EEGfMRI_Teacher_rev2/`

用法：
    python eegfmri_teacher_retrain.py --subjects 01-17
"""

import os
import sys
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEG-fMRI")
from eegfmri_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, block_level_split_4way,
    set_seed, compute_covariances, compute_riemann_mean,
)
from teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher

DATA_ROOT = r"D:\Coding\EEG-fMRI"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_rev2"
BATCH_SIZE = 16
LR = 5e-4
EPOCHS = 300
PATIENCE = 60
AUX_WEIGHT = 0.1
SELFCHECK_MIN = 0.95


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
def infer(model, X, device, bs=64):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        o = model(torch.tensor(X[i:i + bs]).to(device))
        if isinstance(o, dict):
            o = o['logits']
        elif isinstance(o, (tuple, list)):
            o = o[0]
        outs.append(o.cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default='01-17')
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = parse_subjects(args.subjects)
    print("=" * 84)
    print("EEG-fMRI 教师重训（rev2）| 被试 %d | 设备 %s | 输出 %s"
          % (len(subs), device, OUT_DIR))
    print("=" * 84)

    rows = []
    for subj in subs:
        tag = f"Subject{subj}"
        ck = os.path.join(OUT_DIR, f"teacher_best_{tag}_binary.pth")
        if os.path.exists(ck):
            print(f"  [{tag}] 已存在，跳过"); continue
        X, y, blk, ch = load_subject_data(DATA_ROOT, subj)
        if X is None:
            print(f"  [{tag}] 无数据"); continue
        y = map_labels_to_binary(y)

        set_seed(42)
        # 复用工具自带 4 路划分（block 级、分层），再从中切 calibT
        (train_mask, val_mask, calib_mask, test_mask,
         tb, vb, cb, teb) = block_level_split_4way(y, blk)

        Xtr = X[train_mask].astype(np.float32)
        Xva = X[val_mask].astype(np.float32)
        ytr, yva = y[train_mask], y[val_mask]
        if len(Xtr) < 50 or min(np.bincount(ytr, minlength=2)) < 10:
            print(f"  [{tag}] 训练集过小，跳过"); continue

        C_ref = compute_riemann_mean(compute_covariances(Xtr))
        model = RiemannTangentConformerTeacher(
            n_chans=Xtr.shape[1], input_window_samples=Xtr.shape[2]).to(device)
        model.tsm.set_reference(C_ref)

        cw = torch.tensor(compute_class_weight('balanced',
                                               classes=np.unique(ytr), y=ytr),
                          dtype=torch.float32).to(device)
        crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
        opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        tl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)),
                        batch_size=BATCH_SIZE, shuffle=True)
        vl = DataLoader(TensorDataset(torch.tensor(Xva), torch.tensor(yva, dtype=torch.long)),
                        batch_size=BATCH_SIZE, shuffle=False)

        best_acc, best_state, patience = 0.0, None, 0
        for ep in range(1, args.epochs + 1):
            model.train()
            for xb, yb in tl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                out = model(xb, return_all=True)
                loss = crit(out['logits'], yb) + AUX_WEIGHT * (
                    crit(model.aux_classifier_eeg(out['eeg_feature_map']), yb) +
                    crit(model.aux_classifier_tsm(out['riemann_embedding']), yb))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            sch.step()
            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for xb, yb in vl:
                    preds.extend(infer(model, xb.cpu().numpy(), device).argmax(1).numpy())
                    trues.extend(yb.numpy())
            va = accuracy_score(trues, preds)
            if va > best_acc:
                best_acc, patience = va, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= PATIENCE:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        # ---- 自检：训练集准确率 ----
        tr_pred = infer(model, Xtr, device).argmax(1).numpy()
        tr_acc = float((tr_pred == ytr).mean())
        if tr_acc < SELFCHECK_MIN:
            print(f"  [{tag}] ❌ 自检未通过（train acc={tr_acc:.3f} < {SELFCHECK_MIN}），不保存")
            rows.append([tag, best_acc, tr_acc, 'FAILED'])
            continue

        torch.save(model.state_dict(), ck)
        # 直接保存 **masks**（而不是 block id）——彻底消除块号空间歧义。
        # 教训：EEG-fMRI 的 block id 构造方式（task*1000 + trial//4）与各脚本
        # 对 run 的解读不一致，靠 np.isin(block_id) 复现划分反复出错。
        np.savez(os.path.join(OUT_DIR, f"split_{tag}.npz"),
                 train_mask=train_mask, val_mask=val_mask,
                 calib_mask=calib_mask, test_mask=test_mask,
                 train_blocks=np.array(tb), val_blocks=np.array(vb),
                 calib_blocks=np.array(cb), test_blocks=np.array(teb),
                 ch_names=np.array(ch))
        rows.append([tag, best_acc, tr_acc, 'OK'])
        print(f"  [{tag}] ✅ 完成 | val_acc={best_acc:.4f} | train自检={tr_acc:.4f} "
              f"| n_tr={int(train_mask.sum())} n_te={int(test_mask.sum())}")

    with open(os.path.join(OUT_DIR, "teacher_retrain_summary.csv"), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['Subject', 'Val_Acc', 'Train_SelfCheck', 'Status'])
        w.writerows(rows)
    ok = sum(1 for r in rows if r[3] == 'OK')
    print(f"\n完成：{ok}/{len(rows)} 通过自检。输出 {OUT_DIR}")


if __name__ == "__main__":
    main()
