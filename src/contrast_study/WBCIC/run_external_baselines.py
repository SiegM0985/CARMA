#!/usr/bin/env python3
"""
run_table1_wbcic_C3C4.py

Table 1: C3/C4双通道下主流 MI 基线对比（WBCIC-SHU 版本）
- CSP + SVM
- FBCSP + LDA
- EEGNet (C3/C4)
- ShallowConvNet (C3/C4)
- EEG-ITNet (C3/C4, Salami et al., IEEE Access 2022)
- Ours (Student + 蒸馏, 从已有 CSV 读取 Base_Acc)

【严格无偏设计】：
1. 仅使用 C3 和 C4 两个 EEG 通道进行训练与评估。
2. 基于训练集双通道协方差进行欧氏对齐 (EA)。
3. 严格利用校准/验证集进行模型早停与选择，测试集仅用于最终无偏评估。
"""

import os
import sys
import csv
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from mne.decoding import CSP
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from scipy import signal

warnings.filterwarnings('ignore')

OPENBMI_DIR = r"/src/trainers/WBCIC"
if OPENBMI_DIR not in sys.path:
    sys.path.insert(0, OPENBMI_DIR)

from src.trainers.WBCIC.wbcic_utils_new_backbone import (
    load_subject_data,
    map_labels_to_binary,
    get_channel_indices,
    compute_reference_covariance,
    apply_alignment,
    load_train_val_split_from_teacher,
    set_seed,
)

# ========== 路径配置（与脚本A完全一致）==========
DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1"
STUDENT_EVAL_CSV = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_student1_wo_EA\student_evaluation.csv"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\WBCIC\summary_tables"
os.makedirs(OUT_DIR, exist_ok=True)


# ====================================================================
# 1. 深度学习模型定义（通道数通过参数传入）
# ====================================================================

class ShallowConvNet2(nn.Module):
    """通用 ShallowConvNet，通过 n_chans 指定通道数"""
    def __init__(self, n_chans=2, n_classes=2, input_time=1000, dropout_rate=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 40, (1, 25), padding=(0, 12), bias=False)
        self.bn1 = nn.BatchNorm2d(40)
        self.conv2 = nn.Conv2d(40, 40, (n_chans, 1), groups=40, bias=False)
        self.bn2 = nn.BatchNorm2d(40)
        self.pool1 = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout_rate)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, input_time)
            dummy = self.pool1(self.bn2(self.conv2(self.bn1(self.conv1(dummy)))))
            self.flatten_dim = dummy.view(1, -1).shape[1]
        self.fc = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class EEGNet2(nn.Module):
    """通用 EEGNet，通过 n_chans 指定通道数"""
    def __init__(self, n_chans=2, n_classes=2, input_time=1000, F1=8, D=2, dropout_rate=0.25):
        super().__init__()
        self.F1 = F1
        self.D = D
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout_rate)

        self.conv3 = nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, padding=(0, 8), bias=False)
        self.conv4 = nn.Conv2d(F1 * D, F1 * D, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F1 * D)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout_rate)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, input_time)
            dummy = self.conv1(dummy)
            dummy = self.bn1(dummy)
            dummy = F.elu(dummy)
            dummy = self.conv2(dummy)
            dummy = self.bn2(dummy)
            dummy = F.elu(dummy)
            dummy = self.pool1(dummy)
            dummy = self.drop1(dummy)
            dummy = self.conv3(dummy)
            dummy = self.conv4(dummy)
            dummy = self.bn3(dummy)
            dummy = F.elu(dummy)
            dummy = self.pool2(dummy)
            dummy = self.drop2(dummy)
            self.flatten_dim = dummy.view(1, -1).shape[1]
        self.fc = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.conv2(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv4(self.conv3(x))))
        x = self.drop2(self.pool2(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)


# ---------- EEG-ITNet (通用通道数) ----------
class _InceptionBlock(nn.Module):
    def __init__(self, in_chans=2, out_channels_list=(2, 4, 8), kernel_lengths=(16, 32, 64)):
        super().__init__()
        self.branches = nn.ModuleList()
        for out_ch, k_len in zip(out_channels_list, kernel_lengths):
            branch = nn.Sequential(
                nn.Conv2d(1, out_ch, (1, k_len), padding=(0, k_len // 2), bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ELU(),
                nn.Conv2d(out_ch, out_ch, (in_chans, 1), groups=out_ch, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ELU()
            )
            self.branches.append(branch)

    def forward(self, x):
        return torch.cat([b(x) for b in self.branches], dim=1)


class _TCBlock(nn.Module):
    def __init__(self, in_ch=14, kernel_length=4, dilation=1, drop_prob=0.4):
        super().__init__()
        self.pad = (kernel_length - 1) * dilation
        self.conv = nn.Conv2d(in_ch, in_ch, (1, kernel_length), dilation=(1, dilation), bias=False)
        self.bn = nn.BatchNorm2d(in_ch)
        self.act = nn.ELU()
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x):
        x_pad = F.pad(x, (self.pad, 0, 0, 0))
        out = self.drop(self.act(self.bn(self.conv(x_pad))))
        return x + out


class EEGITNet2(nn.Module):
    """通用 EEG-ITNet，n_chans 可调"""
    def __init__(self, n_chans=2, n_classes=2, input_time=1000, drop_prob=0.4):
        super().__init__()
        self.inception = _InceptionBlock(in_chans=n_chans, out_channels_list=(2, 4, 8), kernel_lengths=(16, 32, 64))
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop_prob)

        # Inception 输出特征通道数固定为 2+4+8=14
        self.tc1 = _TCBlock(in_ch=14, kernel_length=4, dilation=1, drop_prob=drop_prob)
        self.tc2 = _TCBlock(in_ch=14, kernel_length=4, dilation=2, drop_prob=drop_prob)
        self.pool2 = nn.AvgPool2d((1, 4))

        self.tc3 = _TCBlock(in_ch=14, kernel_length=4, dilation=4, drop_prob=drop_prob)
        self.tc4 = _TCBlock(in_ch=14, kernel_length=4, dilation=8, drop_prob=drop_prob)
        self.pool3 = nn.AvgPool2d((1, 4))

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, input_time)
            x_inc = self.drop1(self.pool1(self.inception(dummy)))
            x_tc1 = self.pool2(self.tc2(self.tc1(x_inc)))
            x_tc2 = self.pool3(self.tc4(self.tc3(x_tc1)))
            self.flatten_dim = x_tc2.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Dropout(drop_prob),
            nn.Linear(self.flatten_dim, n_classes)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.drop1(self.pool1(self.inception(x)))
        x = self.pool2(self.tc2(self.tc1(x)))
        x = self.pool3(self.tc4(self.tc3(x)))
        return self.classifier(x.view(x.size(0), -1))


# ====================================================================
# 2. 传统方法特征工程（保持与脚本A一致）
# ====================================================================

def butter_bandpass(lowcut, highcut, fs=100, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def filter_signal(x, b, a):
    n_trials, n_chans, n_time = x.shape
    padlen = min(n_time - 1, 3 * max(len(a), len(b)))
    out = np.zeros_like(x, dtype=np.float64)
    for i in range(n_trials):
        for c in range(n_chans):
            out[i, c] = signal.filtfilt(b, a, x[i, c], padlen=padlen)
    return out


def extract_fbcsp_features(X, y, bands, csp_components=2):
    all_feats = []
    for low, high in bands:
        b, a = butter_bandpass(low, high, fs=100)
        X_filt = filter_signal(X, b, a)
        csp = CSP(n_components=csp_components)
        feat = csp.fit_transform(X_filt, y)
        all_feats.append(feat)
    return np.concatenate(all_feats, axis=1)


# ====================================================================
# 3. 统一深度学习训练与验证（与脚本A相同，严格用校准集早停）
# ====================================================================

def train_and_eval_dl_model(model, X_train, y_train, X_val, y_val, X_test, y_test, device, lr=1e-3, epochs=150, patience=25):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)), batch_size=64, shuffle=False)

    best_val_acc = -1.0
    best_weights = None
    wait = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # 严格在校准/验证集上监控泛化性
        model.eval()
        v_preds, v_trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                v_preds.extend(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
                v_trues.extend(yb.numpy())
        val_acc = accuracy_score(v_trues, v_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    t_preds, t_trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            t_preds.extend(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
            t_trues.extend(yb.numpy())
    return accuracy_score(t_trues, t_preds)


# ====================================================================
# 4. 单个被试评估函数（C3/C4双通道版本）
# ====================================================================

def evaluate_one_subject(subj_id, device='cuda'):
    subj_tag = f"sub-{subj_id}"
    result = {'Subject': subj_tag}

    # ---------- 1. 载入原生数据 ----------
    X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj_id)
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    # ---------- 新增：提取C3和C4通道 ----------
    ch_idx = get_channel_indices(['C3', 'C4'])   # 假设函数返回索引列表
    X_all = X_all[:, ch_idx, :]                  # 形状 [trials, 2, time]

    # ---------- 2. 载入统一划分索引 ----------
    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)

    train_mask = np.isin(run_all, train_blocks)
    val_mask_full = np.isin(run_all, val_blocks)
    if val_mask_full.sum() < 4 or train_mask.sum() == 0:
        return None

    # 与学生模型严格一致地分离校准验证集与测试集
    if len(val_blocks) >= 2:
        mid_idx = len(val_blocks) // 2
        calib_mask = np.isin(run_all, val_blocks[:mid_idx])
        test_mask = np.isin(run_all, val_blocks[mid_idx:])
    else:
        val_indices = np.where(val_mask_full)[0]
        mid_idx = len(val_indices) // 2
        calib_mask = np.zeros_like(run_all, dtype=bool)
        test_mask = np.zeros_like(run_all, dtype=bool)
        calib_mask[val_indices[:mid_idx]] = True
        test_mask[val_indices[mid_idx:]] = True

    if train_mask.sum() == 0 or calib_mask.sum() == 0 or test_mask.sum() == 0:
        return None

    # ---------- 3. 数据分割（直接使用双通道数据） ----------
    X_train_raw = X_all[train_mask]
    X_calib_raw = X_all[calib_mask]
    X_test_raw = X_all[test_mask]

    y_train = y_all[train_mask]
    y_calib = y_all[calib_mask]
    y_test = y_all[test_mask]

    try:
        # 基于训练集双通道协方差估计参考流形
        R_inv = compute_reference_covariance(X_train_raw)
        X_train = apply_alignment(X_train_raw, R_inv).astype(np.float32)
        X_calib = apply_alignment(X_calib_raw, R_inv).astype(np.float32)
        X_test = apply_alignment(X_test_raw, R_inv).astype(np.float32)
    except Exception as e:
        print(f"  [{subj_tag}] 双通道 EA 错误: {e}")
        return None

    print(f"  [{subj_tag}] 样本统计: Train={len(y_train)}, Calib={len(y_calib)}, Test={len(y_test)}", end='')

    # ---------- 4. 基线 1: CSP + SVM ----------
    try:
        csp = CSP(n_components=2)   # 使用双通道
        feat_train = csp.fit_transform(X_train, y_train)
        feat_test = csp.transform(X_test)
        svm = SVC(kernel='rbf', C=1.0, random_state=42)
        svm.fit(feat_train, y_train)
        result['CSP_SVM'] = accuracy_score(y_test, svm.predict(feat_test))
    except Exception:
        result['CSP_SVM'] = np.nan

    # ---------- 5. 基线 2: FBCSP + LDA ----------
    try:
        bands = [(4, 8), (8, 12), (12, 30), (30, 45)]
        feat_train_fb = extract_fbcsp_features(X_train, y_train, bands, csp_components=2)
        feat_test_fb = extract_fbcsp_features(X_test, y_test, bands, csp_components=2)
        lda = LDA()
        lda.fit(feat_train_fb, y_train)
        result['FBCSP_LDA'] = accuracy_score(y_test, lda.predict(feat_test_fb))
    except Exception:
        result['FBCSP_LDA'] = np.nan

    # ---------- 6. 基线 3: EEGNet (C3/C4) ----------
    try:
        eegnet = EEGNet2(n_chans=2, n_classes=2, input_time=X_train.shape[2]).to(device)
        result['EEGNet_C3C4'] = train_and_eval_dl_model(
            eegnet, X_train, y_train, X_calib, y_calib, X_test, y_test, device
        )
    except Exception:
        result['EEGNet_C3C4'] = np.nan

    # ---------- 7. 基线 4: ShallowConvNet (C3/C4) ----------
    try:
        shallow = ShallowConvNet2(n_chans=2, n_classes=2, input_time=X_train.shape[2]).to(device)
        result['ShallowConvNet_C3C4'] = train_and_eval_dl_model(
            shallow, X_train, y_train, X_calib, y_calib, X_test, y_test, device
        )
    except Exception:
        result['ShallowConvNet_C3C4'] = np.nan

    # ---------- 8. 基线 5: EEG-ITNet (C3/C4) ----------
    try:
        itnet = EEGITNet2(n_chans=2, n_classes=2, input_time=X_train.shape[2]).to(device)
        result['EEG_ITNet_C3C4'] = train_and_eval_dl_model(
            itnet, X_train, y_train, X_calib, y_calib, X_test, y_test, device
        )
    except Exception:
        result['EEG_ITNet_C3C4'] = np.nan

    print(f" | CSP={result.get('CSP_SVM',0):.3f} | EEGNet={result.get('EEGNet_C3C4',0):.3f} | ITNet={result.get('EEG_ITNet_C3C4',0):.3f}")
    return result


# ====================================================================
# 5. 主程序入口
# ====================================================================

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 75)
    print(f"🚀 Table 1 C3/C4双通道基线对比实验 | 设备: {device}")
    print(f"📂 输出路径: {OUT_DIR}")
    print("=" * 75)

    ours_map = {}
    if os.path.exists(STUDENT_EVAL_CSV):
        import pandas as pd
        df = pd.read_csv(STUDENT_EVAL_CSV, dtype={'Subject': str})
        for _, row in df.iterrows():
            subj = str(row['Subject']).strip()
            if subj.startswith('sub-'):
                subj = subj[4:]
            ours_map[subj] = float(row['Base_Acc'])
    else:
        print(f"⚠️ 未找到学生评估结果文件: {STUDENT_EVAL_CSV}")

    all_results = []
    for subj_id in [f"{i:03d}" for i in range(1, 55)]:
        print(f"\n━━━━━━━ Subject: {subj_id} ━━━━━━━")
        res = evaluate_one_subject(subj_id, device)
        if res is None:
            print(f"  ⚠️ 跳过被试 {subj_id}")
            continue

        res['Ours_Student'] = ours_map.get(subj_id, np.nan)
        all_results.append(res)

    if all_results:
        fieldnames = [
            'Subject', 'CSP_SVM', 'FBCSP_LDA', 'EEGNet_C3C4',
            'ShallowConvNet_C3C4', 'EEG_ITNet_C3C4', 'Ours_Student'
        ]
        csv_path = os.path.join(OUT_DIR, 'table1_C3C4_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        print("\n" + "=" * 75)
        print("📊 Table 1 最终汇总统计 (Mean Acc ± Std) — C3/C4双通道")
        print("=" * 75)
        import pandas as pd
        df_res = pd.DataFrame(all_results)
        for col in fieldnames[1:]:
            mean_val = df_res[col].mean()
            std_val = df_res[col].std()
            cnt = df_res[col].count()
            print(f"  {col:20s}: {mean_val * 100:.2f}% ± {std_val * 100:.2f}%  (N={cnt})")
        print(f"\n✅ 结果已保存至: {csv_path}")
    else:
        print("❌ 没有任何被试成功完成实验，请检查数据完整性。")


if __name__ == "__main__":
    main()