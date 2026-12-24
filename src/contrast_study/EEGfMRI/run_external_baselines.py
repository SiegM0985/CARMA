#!/usr/bin/env python3
"""
run_comparison_table1_eegfmri_strict.py

Table 1 (EEG-fMRI 数据集) – 严格无偏版本（等价于 WBCIC 脚本 A）
- CSP + SVM (2‑ch)
- FBCSP + LDA (2‑ch, 已修正训练/测试分离)
- EEGNet (2‑ch)
- ShallowConvNet (2‑ch)
- EEG‑ITNet (2‑ch)
- Teacher (62‑ch, 全通道上限标尺)
- Ours (Student, 从 CSV 读取)

【关键设计】
1. 先提取 C3/C4 双通道，再执行 2×2 局部欧氏对齐（避免全脑污染）。
2. 将 val_blocks 顺序拆分为校准集 (前一半) 和测试集 (后一半)。
3. 所有深度学习模型使用校准集进行早停，测试集仅用于最终评估。
4. FBCSP 特征提取：训练集拟合 CSP，测试集仅 transform。
5. 教师模型使用全通道数据（62‑ch）和全通道 EA，单独评估。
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

# ========================= 路径配置（EEG-fMRI 专用） =========================
DATA_ROOT = r"D:\Coding\EEG-fMRI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_new_backbone"
STUDENT_EVAL_CSV = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Student_new_backbone_wo_EA\student_evaluation.csv"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\EEG-fMRI\summary_tables"
os.makedirs(OUT_DIR, exist_ok=True)

# ========================= 导入 EEG-fMRI 专用工具 =========================
sys.path.append(r"D:\Coding\pythonCode\FLiDA_Net\src\trainers\EEGfMRI")
from src.trainers.EEGfMRI.eegfmri_utils_new_backbone import (
    load_subject_data,
    map_labels_to_binary,
    get_channel_indices,
    compute_reference_covariance,
    apply_alignment,
    load_train_val_split_from_teacher,
    set_seed
)

# ========================= 深度学习模型定义（2 通道专用） =========================
class ShallowConvNet2(nn.Module):
    def __init__(self, n_chans=2, n_classes=2, input_time=750, dropout_rate=0.5):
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
    def __init__(self, n_chans=2, n_classes=2, input_time=750, F1=8, D=2, dropout_rate=0.25):
        super().__init__()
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


# ---------- EEG-ITNet (2‑ch) ----------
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
    def __init__(self, n_chans=2, n_classes=2, input_time=750, drop_prob=0.4):
        super().__init__()
        self.inception = _InceptionBlock(in_chans=n_chans, out_channels_list=(2, 4, 8), kernel_lengths=(16, 32, 64))
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop_prob)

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


# ========================= FBCSP 辅助函数（修正版） =========================
def butter_bandpass(lowcut, highcut, fs=250, order=4):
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

def extract_fbcsp_features_train(X, y, bands, csp_components=2):
    """返回训练特征及每个频带的 CSP 对象列表"""
    feats = []
    csp_objs = []
    for low, high in bands:
        b, a = butter_bandpass(low, high, fs=250)
        X_filt = filter_signal(X, b, a)
        csp = CSP(n_components=csp_components, reg=0.001)
        feat = csp.fit_transform(X_filt, y)
        feats.append(feat)
        csp_objs.append(csp)
    return np.concatenate(feats, axis=1), csp_objs

def extract_fbcsp_features_test(X, y, bands, csp_objs, csp_components=2):
    """使用训练好的 CSP 对象提取测试特征"""
    feats = []
    for (low, high), csp in zip(bands, csp_objs):
        b, a = butter_bandpass(low, high, fs=250)
        X_filt = filter_signal(X, b, a)
        feat = csp.transform(X_filt)
        feats.append(feat)
    return np.concatenate(feats, axis=1)

# ========================= 统一深度学习训练与评估（使用校准集早停） =========================
def train_and_eval_dl_model(model, X_train, y_train, X_val, y_val, X_test, y_test,
                            device, lr=1e-3, epochs=150, patience=25):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train)),
                              batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val)),
                            batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)),
                             batch_size=64, shuffle=False)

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

        # 在校准集上评估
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

    # 最终在测试集上评估
    model.eval()
    t_preds, t_trues = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            t_preds.extend(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
            t_trues.extend(yb.numpy())
    return accuracy_score(t_trues, t_preds)


# ========================= 单个被试评估 =========================
def evaluate_one_subject(subj_id, device='cuda'):
    subj_tag = f"Subject{subj_id}"
    result = {'Subject': subj_tag}

    # ---------- 1. 加载数据 ----------
    X_all, y_all, block_all, ch_names = load_subject_data(DATA_ROOT, subj_id)
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    # ---------- 2. 加载划分 (来自教师) ----------
    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)

    train_mask = np.isin(block_all, train_blocks)
    val_mask_full = np.isin(block_all, val_blocks)
    if val_mask_full.sum() < 4 or train_mask.sum() == 0:
        return None

    # 顺序拆分 val_blocks 为校准集 (前一半) 和测试集 (后一半)
    val_blocks_sorted = sorted(val_blocks)  # 保证顺序可重复
    mid_idx = len(val_blocks_sorted) // 2
    calib_blocks = val_blocks_sorted[:mid_idx]
    test_blocks = val_blocks_sorted[mid_idx:]

    calib_mask = np.isin(block_all, calib_blocks)
    test_mask = np.isin(block_all, test_blocks)
    if calib_mask.sum() == 0 or test_mask.sum() == 0:
        return None

    # ---------- 3. 提取原始数据 ----------
    X_train_raw = X_all[train_mask]
    X_calib_raw = X_all[calib_mask]
    X_test_raw = X_all[test_mask]
    y_train = y_all[train_mask]
    y_calib = y_all[calib_mask]
    y_test = y_all[test_mask]

    # ---------- 4. 双通道局部 EA (2×2) ----------
    ch_idx = get_channel_indices(['C3', 'C4'], ch_names)
    X_train_2ch = X_train_raw[:, ch_idx, :]
    X_calib_2ch = X_calib_raw[:, ch_idx, :]
    X_test_2ch = X_test_raw[:, ch_idx, :]

    try:
        R_inv_2ch = compute_reference_covariance([X_train_2ch])   # 2×2 参考
        X_train_2ch = apply_alignment(X_train_2ch, R_inv_2ch).astype(np.float32)
        X_calib_2ch = apply_alignment(X_calib_2ch, R_inv_2ch).astype(np.float32)
        X_test_2ch = apply_alignment(X_test_2ch, R_inv_2ch).astype(np.float32)
    except Exception as e:
        print(f"  [{subj_tag}] 局部 2×2 EA 错误: {e}")
        return None

    print(f"  [{subj_tag}] Train={len(y_train)}, Calib={len(y_calib)}, Test={len(y_test)}", end='')

    # ---------- 5. 基线 1: CSP + SVM ----------
    try:
        csp = CSP(n_components=2)
        feat_train = csp.fit_transform(X_train_2ch, y_train)
        feat_test = csp.transform(X_test_2ch)
        svm = SVC(kernel='rbf', C=1.0, random_state=42)
        svm.fit(feat_train, y_train)
        result['CSP_SVM'] = accuracy_score(y_test, svm.predict(feat_test))
    except Exception:
        result['CSP_SVM'] = np.nan

    # ---------- 6. 基线 2: FBCSP + LDA (修正版) ----------
    try:
        bands = [(4, 8), (8, 12), (12, 30), (30, 45)]
        feat_train_fb, csp_objs = extract_fbcsp_features_train(X_train_2ch, y_train, bands, csp_components=2)
        feat_test_fb = extract_fbcsp_features_test(X_test_2ch, y_test, bands, csp_objs, csp_components=2)
        lda = LDA(solver='lsqr', shrinkage='auto')
        lda.fit(feat_train_fb, y_train)
        result['FBCSP_LDA'] = accuracy_score(y_test, lda.predict(feat_test_fb))
    except Exception as e:
        print(f"\n  [FBCSP_LDA Error] {e}")
        result['FBCSP_LDA'] = np.nan

    # ---------- 7. 基线 3: EEGNet (2-ch) ----------
    try:
        model = EEGNet2(n_chans=2, n_classes=2, input_time=X_train_2ch.shape[2]).to(device)
        result['EEGNet_2ch'] = train_and_eval_dl_model(
            model, X_train_2ch, y_train, X_calib_2ch, y_calib, X_test_2ch, y_test, device
        )
    except Exception:
        result['EEGNet_2ch'] = np.nan

    # ---------- 8. 基线 4: ShallowConvNet (2-ch) ----------
    try:
        model = ShallowConvNet2(n_chans=2, n_classes=2, input_time=X_train_2ch.shape[2]).to(device)
        result['ShallowConvNet_2ch'] = train_and_eval_dl_model(
            model, X_train_2ch, y_train, X_calib_2ch, y_calib, X_test_2ch, y_test, device
        )
    except Exception:
        result['ShallowConvNet_2ch'] = np.nan

    # ---------- 9. 基线 5: EEG-ITNet (2-ch) ----------
    try:
        model = EEGITNet2(n_chans=2, n_classes=2, input_time=X_train_2ch.shape[2]).to(device)
        result['EEG_ITNet_2ch'] = train_and_eval_dl_model(
            model, X_train_2ch, y_train, X_calib_2ch, y_calib, X_test_2ch, y_test, device
        )
    except Exception:
        result['EEG_ITNet_2ch'] = np.nan

    # ---------- 10. 教师模型 (62‑ch, 全通道上限) ----------
    try:
        from src.trainers.EEGfMRI.teacher_eeg_fmri_new_backbone import RiemannTangentConformerTeacher
        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if os.path.exists(teacher_path):
            # 全通道 EA（基于训练集全通道）
            R_inv_full = compute_reference_covariance([X_train_raw])
            X_train_full = apply_alignment(X_train_raw, R_inv_full)
            X_test_full = apply_alignment(X_test_raw, R_inv_full)
            teacher = RiemannTangentConformerTeacher(
                n_chans=X_train_full.shape[1],
                input_window_samples=X_train_full.shape[2]
            ).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            X_test_full_t = torch.FloatTensor(X_test_full).to(device)
            with torch.no_grad():
                t_logits = teacher(X_test_full_t)
                t_preds = torch.argmax(t_logits, dim=1).cpu().numpy()
            result['Teacher_62ch'] = accuracy_score(y_test, t_preds)
            del teacher
            torch.cuda.empty_cache()
        else:
            result['Teacher_62ch'] = np.nan
    except Exception as e:
        print(f"\n  [Teacher Error] {e}")
        result['Teacher_62ch'] = np.nan

    print(f" | CSP={result.get('CSP_SVM',0):.3f} | EEGNet={result.get('EEGNet_2ch',0):.3f}")
    return result


# ========================= 主程序 =========================
def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print(f"🚀 Table 1 对比实验 (EEG-fMRI, 严格无偏版) | 设备: {device}")
    print(f"📂 数据根目录: {DATA_ROOT}")
    print(f"📂 教师路径: {TEACHER_CKPT_DIR}")
    print(f"📂 输出路径: {OUT_DIR}")
    print("=" * 70)

    # ---------- 读取学生模型的 Base_Acc ----------
    ours_map = {}
    if os.path.exists(STUDENT_EVAL_CSV):
        import pandas as pd
        df = pd.read_csv(STUDENT_EVAL_CSV)
        for _, row in df.iterrows():
            subj_val = row['Subject']
            subj_str = str(subj_val).strip()
            if subj_str.lower().startswith('subject'):
                subj_str = subj_str.replace('Subject', '').replace('subject', '')
            subj_num = int(float(subj_str))
            ours_map[subj_num] = row['Base_Acc']
    else:
        print(f"⚠️ 未找到学生评估 CSV: {STUDENT_EVAL_CSV}")

    all_results = []
    for subj_idx in range(1, 18):
        subj_id = f"{subj_idx:02d}"
        print(f"\n━━━━━━━ Subject{subj_id} ━━━━━━━")
        res = evaluate_one_subject(subj_id, device)
        if res is None:
            print(f"  ⚠️ 跳过 Subject{subj_id} (数据或划分缺失)")
            continue
        res['Ours_Student'] = ours_map.get(subj_idx, np.nan)   # 注意 key 为 int
        all_results.append(res)

    # ---------- 保存 CSV ----------
    if all_results:
        fieldnames = ['Subject', 'CSP_SVM', 'FBCSP_LDA', 'EEGNet_2ch',
                      'ShallowConvNet_2ch', 'EEG_ITNet_2ch', 'Teacher_62ch', 'Ours_Student']
        csv_path = os.path.join(OUT_DIR, 'table1_full_results_eegfmri_strict.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        # 汇总统计
        print("\n" + "=" * 70)
        print("📊 Table 1 汇总统计 (平均准确率 ± 标准差)")
        print("=" * 70)
        import pandas as pd
        df = pd.DataFrame(all_results)
        for col in fieldnames[1:]:
            mean_val = df[col].mean()
            std_val = df[col].std()
            count = df[col].count()
            print(f"  {col:20s}: {mean_val:.4f} ± {std_val:.4f}  (N={count})")
        print(f"\n✅ 完整结果已保存至: {csv_path}")
    else:
        print("❌ 没有成功处理任何被试，请检查数据路径和 split 文件。")

if __name__ == "__main__":
    main()