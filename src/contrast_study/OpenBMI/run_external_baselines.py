#!/usr/bin/env python3
"""
run_comparison_table1.py

Table 1: 极端通道（C3/C4）下的主流 MI 基线对比
- CSP + SVM
- FBCSP + LDA
- EEGNet (2-ch)
- ShallowConvNet (2-ch)
- Teacher (62-ch, 上限标尺)
- Ours (Student + 蒸馏, 从已有 CSV 提取)

所有模型严格复用同一套 train/val/test 划分与欧氏对齐预处理。
"""

import os
import sys
import csv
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
from scipy.linalg import sqrtm, inv
warnings.filterwarnings('ignore')

# ========================= 路径配置 =========================
DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone"
STUDENT_EVAL_CSV = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Student_new_backbone\student_evaluation.csv"
OUT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\comparison\OpenBMI\summary_tables"
os.makedirs(OUT_DIR, exist_ok=True)

# ========================= 工具函数导入（从 bmi_utils 复用逻辑） =========================
# 为避免循环导入，手动复制必要函数，或直接导入
# 这里为了独立运行，从 bmi_utils_mix_session 导入关键函数
sys.path.append(r"D:\Coding\pythonCode\FLiDA_Net")
from src.trainers.OpenBMI.bmi_utils_mix_session import (
    load_subject_data,
    map_labels_to_binary,
    get_channel_indices,
    compute_reference_covariance,
    apply_alignment,
    load_train_val_split_from_teacher,
    set_seed,
    OPENBMI_CHANNEL_NAMES_62
)

# ========================= 深度学习模型定义（与你的学生/教师完全独立） =========================
class ShallowConvNet2(nn.Module):
    """2 通道专用 ShallowConvNet，结构与 braindecode 版本对齐"""
    def __init__(self, n_chans=2, n_classes=2, input_time=1000, dropout_rate=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 40, (1, 25), padding=(0, 12), bias=False)
        self.bn1 = nn.BatchNorm2d(40)
        self.conv2 = nn.Conv2d(40, 40, (n_chans, 1), groups=40, bias=False)
        self.bn2 = nn.BatchNorm2d(40)
        self.pool1 = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout_rate)

        # 计算 flatten 维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_chans, input_time)
            dummy = self.pool1(self.bn2(self.conv2(self.bn1(self.conv1(dummy)))))
            self.flatten_dim = dummy.view(1, -1).shape[1]

        self.fc = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x):
        # x: (B, C, T) -> (B, 1, C, T)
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
    """2 通道专用 EEGNet，与原始版本对齐"""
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


# ========================= 辅助函数：FBCSP 频带划分 =========================
def butter_bandpass(lowcut, highcut, fs=100, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def filter_signal(x, b, a):
    n_trials, n_chans, n_time = x.shape
    # 计算安全的 padlen，保证不超过时间长度
    padlen = min(n_time - 1, 3 * max(len(a), len(b)))
    out = np.zeros_like(x, dtype=np.float64)
    for i in range(n_trials):
        for c in range(n_chans):
            out[i, c] = signal.filtfilt(b, a, x[i, c], padlen=padlen)
    return out

def extract_fbcsp_features(X, y, bands, csp_components=2):
    """对每个频带提取 CSP 特征并拼接"""
    all_feats = []
    for low, high in bands:
        b, a = butter_bandpass(low, high, fs=100)
        X_filt = filter_signal(X, b, a)
        # CSP 拟合与变换
        csp = CSP(n_components=csp_components)
        feat = csp.fit_transform(X_filt, y)
        all_feats.append(feat)
    return np.concatenate(all_feats, axis=1)


# ========================= 主评估函数 =========================
def evaluate_one_subject(subj_id, device='cuda'):
    """
    对单个被试运行所有基线，返回字典 {method_name: accuracy}
    """
    subj_tag = f"S{int(subj_id):03d}"
    result = {'Subject': subj_tag}

    # ---------- 1. 加载数据 ----------
    X_all, y_all, run_all = load_subject_data(DATA_ROOT, int(subj_id))
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    # ---------- 2. 加载 block 划分 ----------
    split_path = os.path.join(TEACHER_CKPT_DIR, f"split_{subj_tag}.npz")
    if not os.path.exists(split_path):
        return None
    train_blocks, val_blocks = load_train_val_split_from_teacher(split_path)

    train_mask = np.isin(run_all, train_blocks)
    val_mask = np.isin(run_all, val_blocks)

    if val_mask.sum() < 4 or train_mask.sum() == 0:
        return None

    # 与学生脚本完全一致的 test_mask 划分 (val 的后半部分)
    val_indices = np.where(val_mask)[0]
    np.random.shuffle(val_indices)  # 注：shuffle 基于全局 seed=42，与学生一致
    mid_idx = len(val_indices) // 2
    test_mask = np.zeros_like(run_all, dtype=bool)
    test_mask[val_indices[mid_idx:]] = True

    # ---------- 3. 欧氏对齐 (所有方法共享) ----------
    R_inv_sqrt = compute_reference_covariance([X_all[train_mask]])
    X_train_full = apply_alignment(X_all[train_mask], R_inv_sqrt)
    X_test_full = apply_alignment(X_all[test_mask], R_inv_sqrt)
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]

    # ---------- 4. 获取 C3/C4 通道数据 ----------
    ch_idx = get_channel_indices(['C3', 'C4'])
    X_train_2ch = X_train_full[:, ch_idx, :].astype(np.float32)
    X_test_2ch = X_test_full[:, ch_idx, :].astype(np.float32)

    print(f"  [{subj_tag}] Train={len(y_train)}, Test={len(y_test)}", end='')

    # ---------- 5. 方法1: CSP + SVM ----------
    try:
        csp = CSP(n_components=2)
        feat_train_csp = csp.fit_transform(X_train_2ch, y_train)
        feat_test_csp = csp.transform(X_test_2ch)
        svm = SVC(kernel='rbf', C=1.0, random_state=42)
        svm.fit(feat_train_csp, y_train)
        pred_csp = svm.predict(feat_test_csp)
        result['CSP_SVM'] = accuracy_score(y_test, pred_csp)
    except Exception as e:
        print(f"\n  [CSP_SVM Error] {e}")
        result['CSP_SVM'] = np.nan

    # ---------- 6. 方法2: FBCSP + LDA ----------
    try:
        # 频带: theta(4-8), alpha(8-12), beta(12-30), gamma_low(30-45)
        bands = [(4, 8), (8, 12), (12, 30), (30, 45)]
        feat_train_fbcsp = extract_fbcsp_features(X_train_2ch, y_train, bands, csp_components=2)
        feat_test_fbcsp = extract_fbcsp_features(X_test_2ch, y_test, bands, csp_components=2)
        lda = LDA()
        lda.fit(feat_train_fbcsp, y_train)
        pred_fbcsp = lda.predict(feat_test_fbcsp)
        result['FBCSP_LDA'] = accuracy_score(y_test, pred_fbcsp)
    except Exception as e:
        print(f"\n  [FBCSP_LDA Error] {e}")
        result['FBCSP_LDA'] = np.nan

    # ---------- 7. 方法3: EEGNet (2-ch) ----------
    try:
        model = EEGNet2(n_chans=2, n_classes=2, input_time=X_train_2ch.shape[2]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()

        train_ds = TensorDataset(torch.FloatTensor(X_train_2ch), torch.LongTensor(y_train))
        test_ds = TensorDataset(torch.FloatTensor(X_test_2ch), torch.LongTensor(y_test))
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

        # 早停训练
        best_acc = 0.0
        patience = 20
        wait = 0
        for epoch in range(150):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            # 验证测试集
            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                    trues.extend(yb.numpy())
            acc = accuracy_score(trues, preds)
            if acc > best_acc:
                best_acc = acc
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break

        result['EEGNet_2ch'] = best_acc
    except Exception as e:
        print(f"\n  [EEGNet Error] {e}")
        result['EEGNet_2ch'] = np.nan

    # ---------- 8. 方法4: ShallowConvNet (2-ch) ----------
    try:
        model = ShallowConvNet2(n_chans=2, n_classes=2, input_time=X_train_2ch.shape[2]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.CrossEntropyLoss()

        train_ds = TensorDataset(torch.FloatTensor(X_train_2ch), torch.LongTensor(y_train))
        test_ds = TensorDataset(torch.FloatTensor(X_test_2ch), torch.LongTensor(y_test))
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

        best_acc = 0.0
        patience = 20
        wait = 0
        for epoch in range(150):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            model.eval()
            preds, trues = [], []
            with torch.no_grad():
                for xb, yb in test_loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                    trues.extend(yb.numpy())
            acc = accuracy_score(trues, preds)
            if acc > best_acc:
                best_acc = acc
                wait = 0
            else:
                wait += 1
            if wait >= patience:
                break

        result['ShallowConvNet_2ch'] = best_acc
    except Exception as e:
        print(f"\n  [ShallowConvNet Error] {e}")
        result['ShallowConvNet_2ch'] = np.nan

    # ---------- 9. 教师模型 (62-ch, 上限标尺) ----------
    try:
        from src.trainers.OpenBMI.teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
        teacher_path = os.path.join(TEACHER_CKPT_DIR, f"teacher_best_{subj_tag}_binary.pth")
        if os.path.exists(teacher_path):
            teacher = RiemannTangentConformerTeacher(n_chans=62, input_window_samples=X_train_full.shape[2]).to(device)
            teacher.load_state_dict(torch.load(teacher_path, map_location=device))
            teacher.eval()
            # 全通道测试数据 (已 EA 对齐)
            X_test_full_t = torch.FloatTensor(X_test_full).to(device)
            with torch.no_grad():
                t_logits = teacher(X_test_full_t)
                t_preds = torch.argmax(t_logits, dim=1).cpu().numpy()
            result['Teacher_62ch'] = accuracy_score(y_test, t_preds)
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
    print(f"🚀 Table 1 对比实验开始 | 设备: {device}")
    print(f"📂 数据根目录: {DATA_ROOT}")
    print(f"📂 教师路径: {TEACHER_CKPT_DIR}")
    print(f"📂 输出路径: {OUT_DIR}")
    print("=" * 70)

    all_results = []

    # 先读取学生模型的 Base_Acc (无拒判) 用于填充 Ours
    ours_map = {}
    if os.path.exists(STUDENT_EVAL_CSV):
        import pandas as pd
        df = pd.read_csv(STUDENT_EVAL_CSV, dtype={'Subject': str})  # 强制读为字符串
        for _, row in df.iterrows():
            subj = row['Subject'].strip()
            # 如果读进来是 'S001'，直接取数字；如果读进来是 '1'，直接转 int
            if subj.startswith('S'):
                subj = subj[1:]
            ours_map[int(subj)] = row['Base_Acc']

    for subj_id in range(1, 55):
        print(f"\n━━━━━━━ S{subj_id:03d} ━━━━━━━")
        res = evaluate_one_subject(subj_id, device)
        if res is None:
            print(f"  ⚠️ 跳过 S{subj_id:03d} (数据或划分缺失)")
            continue
        # 填充 Ours
        res['Ours_Student'] = ours_map.get(int(subj_id), np.nan)
        all_results.append(res)

    # ---------- 写入 CSV ----------
    if all_results:
        fieldnames = ['Subject', 'CSP_SVM', 'FBCSP_LDA', 'EEGNet_2ch',
                      'ShallowConvNet_2ch', 'Teacher_62ch', 'Ours_Student']
        csv_path = os.path.join(OUT_DIR, 'table1_full_results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        # 额外打印汇总统计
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