#!/usr/bin/env python3
"""
WBCIC-SHU 数据加载、黎曼几何与数学自洽共形拒判工具集  (rev2)

rev2 相对原版的改动（仅协议层，不动创新点算法本身）：
  1. 新增 block_level_split_5way：把原 calib 再切成 calibT(温度标定) 与 calibCP(共形标定)，
     修复"温度与共形共用同一标定集 → exchangeability 被破坏 → 名义 90% 覆盖实测 39%"的问题。
  2. 新增 load_split_5way：兼容读取 4 路旧文件（fallback 时会把 calib 一分为二并按 index 说明打印）。
  3. 新增 MondrianConformalRejector：基于类条件共形 p 值的拒判器，输出 C = 1 - p_hat 作为
     连续不可接受度（可直接做 AURC / Risk@Cov），取代原 set_size!=1 的离散判据。
  4. 新增 compute_risk_coverage_curve / compute_aurc_from_score：AURC 改为基于 p 值排序，
     与拒判器同源（原实现用 argmax 置信度，与拒判器完全脱耦）。
  5. 新增 KDAudit：蒸馏分量统计器，用于第 0 步诊断（margin 归零比例 / T_i / LEM 秩亏 / 余弦）。
  6. 数值细节：ECE 分箱改为左闭右开并把 conf==1.0 归入最后一箱；compute_riemann_mean 固定子采样。

⚠️ 原 DeploymentConformalPredictor / block_level_split_4way 保留未删，便于对照复现旧结果。
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.linalg import sqrtm

try:  # scipy >= 1.12 已移除 scipy.linalg.inv
    from scipy.linalg import inv as _sp_inv
except ImportError:  # pragma: no cover
    _sp_inv = np.linalg.inv


def _safe_inv(m):
    m = (m + m.T) / 2.0
    return _sp_inv(m)


N_SESSIONS = 3
N_BLOCKS_PER_SESSION = 5
TRIALS_PER_BLOCK_2C = 40

WBCIC_CHANNEL_NAMES_58 = [
    'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4',
    'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FC2', 'FC4', 'FC6', 'FT8',
    'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
    'TP7', 'CP5', 'CP3', 'CP1', 'CP2', 'CP4', 'CP6', 'TP8',
    'P7', 'P5', 'P3', 'P1', 'P2', 'P4', 'P6', 'P8',
    'PO7', 'PO5', 'PO3', 'POz', 'PO4', 'PO6', 'PO8',
    'O1', 'Oz', 'O2'
]

# 感觉运动皮层 6 个核心导联（生理拓扑核心子图）
MOTOR_CHANNELS_6 = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4']
# 8 导联扩展（前/中/后三层 + 中线），与 OpenBMI 8 通道版保持一致的方法论
MOTOR_CHANNELS_8 = ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4', 'Cz', 'CPz']


def get_channel_indices(channel_names, full_channel_list=WBCIC_CHANNEL_NAMES_58):
    indices = []
    for name in channel_names:
        if name not in full_channel_list:
            raise ValueError(f"通道 '{name}' 不在通道列表中。")
        indices.append(full_channel_list.index(name))
    return indices


def load_subject_data(data_root, subj_id, n_sessions=N_SESSIONS,
                      n_blocks_per_session=N_BLOCKS_PER_SESSION,
                      trials_per_block=TRIALS_PER_BLOCK_2C):
    """注意：mat 文件名使用 judge = subj+1 (subj>=11)，这是数据集本身的命名规则。"""
    X_sessions, y_sessions, block_id_sessions = [], [], []
    for ses in range(1, n_sessions + 1):
        subj_num = int(subj_id)
        judge = subj_num + 1 if subj_num >= 11 else subj_num
        mat_path = os.path.join(
            data_root,
            f"sub-{subj_id}", f"ses-{ses:02d}", "eeg",
            f"sub-{judge:03d}_ses-{ses:02d}_task-motorimagery_eeg.mat"
        )
        if not os.path.exists(mat_path):
            continue
        mat = loadmat(mat_path)
        data = mat['data']
        labels = mat['labels'].squeeze()
        data = np.transpose(data, (2, 0, 1)).astype(np.float32)
        n_trials = labels.shape[0]
        block_within_session = np.arange(n_trials) // trials_per_block
        block_id = ses * 100 + block_within_session
        X_sessions.append(data)
        y_sessions.append(labels)
        block_id_sessions.append(block_id)
    if len(X_sessions) == 0:
        return None, None, None
    return (np.concatenate(X_sessions, axis=0),
            np.concatenate(y_sessions, axis=0),
            np.concatenate(block_id_sessions, axis=0))


def map_labels_to_binary(y_all):
    y_mapped = (y_all.astype(np.int64) - 1)
    assert set(np.unique(y_mapped)).issubset({0, 1}), f"标签映射异常: {np.unique(y_all)}"
    return y_mapped


# ---------------------------------------------------------------------------
# 划分：4 路（旧，保留对照）与 5 路（rev2 启用）
# ---------------------------------------------------------------------------

def block_level_split_4way(y_all, block_id_all,
                           val_frac=0.15, calib_frac=0.10, test_frac=0.10,
                           seed=42):
    rng = np.random.RandomState(seed)
    unique_blocks = np.unique(block_id_all)

    block_label = {}
    for b in unique_blocks:
        labels_in_block = y_all[block_id_all == b]
        block_label[b] = int(np.argmax(np.bincount(labels_in_block, minlength=2)))

    blocks_by_label = {0: [], 1: []}
    for b in unique_blocks:
        blocks_by_label[block_label[b]].append(b)

    train_b, val_b, calib_b, test_b = [], [], [], []
    for lab in (0, 1):
        blocks = np.array(sorted(blocks_by_label[lab]))
        n = len(blocks)
        if n < 4:
            train_b.extend(blocks.tolist())
            continue
        perm = rng.permutation(blocks)
        n_val = max(1, int(round(n * val_frac)))
        n_calib = max(1, int(round(n * calib_frac)))
        n_test = max(1, int(round(n * test_frac)))
        while n_val + n_calib + n_test >= n:
            if n_val > 1:
                n_val -= 1
            elif n_calib > 1:
                n_calib -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        val_b.extend(perm[:n_val].tolist())
        calib_b.extend(perm[n_val:n_val + n_calib].tolist())
        test_b.extend(perm[n_val + n_calib:n_val + n_calib + n_test].tolist())
        train_b.extend(perm[n_val + n_calib + n_test:].tolist())

    train_mask = np.isin(block_id_all, train_b)
    val_mask = np.isin(block_id_all, val_b)
    calib_mask = np.isin(block_id_all, calib_b)
    test_mask = np.isin(block_id_all, test_b)
    return (train_mask, val_mask, calib_mask, test_mask,
            sorted(train_b), sorted(val_b), sorted(calib_b), sorted(test_b))


def block_level_split_5way(y_all, block_id_all,
                           val_frac=0.15, calibt_frac=0.10, calibcp_frac=0.10,
                           test_frac=0.10, seed=42, min_calib_per_class=12,
                           require_balanced=True):
    """
    按 block 分层切 5 路：train / val / calibT / calibCP / test。

    calibT  : 只用于拟合温度标量 T（TemperatureScaler）
    calibCP : 只用于拟合共形分位数阈值
    两者分离是 split-conformal 覆盖率保证成立的前提（原实现共用 calib，保证失效）。

    require_balanced=True 时，若 calibT/calibCP/test 出现空类或每类样本过少则**直接报错**
    （原实现只打印 [warn] 就继续，会在空类上照样算出共形阈值）。

    返回 (masks dict, blocks dict)。
    """
    rng = np.random.RandomState(seed)
    unique_blocks = np.unique(block_id_all)

    block_label = {}
    for b in unique_blocks:
        labels_in_block = y_all[block_id_all == b]
        block_label[b] = int(np.argmax(np.bincount(labels_in_block, minlength=2)))

    blocks_by_label = {0: [], 1: []}
    for b in unique_blocks:
        blocks_by_label[block_label[b]].append(b)

    train_b, val_b, calibT_b, calibCP_b, test_b = [], [], [], [], []
    warn_msgs = []

    for lab in (0, 1):
        blocks = np.array(sorted(blocks_by_label[lab]))
        n = len(blocks)
        if n < 5:
            # 类样本过少：整类进 train，并显式告警（原实现是静默 continue）
            train_b.extend(blocks.tolist())
            warn_msgs.append(f"[warn] label={lab} 仅 {n} 个 block，整类划入 train，"
                             f"该类 calibT/calibCP/test 为空。")
            continue

        perm = rng.permutation(blocks)
        n_calibT = max(1, int(round(n * calibt_frac)))
        n_calibCP = max(1, int(round(n * calibcp_frac)))
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))

        # 保证 train 至少留 1 个 block，且各类标定集至少 min_calib_per_class 个 block（若可得）
        def _shrink():
            nonlocal n_val, n_calibT, n_calibCP, n_test
            if n_val > 1:
                n_val -= 1
            elif n_calibT > 1:
                n_calibT -= 1
            elif n_calibCP > 1:
                n_calibCP -= 1
            elif n_test > 1:
                n_test -= 1

        while n_val + n_calibT + n_calibCP + n_test >= n:
            before = (n_val, n_calibT, n_calibCP, n_test)
            _shrink()
            if before == (n_val, n_calibT, n_calibCP, n_test):
                break

        if n_calibCP < min_calib_per_class:
            warn_msgs.append(
                f"[warn] label={lab} calibCP 仅 {n_calibCP} 个 block "
                f"(<{min_calib_per_class})，共形阈值方差会偏大。")

        a = 0
        val_b.extend(perm[a:a + n_val].tolist()); a += n_val
        calibT_b.extend(perm[a:a + n_calibT].tolist()); a += n_calibT
        calibCP_b.extend(perm[a:a + n_calibCP].tolist()); a += n_calibCP
        test_b.extend(perm[a:a + n_test].tolist()); a += n_test
        train_b.extend(perm[a:].tolist())

    for m in warn_msgs:
        print("   " + m)

    masks = {
        'train': np.isin(block_id_all, train_b),
        'val': np.isin(block_id_all, val_b),
        'calibT': np.isin(block_id_all, calibT_b),
        'calibCP': np.isin(block_id_all, calibCP_b),
        'test': np.isin(block_id_all, test_b),
    }
    blocks = {
        'train': sorted(train_b), 'val': sorted(val_b),
        'calibT': sorted(calibT_b), 'calibCP': sorted(calibCP_b),
        'test': sorted(test_b),
    }

    # ---- rev2 第 1.5 步：划分有效性硬检查（空类直接抛错）----
    if require_balanced:
        problems = []
        for name in ('calibCP', 'test', 'calibT'):
            m = masks[name]
            c0, c1 = int((y_all[m] == 0).sum()), int((y_all[m] == 1).sum())
            if min(c0, c1) == 0:
                problems.append(f"{name} 每类样本 {c0}/{c1}（存在空类）")
            elif min(c0, c1) < min_calib_per_class:
                problems.append(f"{name} 每类样本 {c0}/{c1}"
                                f"（<{min_calib_per_class}，共形阈值方差过大）")
        if problems:
            raise ValueError(
                "划分不可用：" + "；".join(problems) +
                "\n   → WBCIC 请检查该被试的 block 数量；block 太少时无法切 5 路，"
                "可考虑把 3 个 session × 5 block 合并为更粗的 block 或改用被试内 k 折。")
    return masks, blocks


def load_split_5way(split_npz_path, verbose=True):
    """返回 (blocks, source)，source ∈ {'5way', '4way-fallback'}。"""
    data = np.load(split_npz_path, allow_pickle=True)
    keys = set(data.files)
    if {'calibT_blocks', 'calibCP_blocks'}.issubset(keys):
        blocks = {
            'train': data['train_blocks'].tolist(),
            'val': data['val_blocks'].tolist(),
            'calibT': data['calibT_blocks'].tolist(),
            'calibCP': data['calibCP_blocks'].tolist(),
            'test': data['test_blocks'].tolist(),
        }
        source = '5way'
    else:
        calib = list(data['calib_blocks'].tolist())
        calibT, calibCP = calib[0::2], calib[1::2]
        if len(calibCP) == 0:
            calibT, calibCP = calib, calib
        blocks = {
            'train': data['train_blocks'].tolist(),
            'val': data['val_blocks'].tolist(),
            'calibT': calibT, 'calibCP': calibCP,
            'test': data['test_blocks'].tolist(),
        }
        source = '4way-fallback'
    if verbose:
        print(f"   [split] 来源={source} | " +
              " | ".join(f"{k}={len(v)}" for k, v in blocks.items()))
    return blocks, source


def split_blocks_to_masks(block_id_all, blocks):
    return {k: np.isin(block_id_all, v) for k, v in blocks.items()}


def check_split_balance(y_all, block_id_all, blocks, min_per_class=12,
                        names=('train', 'calibT', 'calibCP', 'test')):
    """按分区、按类统计试次数（不是"分区非空"，而是"每类非空且足够多"）。"""
    problems, table = [], {}
    for name in names:
        m = np.isin(block_id_all, blocks.get(name, []))
        c0, c1 = int((y_all[m] == 0).sum()), int((y_all[m] == 1).sum())
        table[name] = (int(m.sum()), c0, c1)
        if min(c0, c1) == 0:
            problems.append(f"{name} 每类样本 {c0}/{c1}（存在空类）")
        elif min(c0, c1) < min_per_class:
            problems.append(f"{name} 每类样本 {c0}/{c1}（<{min_per_class}）")
    return problems, table


def load_or_make_split_5way(split_npz_path, y_all, run_id_all, block_id_all,
                           min_per_class=12, verbose=True):
    """
    rev2 第 1.5 步：优先复用教师产物，但先做**每类**校验；不可用则当场重建。

    WBCIC 的划分基本单元就是 block_id_all（run_all 本身即 ses*100+block），
    因此这里直接接收 block_id_all，不再重新分配。
    """
    blocks, source = load_split_5way(split_npz_path, verbose=verbose)
    problems, table = check_split_balance(y_all, block_id_all, blocks,
                                          min_per_class=min_per_class)
    info = {'source': source, 'regenerated': False, 'problems': problems, 'table': table}
    if not problems:
        return split_blocks_to_masks(block_id_all, blocks), blocks, info

    if verbose:
        print(f"   [split] ⚠️ 旧划分不可用：{'; '.join(problems)}")
        print("   [split] → 用当前 block 方案重建 5 路划分")
    new_masks, new_blocks = block_level_split_5way(
        y_all, block_id_all, val_frac=0.15, calibt_frac=0.10,
        calibcp_frac=0.10, test_frac=0.10, seed=42,
        min_calib_per_class=min_per_class, require_balanced=True)
    _, new_table = check_split_balance(y_all, block_id_all, new_blocks,
                                       min_per_class=min_per_class)
    info.update({'regenerated': True, 'new_table': new_table})
    if verbose:
        for k, v in new_table.items():
            print(f"   [split][重建] {k:8s}: {v[0]:4d} trial | 类 {v[1]:3d}/{v[2]:3d}")
    return new_masks, new_blocks, info


# 兼容旧调用点
def load_split_4way_from_teacher(split_npz_path):
    data = np.load(split_npz_path, allow_pickle=True)
    return (data['train_blocks'].tolist(),
            data['val_blocks'].tolist(),
            data['calib_blocks'].tolist(),
            data['test_blocks'].tolist())


# ---------------------------------------------------------------------------
# 欧氏对齐 / 黎曼几何
# ---------------------------------------------------------------------------

def compute_reference_covariance(X_list_or_array, reg_scale=1e-3):
    if isinstance(X_list_or_array, list):
        X = np.concatenate(X_list_or_array, axis=0)
    else:
        X = X_list_or_array
    n_trials, n_chans, n_time = X.shape
    X_centered = X - X.mean(axis=-1, keepdims=True)
    covs = np.matmul(X_centered, X_centered.transpose(0, 2, 1)) / (n_time - 1)
    total_cov = np.mean(covs, axis=0)
    reg = reg_scale * np.trace(total_cov) / n_chans
    total_cov_reg = total_cov + reg * np.eye(n_chans)
    return _safe_inv(sqrtm(total_cov_reg).real)


def apply_alignment(X, R_inv_sqrt):
    X_centered = X - X.mean(axis=-1, keepdims=True)
    return np.einsum('ij, kjl -> kil', R_inv_sqrt, X_centered)


def compute_covariances(X, reg_scale=1e-4):
    N, C, T = X.shape
    X_c = X - X.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', X_c, X_c) / (T - 1)
    trace = np.trace(covs, axis1=1, axis2=2) / C
    covs = covs + (reg_scale * trace)[:, None, None] * np.eye(C)[None, :, :]
    return covs


def compute_riemann_mean(covs, max_iter=10, tol=1e-5, reg=1e-6, max_samples=100, seed=0):
    covs = np.asarray(covs, dtype=np.float64)
    if len(covs) > max_samples:
        idx = np.random.RandomState(seed).choice(len(covs), max_samples, replace=False)
        covs = covs[idx]
    n = len(covs)
    C = np.mean(covs, axis=0) + reg * np.eye(covs.shape[1])
    for _ in range(max_iter):
        try:
            C_sqrt = sqrtm(C).real
            C_inv_sqrt = _safe_inv(C_sqrt)
        except Exception:
            break
        S_sum = np.zeros_like(C)
        for c in covs:
            M = C_inv_sqrt @ c @ C_inv_sqrt
            M = (M + M.T) / 2.0
            evals, evecs = np.linalg.eigh(M)
            evals = np.clip(evals, 1e-8, None)
            S_sum += evecs @ np.diag(np.log(evals)) @ evecs.T
        S_mean = S_sum / n
        S_mean = (S_mean + S_mean.T) / 2.0
        evals, evecs = np.linalg.eigh(S_mean)
        evals = np.clip(evals, -20.0, 20.0)
        exp_S = evecs @ np.diag(np.exp(evals)) @ evecs.T
        C_new = C_sqrt @ exp_S @ C_sqrt
        C_new = (C_new + C_new.T) / 2.0
        if not np.all(np.isfinite(C_new)):
            break
        if np.linalg.norm(C_new - C) < tol:
            C = C_new
            break
        C = C_new
    return (C + C.T) / 2.0 + reg * np.eye(C.shape[0])


def matrix_log_euclidean(cov, eps=1e-6):
    """对称正定矩阵的对数映射，强制对称化以消除舍入误差导致的反传 NaN。"""
    cov = (cov + cov.transpose(-2, -1)) / 2.0
    evals, evecs = torch.linalg.eigh(cov)
    log_evals = torch.log(torch.clamp(evals, min=eps))
    log_cov = torch.matmul(torch.matmul(evecs, torch.diag_embed(log_evals)),
                           evecs.transpose(-2, -1))
    return (log_cov + log_cov.transpose(-2, -1)) / 2.0


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


# ---------------------------------------------------------------------------
# 温度标定
# ---------------------------------------------------------------------------

class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits):
        return logits / self.temperature.clamp(min=0.05)

    def _extract_logits(self, out):
        if isinstance(out, dict):
            return out['logits']
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def fit(self, calib_loader, device, max_iter=100, lr=0.01):
        self.model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in calib_loader:
                if len(batch) == 2:
                    x, y = batch
                    logits = self._extract_logits(self.model(x.to(device)))
                elif len(batch) == 3:
                    _, student_x, y = batch
                    logits = self._extract_logits(self.model(student_x.to(device)))
                else:
                    continue
                all_logits.append(logits.cpu())
                all_labels.append(y.cpu())
        if len(all_logits) == 0:
            print("   [warn] calibT 为空，温度保持默认 1.5")
            return float(self.temperature.clamp(min=0.05).item())
        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)

        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def eval_step():
            optimizer.zero_grad()
            loss = criterion(all_logits / self.temperature.clamp(min=0.05), all_labels)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        return float(self.temperature.clamp(min=0.05).item())

    def save(self, path):
        np.savez(path, temperature=np.array([self.temperature.clamp(min=0.05).item()]))


def compute_calibration_metrics(logits, labels, n_bins=15, temperature=1.0):
    logits = logits.float()
    labels = labels.long()
    T = max(float(temperature), 0.05)
    scaled_logits = logits / T
    probs = F.softmax(scaled_logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(labels).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.tensor(0.0)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:      # rev2: 左闭右开 + 最后一箱含 1.0（原实现漏掉 conf==1.0）
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences >= lo) & (confidences < hi)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin > 0:
            ece += prop_in_bin * (confidences[in_bin].mean() - correct[in_bin].mean()).abs()

    nll = F.nll_loss(F.log_softmax(scaled_logits, dim=1), labels)
    brier = ((probs - F.one_hot(labels, num_classes=probs.shape[1]).float()) ** 2).sum(dim=1).mean()
    return {'ECE': ece.item(), 'NLL': nll.item(), 'Brier': brier.item()}


# ---------------------------------------------------------------------------
# 拒判器
# ---------------------------------------------------------------------------

class DeploymentConformalPredictor:
    """[旧实现，保留仅供对照] set_size != 1 判据 + 逐类阈值。"""

    def __init__(self, alpha=0.10, n_classes=2):
        self.alpha = alpha
        self.n_classes = n_classes
        self.thresholds = {c: 1.0 for c in range(n_classes)}

    def fit(self, s_logits, labels, temperature=1.0):
        T = max(temperature, 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1)
        labels = labels.long()
        scores = 1.0 - probs[torch.arange(len(labels)), labels]
        for c in range(self.n_classes):
            mask = (labels == c)
            n_c = int(mask.sum())
            if n_c == 0:
                self.thresholds[c] = 1.0
                continue
            q_level = min(np.ceil((n_c + 1) * (1 - self.alpha)) / n_c, 1.0)
            self.thresholds[c] = float(torch.quantile(scores[mask], q_level))

    def predict(self, s_logits, temperature=1.0):
        T = max(temperature, 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1)
        scores = 1.0 - probs
        in_set = torch.zeros_like(scores, dtype=torch.bool)
        for c in range(self.n_classes):
            in_set[:, c] = scores[:, c] <= self.thresholds.get(c, 1.0)
        set_sizes = in_set.sum(dim=1)
        preds = torch.argmax(s_logits, dim=1)
        abstain = (set_sizes != 1)
        return preds, abstain, set_sizes


class MondrianConformalRejector:
    """
    rev2 拒判器：类条件 (Mondrian) 共形 p 值 + 目标风险反解阈值。

    标定（给定温度 T、标定集 (x_i, y_i)）：
        s_i = 1 - softmax(z_i / T)[y_i]                 # 真实类非符合度
        D_c = {s_i : y_i = c}                           # 类条件标定集
    测试：
        p_c(x) = ( #{s in D_c : s >= s_c(x)} + 1 ) / (|D_c| + 1)   # 类条件 p 值
        y_hat  = argmax_c p_c(x)
        C(x)   = 1 - p_{y_hat}(x)                       # 连续不可接受度，用于 AURC/Risk@Cov
        拒判    <=>  C(x) > tau

    tau 的确定方式：
        - mode='coverage' : 取标定集上使接收率 = 1-alpha 的分位数（经典 split-conformal）
        - mode='risk'     : 取标定集上使"接收子集选择误差" <= alpha_risk 的最小 tau
                            （风险目标，直接对应拒判语义，通常比 coverage 模式更稳）
    注意：p 值本身只依赖类条件标定集，与阈值 tau 的选择解耦，因此
          "覆盖率标称 90% 实测 39%" 这类错配会被直接暴露出来（见 report()）。
    """

    def __init__(self, alpha=0.10, n_classes=2, mode='coverage',
                 risk_target=None, min_class_samples=8,
                 shrink_lambda=0.5, prior_n0=40.0):
        self.alpha = alpha
        self.n_classes = n_classes
        self.mode = mode
        self.risk_target = alpha if risk_target is None else risk_target
        self.min_class_samples = min_class_samples
        # rev2 第 2 步：小标定集鲁棒化。τ_c = (1−η_c)·q_pooled + η_c·q_c，
        # η_c = n_c/(n_c+n₀)。WBCIC 每类 calibCP 约 80 trial（gap 仅 0.063），
        # 收缩在此几乎不改变结果；OpenBMI 每类约 30 trial 时显著降低方差。
        self.shrink_lambda = float(shrink_lambda)
        self.prior_n0 = float(prior_n0)
        self.calib_scores = {c: np.array([], dtype=np.float64) for c in range(n_classes)}
        self.per_class_quantile = {}
        self.pooled_quantile = 1.0
        self.tau = 1.0
        self.pooled_scores = np.array([], dtype=np.float64)
        self.use_pooled = False
        self.diag = {}

    # ---- 标定 -------------------------------------------------------------
    def fit(self, s_logits, labels, temperature=1.0):
        T = max(float(temperature), 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1).numpy()
        labels = labels.numpy().astype(np.int64)
        n = len(labels)
        cal_scores = 1.0 - probs[np.arange(n), labels]
        self.pooled_scores = np.sort(cal_scores)
        self._class_scores = {c: np.sort(cal_scores[labels == c]) for c in range(self.n_classes)}

        counts = {c: int((labels == c).sum()) for c in range(self.n_classes)}
        self.diag.update({'class_counts': counts,
                          'min_class_n': int(min(counts.values())) if counts else 0,
                          'n_pooled': n, 'n_calib_used': n})

        q_pool = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.pooled_quantile = float(np.quantile(self.pooled_scores, q_pool)) if n else 1.0
        etas, qcs = [], []
        for c in range(self.n_classes):
            nc = counts.get(c, 0)
            if nc == 0:
                qcs.append(self.pooled_quantile)
                etas.append(0.0)
                continue
            nc_eff = nc + self.prior_n0
            q_level = min(np.ceil((nc_eff + 1) * (1.0 - self.alpha)) / nc_eff, 1.0)
            qcs.append(float(np.quantile(self._class_scores[c], q_level)))
            eta_raw = nc / (nc + self.prior_n0)
            etas.append(float((1.0 - self.shrink_lambda) + self.shrink_lambda * eta_raw))
        self.per_class_quantile = {c: qcs[c] for c in range(self.n_classes)}
        self.diag['shrink_eta'] = etas
        self.diag['pooled_quantile'] = self.pooled_quantile

        def _to_C(sc):
            return (sc - self.pooled_quantile) / (1.0 - self.pooled_quantile + 1e-8)

        if self.mode == 'risk':
            C_cal = np.clip(_to_C(cal_scores), 0.0, None)
            order = np.argsort(C_cal)
            correct = (probs.argmax(axis=1)[order] == labels[order]).astype(np.float64)
            self.tau, best_risk, best_cov = 1.0, 1.0, 0.0
            for k in range(1, n + 1):
                risk = 1.0 - correct[:k].mean()
                if risk <= self.risk_target:
                    self.tau = float(C_cal[order[k - 1]])
                    best_risk, best_cov = float(risk), float(k / n)
            self.diag['calib_risk'], self.diag['calib_cov'] = best_risk, best_cov
        else:
            self._etas = etas
            self._taus = {c: (1.0 - etas[c]) * self.pooled_quantile + etas[c] * qcs[c]
                          for c in range(self.n_classes)}
            self.tau = float(np.mean([self._taus[c] for c in range(self.n_classes)]))
            C_cal, pred_cal = self._score_matrix(s_logits, temperature, labels)
            keep = C_cal <= 0.0
            self.diag['calib_cov'] = float(keep.mean())
            self.diag['calib_risk'] = (float(1.0 - (pred_cal[keep] == labels[keep]).mean())
                                       if keep.any() else 1.0)
        self.diag['calib_cov_at_tau'] = float((_to_C(cal_scores) <= self.tau).mean())
        return self

    def _threshold_for(self, c):
        """类 c 的收缩阈值：τ_c = (1−η)·q_pooled + η·q_c。"""
        if hasattr(self, '_taus'):
            return self._taus[c]
        eta = getattr(self, '_etas', None)
        eta_c = eta[c] if eta is not None else 0.0
        q_c = self.per_class_quantile.get(c, self.pooled_quantile)
        return (1.0 - eta_c) * self.pooled_quantile + eta_c * q_c

    def _score_matrix(self, s_logits, temperature, labels=None):
        """
        返回 (C, preds)。
          preds = argmax_c logit_c（与 argmax 基线一致）
          C     = 归一化非符合度，用**收缩后的类条件阈值**：C ≤ 0 接收，C > 0 拒判
        """
        T = max(float(temperature), 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1).numpy()
        preds = probs.argmax(axis=1)
        n = len(preds)
        s_pred = 1.0 - probs[np.arange(n), preds]
        tau_c = np.array([self._threshold_for(int(c)) for c in preds])
        width = np.maximum(1.0 - tau_c, 1e-8)
        return (s_pred - tau_c) / width, preds

    # ---- 推理 -------------------------------------------------------------
    def predict(self, s_logits, temperature=1.0):
        C, preds = self._score_matrix(s_logits, temperature, labels=None)
        abstain = C > 0.0
        return preds, abstain, C

    def report(self):
        d = dict(self.diag)
        d.update({'tau': self.tau, 'mode': self.mode, 'use_pooled': self.use_pooled})
        for c in range(self.n_classes):
            d[f'tau_c{c}'] = round(self._threshold_for(c), 5)
        return d


# ---------------------------------------------------------------------------
# 风险–覆盖 / AURC（rev2：与拒判器同源，基于连续不可接受度 C）
# ---------------------------------------------------------------------------

def compute_risk_coverage_curve(scores, preds, labels):
    """scores = 不可接受度 C（越小越可信）。返回 (coverage, risk) 两条曲线。"""
    scores = np.asarray(scores, dtype=np.float64)
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    order = np.argsort(scores)                      # 最可信在前
    correct = (preds[order] == labels[order]).astype(np.float64)
    n = len(order)
    cov = np.arange(1, n + 1) / n
    risk = 1.0 - np.cumsum(correct) / np.arange(1, n + 1)
    return cov, risk


def compute_aurc_from_score(scores, preds, labels):
    cov, risk = compute_risk_coverage_curve(scores, preds, labels)
    aurc = float(np.mean(risk))
    correct = (preds == labels).astype(np.float64)
    oracle = np.sort(correct)[::-1]
    oracle_risk = 1.0 - np.cumsum(oracle) / np.arange(1, len(oracle) + 1)
    e_aurc = aurc - float(np.mean(oracle_risk))
    return aurc, e_aurc


def compute_risk_at_cov(scores, preds, labels, target_cov=0.8):
    cov, risk = compute_risk_coverage_curve(scores, preds, labels)
    idx = int(np.clip(np.searchsorted(cov, target_cov - 1e-9), 0, len(cov) - 1))
    return float(risk[idx])


# ---------------------------------------------------------------------------
# 第 0 步诊断统计
# ---------------------------------------------------------------------------

def matrix_eigen_summary(log_cov, topk=6):
    """返回 LEM 矩阵的奇异值谱（用于暴露 rank-2 瓶颈）。log_cov: [B, C, C] tensor。"""
    with torch.no_grad():
        x = log_cov.detach().float()
        x = x - x.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(x.reshape(x.shape[0], -1))
        sv = sv / (sv.sum() + 1e-12)
        return sv[:topk].cpu().numpy()


class KDAudit:
    """
    蒸馏分量审计器。记录：
      - margin 硬门控的归零比例与总和（验证"KD 整体空转"假设）
      - T_i 分布（原 CRLD 动态温度）
      - 四项蒸馏损失被真实计算的次数与均值
      - LEM 秩谱 / 特征余弦
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.n_minibatch = 0
        self.w_zero_frac = 0.0
        self.w_mean = 0.0
        self.w_sum_over_bs = 0.0
        self.gate_skipped = 0
        self.T_mean = 0.0
        self.T_min = 1e9
        self.T_max = -1e9
        self.ce = 0.0
        self.losses = {'logit': 0.0, 'riemann': 0.0, 'feat': 0.0, 'attn': 0.0}
        self.loss_nonzero = {'logit': 0, 'riemann': 0, 'feat': 0, 'attn': 0}
        self.lem_eig = None
        self.teacher_eig = None
        self.cos_mean = 0.0
        self.t_acc = 0.0
        self.s_acc = 0.0
        self.overlap = 0.0
        self.both_correct = 0.0
        self.only_teacher = 0.0
        self.only_student = 0.0

    @torch.no_grad()
    def update(self, s_out, labels, t_out, loss_dict=None):
        self.n_minibatch += 1
        t_logits, s_logits = t_out['logits'], s_out['logits']
        t_probs = F.softmax(t_logits, dim=1)
        s_probs = F.softmax(s_logits, dim=1)
        b = torch.arange(labels.size(0), device=labels.device)
        pt = t_probs[b, labels]
        ps = s_probs[b, labels]
        t_pred = t_probs.argmax(dim=1)
        s_pred = s_probs.argmax(dim=1)

        margin = torch.clamp(pt - ps, min=0.0)
        w = (t_pred == labels).float() * margin
        self.w_zero_frac += float((w <= 1e-8).float().mean())
        self.w_mean += float(w.mean())
        self.w_sum_over_bs += float(w.sum() / max(labels.size(0), 1))
        if float(w.sum()) <= 1e-6:
            self.gate_skipped += 1

        ent = -(t_probs * torch.log(t_probs + 1e-8)).sum(dim=1)
        Ti = 2.0 * (1.0 + ent)
        self.T_mean += float(Ti.mean())
        self.T_min = min(self.T_min, float(Ti.min()))
        self.T_max = max(self.T_max, float(Ti.max()))

        tc = (t_pred == labels).float()
        sc = (s_pred == labels).float()
        self.t_acc += float(tc.mean())
        self.s_acc += float(sc.mean())
        self.both_correct += float((tc * sc).mean())
        self.only_teacher += float((tc * (1 - sc)).mean())
        self.only_student += float(((1 - tc) * sc).mean())
        self.overlap += float((t_pred == s_pred).float().mean())

        if loss_dict:
            self.ce += float(loss_dict.get('ce', 0.0))
            for k in self.losses:
                v = float(loss_dict.get(k, 0.0))
                self.losses[k] += v
                if v > 0:
                    self.loss_nonzero[k] += 1

        s_cov = s_out.get('s_log_cov')
        t_cov = t_out.get('motor_log_cov')
        if s_cov is not None and t_cov is not None and s_cov.shape == t_cov.shape:
            if self.lem_eig is None:
                self.lem_eig = matrix_eigen_summary(s_cov)
                self.teacher_eig = matrix_eigen_summary(t_cov)
            self.cos_mean += float(F.cosine_similarity(
                s_out['features_eeg'], t_out['eeg_feature_map'], dim=1).mean())

    def summary(self):
        n = max(self.n_minibatch, 1)
        return {
            'n_minibatch': n,
            'w_zero_frac': self.w_zero_frac / n,
            'w_mean': self.w_mean / n,
            'w_sum_over_bs': self.w_sum_over_bs / n,
            'gate_skipped_frac': self.gate_skipped / n,
            'T_mean': self.T_mean / n,
            'T_range': (self.T_min, self.T_max),
            'ce': self.ce / n,
            'loss_mean': {k: v / n for k, v in self.losses.items()},
            'loss_nonzero_frac': {k: self.loss_nonzero[k] / n for k in self.losses},
            'student_lem_spectrum': None if self.lem_eig is None else self.lem_eig,
            'teacher_lem_spectrum': None if self.teacher_eig is None else self.teacher_eig,
            'feat_cosine': self.cos_mean / n,
            'teacher_acc': self.t_acc / n,
            'student_acc': self.s_acc / n,
            'both_correct': self.both_correct / n,
            'only_teacher_correct': self.only_teacher / n,
            'only_student_correct': self.only_student / n,
            'pred_overlap': self.overlap / n,
        }


def format_audit(summary):
    L = summary['loss_mean']
    Z = summary['loss_nonzero_frac']
    lines = [
        f"    [KD 审计] minibatch={summary['n_minibatch']}",
        f"      硬门控: w=0 比例={summary['w_zero_frac']*100:.1f}%  mean(w)={summary['w_mean']:.4f}  "
        f"sum(w)/B={summary['w_sum_over_bs']:.4f}  整体跳过比例={summary['gate_skipped_frac']*100:.1f}%",
        f"      CRLD T_i: mean={summary['T_mean']:.3f}  range=({summary['T_range'][0]:.3f}, {summary['T_range'][1]:.3f})",
        f"      CE={summary['ce']:.4f} | logitKD={L['logit']:.4f}({Z['logit']*100:.0f}%) "
        f"riemann={L['riemann']:.4f}({Z['riemann']*100:.0f}%) "
        f"feat={L['feat']:.4f}({Z['feat']*100:.0f}%) attn={L['attn']:.4f}({Z['attn']*100:.0f}%)",
        f"      教师/学生训练准确率={summary['teacher_acc']*100:.1f}%/{summary['student_acc']*100:.1f}% | "
        f"预测一致率={summary['pred_overlap']*100:.1f}% | 仅教师对={summary['only_teacher_correct']*100:.1f}% "
        f"仅学生对={summary['only_student_correct']*100:.1f}%",
        f"      特征余弦相似度={summary['feat_cosine']:.4f}",
    ]
    if summary['student_lem_spectrum'] is not None:
        s = summary['student_lem_spectrum']
        t = summary['teacher_lem_spectrum']
        lines.append(f"      学生 LEM 谱(前{len(s)}): " + ", ".join(f"{v:.3f}" for v in s))
        lines.append(f"      教师 LEM 谱(前{len(t)}): " + ", ".join(f"{v:.3f}" for v in t))
    return "\n".join(lines)


# ===========================================================================
# rev2 第 2 步 · 创新点 A：CRMA-LEM（跨空间流形对齐，共享主子空间 + LEM 投影）
# ===========================================================================
class SubspacePrincipalDirections(nn.Module):
    """
    共享主子空间投影器 —— CRMA 的核心。

    原 RVRD 用 `W ∈ R^{6×2}` 升维后做 6×6 LEM，但 `Σ_rec = W Σ_x Wᵀ` 的秩恒 ≤ 2
    （实测 eff_rank = 2.00 / 1.95 / 2.00），教师侧 6 导联满秩 → LEM 距离里存在
    结构上不可达的常数（OpenBMI 实测 lem_dist ≈ 16.5）。

    本类把教师电机流形投影到它自己的 top-k 主子空间，学生侧在同一 k 维子空间比较，
    使 LEM 距离可达，并使学生/虚拟/教师三条通道数**完全解耦**。
    """

    def __init__(self, motor_indices, n_motor=None, subspace_dim=2,
                 min_eig=0.05, joint_reg=1e-3):
        super().__init__()
        self.motor_indices = list(motor_indices)
        self.n_motor = int(n_motor if n_motor is not None else len(self.motor_indices))
        assert self.n_motor == len(self.motor_indices), \
            f"n_motor({self.n_motor}) 与 motor_indices({len(self.motor_indices)}) 不一致"
        self.subspace_dim = int(subspace_dim)
        assert 1 <= self.subspace_dim <= self.n_motor
        self.min_eig = float(min_eig)
        self.joint_reg = float(joint_reg)
        self._spectrum = None
        self.register_buffer('basis',
                             torch.eye(self.n_motor)[:, :self.subspace_dim].contiguous())
        self.register_buffer('motor_index_tensor',
                             torch.as_tensor(self.motor_indices, dtype=torch.long))

    @torch.no_grad()
    def fit(self, log_cov_full, max_batches=8):
        d = self.n_motor
        idx = self.motor_index_tensor.to(log_cov_full.device)
        N = log_cov_full.shape[0]
        step = max(1, N // max(1, max_batches))
        acc = torch.zeros(d * d, d * d, dtype=torch.float64)
        for b in range(0, N, step):
            blk = log_cov_full[b:b + step].double()
            Y = blk[:, idx][:, :, idx]
            Y = 0.5 * (Y + Y.transpose(-2, -1))
            Y = Y - Y.mean(dim=0, keepdim=True)
            Yf = Y.reshape(Y.shape[0], -1)
            acc += Yf.transpose(0, 1) @ Yf
        evals, evecs = torch.linalg.eigh(acc)
        basis = evecs[:, -self.subspace_dim:].flip(-1)
        basis = basis / (basis.norm(dim=0, keepdim=True) + 1e-12)
        self.basis.copy_(basis.float())
        self._spectrum = (evals.flip(-1)[:min(8, d * d)] /
                          (evals.sum() + 1e-12)).cpu().numpy()
        return self

    def spectrum_report(self):
        if self._spectrum is None:
            return "未拟合"
        return ", ".join(f"{v:.4f}" for v in self._spectrum)

    def project(self, log_cov_full):
        idx = self.motor_index_tensor.to(log_cov_full.device)
        L_motor = log_cov_full[:, idx][:, :, idx]
        C_motor = torch.matrix_exp(0.5 * (L_motor + L_motor.transpose(-2, -1)))
        basis = self.basis.to(device=C_motor.device, dtype=C_motor.dtype)
        T = torch.matmul(torch.matmul(basis.transpose(0, 1), C_motor), basis)
        T = 0.5 * (T + T.transpose(-2, -1))
        return T + self.joint_reg * torch.eye(
            self.subspace_dim, device=T.device, dtype=T.dtype).unsqueeze(0)

    @torch.no_grad()
    def principal_angles(self, log_cov_full, topk=3):
        idx = self.motor_index_tensor.to(log_cov_full.device)
        L = log_cov_full[:, idx][:, :, idx]
        C = torch.matrix_exp(0.5 * (L + L.transpose(-2, -1))).mean(dim=0)
        _, evecs = torch.linalg.eigh(C.double())
        V = evecs[:, -topk:].flip(-1)
        sv = torch.linalg.svdvals(V.transpose(0, 1) @ self.basis.to(torch.float64))
        return sv[:topk].cpu().numpy()


def log_euclidean_subspace_distance(S, T, min_eig=0.05):
    """共享子空间内的 LEM 距离：‖log S − log T‖_F + |logdet S − logdet T|。"""
    k = S.shape[-1]
    eye = torch.eye(k, device=S.device, dtype=S.dtype).unsqueeze(0)
    S = 0.5 * (S + S.transpose(-2, -1)) + min_eig * eye
    T = 0.5 * (T + T.transpose(-2, -1)) + min_eig * eye
    fro = torch.norm(matrix_log_euclidean(S, eps=min_eig) -
                     matrix_log_euclidean(T, eps=min_eig), p='fro', dim=(-2, -1))
    return fro + (torch.logdet(S) - torch.logdet(T)).abs()


# ===========================================================================
# rev2 第 2 步 · 创新点 B：RSD（可靠性筛选蒸馏）
# ===========================================================================
class ReliabilitySelectiveDistillLoss(nn.Module):
    """
    RSD + CRMA-LEM + 几何插值温度（详见 OpenBMI 双通道版文档）。

    w_i = [(1−β)+β·Σw/(B·w̄)] · σ((rel_i−τ_conf)/s) · exp(−γ|gap_i−gap*|)
    T_eff = exp((1−u)·lnT_max + u·lnT_min),  u = H(p_t)/ln2
    消融：use_rsd / use_crld / use_crma。
    """

    def __init__(self, projector=None, use_rsd=True, use_crld=True, use_crma=True,
                 alpha_ce=0.5, alpha_logit=0.3, alpha_riemann=0.15,
                 alpha_feat=0.05, alpha_attn=0.05,
                 base_T=2.0, T_min=1.0, T_max=4.0,
                 base_weight=0.2, tau_conf=0.7, conf_scale=0.1,
                 gamma=4.0, gap_star=0.2, min_eig=0.05):
        super().__init__()
        self.projector = projector
        self.use_rsd, self.use_crld, self.use_crma = use_rsd, use_crld, use_crma
        self.alpha_ce, self.alpha_logit = alpha_ce, alpha_logit
        self.alpha_riemann, self.alpha_feat, self.alpha_attn = (
            alpha_riemann, alpha_feat, alpha_attn)
        self.base_T, self.T_min, self.T_max = base_T, T_min, T_max
        self.base_weight, self.tau_conf, self.conf_scale = base_weight, tau_conf, conf_scale
        self.gamma, self.gap_star, self.min_eig = gamma, gap_star, min_eig
        self.ce = nn.CrossEntropyLoss()
        self.last_loss_dict = {}
        self.last_stats = {}

    @staticmethod
    def rsd_weight(p_t_y, p_s_y, rel, tau_conf=0.7, conf_scale=0.1,
                   gamma=4.0, gap_star=0.2, base_weight=0.2):
        gate_conf = torch.sigmoid((rel - tau_conf) / max(conf_scale, 1e-6))
        gap = p_t_y - p_s_y
        gate_gap = torch.exp(-gamma * (gap - gap_star).abs())
        soft = gate_conf * gate_gap
        mean_soft = soft.mean().clamp(min=1e-6)
        return soft * ((1.0 - base_weight) + base_weight * soft / mean_soft)

    def effective_temperature(self, t_probs):
        if not self.use_crld:
            return torch.full((t_probs.shape[0], 1), self.base_T,
                              device=t_probs.device, dtype=t_probs.dtype)
        u = (-(t_probs * torch.log(t_probs + 1e-8)).sum(dim=1) /
             float(np.log(2.0))).clamp(0.0, 1.0)
        log_T = (1.0 - u) * float(np.log(self.T_max)) + u * float(np.log(self.T_min))
        return torch.exp(log_T).unsqueeze(1).clamp(min=0.2)

    def forward(self, s_out, labels, t_out):
        s_logits, s_feat = s_out['logits'], s_out['features_eeg']
        s_log_cov, s_attn = s_out['s_log_cov'], s_out['attn']
        t_logits, t_feat = t_out['logits'], t_out['eeg_feature_map']
        t_attn = t_out['attn_weights']
        loss_ce = self.ce(s_logits, labels)

        with torch.no_grad():
            t_probs = F.softmax(t_logits, dim=1)
            s_probs = F.softmax(s_logits, dim=1)
            b = torch.arange(labels.size(0), device=labels.device)
            p_t_y, p_s_y = t_probs[b, labels], s_probs[b, labels]
            rel = torch.minimum(p_t_y, t_probs.max(dim=1).values)
            w = (self.rsd_weight(p_t_y, p_s_y, rel, self.tau_conf, self.conf_scale,
                                 self.gamma, self.gap_star, self.base_weight)
                 if self.use_rsd else torch.ones_like(p_t_y))
            T_eff = self.effective_temperature(t_probs)
            w_sum = w.sum().clamp(min=1e-6)

        kl_per = F.kl_div(F.log_softmax(s_logits / T_eff, dim=1),
                          F.softmax(t_logits / T_eff, dim=1),
                          reduction='none').sum(dim=1) * (T_eff ** 2).squeeze(1)
        loss_logit = (w * kl_per).sum() / w_sum

        loss_riemann = torch.tensor(0.0, device=s_logits.device)
        if s_log_cov is not None and self.alpha_riemann > 0:
            if self.use_crma and self.projector is not None and \
                    t_out.get('log_cov_full') is not None:
                T_proj = self.projector.project(t_out['log_cov_full'])
                S = torch.matrix_exp(0.5 * (s_log_cov + s_log_cov.transpose(-2, -1)))
                loss_riemann = (w * log_euclidean_subspace_distance(
                    S, T_proj, self.min_eig)).sum() / w_sum
            elif t_out.get('motor_log_cov') is not None and \
                    s_log_cov.shape == t_out['motor_log_cov'].shape:
                loss_riemann = (w * torch.norm(
                    s_log_cov - t_out['motor_log_cov'], p='fro', dim=(-2, -1))).sum() / w_sum

        shape_mismatch = (s_feat.shape[1] != t_feat.shape[1])
        loss_feat = (torch.tensor(0.0, device=s_logits.device) if shape_mismatch else
                     (w * (1.0 - F.cosine_similarity(s_feat, t_feat, dim=1))).sum() / w_sum)

        loss_attn = torch.tensor(0.0, device=s_logits.device)
        if s_attn is not None and t_attn is not None and self.alpha_attn > 0:
            t_dist = t_attn.mean(dim=1)
            t_dist = t_dist / (t_dist.sum(dim=-1, keepdim=True) + 1e-8)
            s_al = F.interpolate(s_attn.unsqueeze(1), size=t_dist.shape[1],
                                 mode='linear', align_corners=False).squeeze(1)
            s_al = s_al / (s_al.sum(dim=-1, keepdim=True) + 1e-8)
            loss_attn = (w * F.kl_div(torch.log(s_al + 1e-8), t_dist,
                                      reduction='none').sum(dim=1)).sum() / w_sum

        self.last_loss_dict = {
            'ce': float(loss_ce.detach()), 'logit': float(loss_logit.detach()),
            'riemann': float(loss_riemann.detach()), 'feat': float(loss_feat.detach()),
            'attn': float(loss_attn.detach())}
        with torch.no_grad():
            self.last_stats = {
                'w_mean': float(w.mean()),
                'w_zero_frac': float((w <= 1e-6).float().mean()),
                'w_cv': float(w.std() / (w.mean() + 1e-8)),
                'T_eff_mean': float(T_eff.mean()),
                'T_eff_min': float(T_eff.min()), 'T_eff_max': float(T_eff.max()),
                'rel_mean': float(rel.mean()),
                'rel_below_tau': float((rel < self.tau_conf).float().mean()),
                'feat_shape_mismatch': float(shape_mismatch)}

        return (self.alpha_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


def distill_signal_report(loss_module, prefix="    [RSD/CRMA]"):
    st = getattr(loss_module, 'last_stats', {}) or {}
    ld = getattr(loss_module, 'last_loss_dict', {}) or {}
    if not st:
        return f"{prefix} 尚无统计"
    lines = [
        f"{prefix} RSD 权重: mean={st['w_mean']:.4f} w=0 比例={st['w_zero_frac']*100:.1f}% "
        f"变异系数={st['w_cv']:.3f}",
        f"{prefix} 有效温度 T_eff: mean={st['T_eff_mean']:.3f} "
        f"range=({st['T_eff_min']:.3f},{st['T_eff_max']:.3f})",
        f"{prefix} 教师可靠度 rel: mean={st['rel_mean']:.4f} 低于 τ_conf="
        f"{getattr(loss_module, 'tau_conf', 0):.2f} 的比例={st['rel_below_tau']*100:.1f}%",
        f"{prefix} 损失: CE={ld.get('ce', 0):.4f} logit={ld.get('logit', 0):.4f} "
        f"LEM={ld.get('riemann', 0):.4f} feat={ld.get('feat', 0):.4f} "
        f"attn={ld.get('attn', 0):.4f}",
    ]
    if st.get('feat_shape_mismatch', 0) > 0:
        lines.append(f"{prefix} ⚠️ 学生/教师特征维度不一致 → 特征余弦项已自动关闭")
    return "\n".join(lines)
