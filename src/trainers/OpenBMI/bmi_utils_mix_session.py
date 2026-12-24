#!/usr/bin/env python3
"""
OpenBMI 数据加载、黎曼几何与数学自洽共形拒判工具类
方法论严格与 WBCIC-SHU 保持统一：
  - 4 路严格划分 train/val/calib/test (run 展开为子 block)
  - 8 导联感觉运动区 (FC3, FC4, C3, C4, CP3, CP4, Cz, CPz) 对数欧氏黎曼流形提取
  - 数值稳定的矩阵对数映射 (显式强制对称化，杜绝 NaN)
  - 纯净 DeploymentConformalPredictor：消除度量空间错配，无机械覆盖率保底
  - 真实排序与风险指标计算 (AURC, E-AURC, Risk@Cov)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import sqrtm, inv

OPENBMI_CHANNEL_NAMES_62 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'FC3', 'FC4',
    'C5', 'C1', 'C2', 'C6', 'CP3', 'CPz', 'CP4', 'P1', 'P2', 'POz', 'FT9', 'FT7',
    'FCz', 'FT8', 'FT10', 'TP7', 'TP8', 'PO7', 'PO3', 'PO4', 'PO8', 'Fpz', 'CPz',
    'Pz', 'AF3', 'AF4', 'AF7', 'AF8'
]

# 统一的感觉运动皮层 6 个核心导联拓扑 (向后兼容)
MOTOR_CHANNELS_6 = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4']

# 扩展的 8 个核心运动想象导联 (前/中/后三层 + 中线)
# FC3/FC4: 前运动区; C3/C4: 主运动区; CP3/CP4: 体感区; Cz/CPz: 中央与顶中线
MOTOR_CHANNELS_8 = ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4', 'Cz', 'CPz']


def get_channel_indices(channel_names, full_channel_list=OPENBMI_CHANNEL_NAMES_62):
    indices = []
    for name in channel_names:
        if name not in full_channel_list:
            raise ValueError(f"通道 '{name}' 不在列表中。")
        indices.append(full_channel_list.index(name))
    return indices


def load_subject_data(data_root, subj_id):
    subj_folder = f"S{int(subj_id):03d}"
    subj_path = os.path.join(data_root, subj_folder)
    if not os.path.exists(subj_path):
        return None, None, None
    X_all = np.load(os.path.join(subj_path, "X_all.npy"))
    y_all = np.load(os.path.join(subj_path, "y_all.npy"))
    run_id_all = np.load(os.path.join(subj_path, "run_id_all.npy"))
    return X_all, y_all, run_id_all


def map_labels_to_binary(y_all):
    assert set(np.unique(y_all)).issubset({0, 1}), f"标签异常: {np.unique(y_all)}"
    return y_all.astype(np.int64)


def expand_runs_to_blocks(run_id_all, trials_per_block=8):
    new_block_ids = np.zeros_like(run_id_all, dtype=np.int64)
    for rid in np.unique(run_id_all):
        mask = (run_id_all == rid)
        idx = np.where(mask)[0]
        local_ids = np.arange(len(idx)) // trials_per_block
        new_block_ids[idx] = int(rid) * 1000 + local_ids
    return new_block_ids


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


def load_split_4way_from_teacher(split_npz_path):
    data = np.load(split_npz_path, allow_pickle=True)
    return (data['train_blocks'].tolist(),
            data['val_blocks'].tolist(),
            data['calib_blocks'].tolist(),
            data['test_blocks'].tolist())


def compute_reference_covariance(X_list, reg_scale=1e-3):
    if isinstance(X_list, list):
        X = np.concatenate(X_list, axis=0)
    else:
        X = X_list
    n_trials, n_chans, n_time = X.shape
    X_centered = X - X.mean(axis=-1, keepdims=True)
    covs = np.matmul(X_centered, X_centered.transpose(0, 2, 1)) / (n_time - 1)
    total_cov = np.mean(covs, axis=0)
    reg = reg_scale * np.trace(total_cov) / n_chans
    total_cov_reg = total_cov + reg * np.eye(n_chans)
    return inv(sqrtm(total_cov_reg).real)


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


def compute_riemann_mean(covs, max_iter=10, tol=1e-5, reg=1e-6, max_samples=100):
    covs = np.asarray(covs, dtype=np.float64)
    assert covs.ndim == 3 and covs.shape[1] == covs.shape[2], \
        f"covs 必须是 [N, C, C]，当前形状 {covs.shape}"

    if len(covs) > max_samples:
        idx = np.random.RandomState(0).choice(len(covs), max_samples, replace=False)
        covs = covs[idx]

    n, C, _ = covs.shape
    C_cur = np.mean(covs, axis=0) + reg * np.eye(C)

    for _ in range(max_iter):
        try:
            C_sqrt = sqrtm(C_cur).real
            C_inv_sqrt = inv(C_sqrt)
        except Exception:
            break

        S_sum = np.zeros_like(C_cur)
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
        if np.linalg.norm(C_new - C_cur) < tol:
            C_cur = C_new
            break
        C_cur = C_new

    C_cur = (C_cur + C_cur.T) / 2.0 + reg * np.eye(C)
    return C_cur


def matrix_log_euclidean(cov, eps=1e-6):
    cov = (cov + cov.transpose(-2, -1)) / 2.0
    evals, evecs = torch.linalg.eigh(cov)
    log_evals = torch.log(torch.clamp(evals, min=eps))
    log_cov = torch.matmul(torch.matmul(evecs, torch.diag_embed(log_evals)), evecs.transpose(-2, -1))
    return (log_cov + log_cov.transpose(-2, -1)) / 2.0


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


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

    def fit(self, val_loader, device, max_iter=100, lr=0.01):
        self.model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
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
    scaled_logits = logits / max(temperature, 0.05)
    probs = F.softmax(scaled_logits, dim=1)
    confidences, predictions = probs.max(dim=1)
    correct = predictions.eq(labels).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.tensor(0.0)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin > 0:
            ece += prop_in_bin * (confidences[in_bin].mean() - correct[in_bin].mean()).abs()

    nll = F.nll_loss(F.log_softmax(scaled_logits, dim=1), labels)
    brier = ((probs - F.one_hot(labels, num_classes=probs.shape[1]).float()) ** 2).sum(dim=1).mean()
    return {'ECE': ece.item(), 'NLL': nll.item(), 'Brier': brier.item()}


class DeploymentConformalPredictor:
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


def compute_aurc_metrics(probs, preds, labels):
    confidences = probs.max(axis=1)
    sorted_idx = np.argsort(confidences)[::-1]
    correct = (preds[sorted_idx] == labels[sorted_idx]).astype(np.float64)
    risks = 1.0 - correct
    cum_risk = np.cumsum(risks) / np.arange(1, len(risks) + 1)
    aurc = float(np.mean(cum_risk))

    oracle_correct = np.sort(correct)[::-1]
    oracle_cum_risk = np.cumsum(1.0 - oracle_correct) / np.arange(1, len(oracle_correct) + 1)
    e_aurc = aurc - float(np.mean(oracle_cum_risk))
    return aurc, e_aurc


def compute_risk_at_cov(probs, preds, labels, target_cov=0.8):
    n = len(labels)
    n_accept = max(1, int(np.ceil(target_cov * n)))
    confidences = probs.max(axis=1)
    top_indices = np.argsort(confidences)[::-1][:n_accept]
    sel_acc = (preds[top_indices] == labels[top_indices]).mean()
    return float(1.0 - sel_acc)