#!/usr/bin/env python3
"""
OpenBMI 数据加载、黎曼几何与数学自洽共形拒判工具集  (rev2, 8 通道核心运动导联版)

与 OpenBMI 双通道版 rev2 使用同一套协议与同一套算法接口，差异仅在：
  STUDENT_CHANNELS_8 = ['FC3','FC4','C3','C4','CP3','CP4','Cz','CPz']（8 通道）
  N_VIRTUAL_CHANNELS = 8

⚠️ 原版严重缺陷：OpenBMI 双通道版与 8 通道版共用 OpenBMI_Teacher_new_backbone，
   且两者的 motor_indices 不同（6 vs 8 导联），教师权重与 split 互相覆盖，
   导致 LEM 语义错配（6×6 与 8×8 无法相减）。rev2 用独立目录彻底分离。
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # scipy >= 1.12 已移除 scipy.linalg.inv
    from scipy.linalg import inv as _sp_inv
except ImportError:  # pragma: no cover
    _sp_inv = np.linalg.inv
from scipy.linalg import sqrtm


def _safe_inv(m):
    m = (m + m.T) / 2.0
    return _sp_inv(m)


# 划分基本单元策略（rev2 第 1.5 步）：'class_chunks' / 'run' / 'class_global'
BLOCK_STRATEGY = 'class_chunks'
CHUNKS_PER_CLASS = 8


OPENBMI_CHANNEL_NAMES_62 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'FC3', 'FC4',
    'C5', 'C1', 'C2', 'C6', 'CP3', 'CPz', 'CP4', 'P1', 'P2', 'POz', 'FT9', 'FT7',
    'FCz', 'FT8', 'FT10', 'TP7', 'TP8', 'PO7', 'PO3', 'PO4', 'PO8', 'Fpz', 'CPz',
    'Pz', 'AF3', 'AF4', 'AF7', 'AF8'
]

# 6 导联拓扑（向后兼容 / 双通道版使用）
MOTOR_CHANNELS_6 = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4']
# 8 导联核心运动想象拓扑：前(FC3/FC4) 中(C3/C4) 后(CP3/CP4) + 中线(Cz/CPz)
MOTOR_CHANNELS_8 = ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4', 'Cz', 'CPz']

# 本套（8 通道）使用的学生导联与虚拟通道数
STUDENT_CHANNELS_8 = MOTOR_CHANNELS_8
# 兼容双通道版命名，便于共享诊断脚本
STUDENT_CHANNELS_2 = STUDENT_CHANNELS_8
N_VIRTUAL_CHANNELS = 8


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
    """[旧方案 · 保留兼容] 实测在 OpenBMI 上不可用（每被试仅 1~2 个 run）。"""
    return assign_blocks(run_id_all, None, strategy='run',
                         trials_per_block=trials_per_block)


def assign_blocks(run_id_all, y_all, strategy='class_chunks',
                  trials_per_block=8, chunks_per_class=8):
    """
    rev2 第 1.5 步：可配置 block 分配（划分的基本单元）。
    旧方案按 run 分组，OpenBMI 每被试只有 1~2 个 run → 只有 2~4 个 block，
    按类分层切 5 路后必然出现"某类在 calibCP/test 为空"。
    'class_chunks' 对每个 (run, 类) 组合按时间顺序切块，与 run 数无关，
    保证每类都有足够 block。
    """
    n = len(run_id_all)
    if strategy == 'run':
        out = np.zeros(n, dtype=np.int64)
        for rid in np.unique(run_id_all):
            idx = np.where(run_id_all == rid)[0]
            out[idx] = int(rid) * 1000 + (np.arange(len(idx)) // trials_per_block)
        return out

    if y_all is None:
        raise ValueError("strategy='class_chunks'/'class_global' 需要提供 y_all")

    out = np.full(n, -1, dtype=np.int64)
    counter = 0
    if strategy == 'class_global':
        for c in (0, 1):
            idx = np.where(y_all == c)[0]
            if len(idx) == 0:
                continue
            k = max(1, min(chunks_per_class, len(idx)))
            for bi, part in enumerate(np.array_split(idx, k)):
                out[part] = counter * 100 + bi
            counter += 1
    elif strategy == 'class_chunks':
        for rid in np.unique(run_id_all):
            for c in (0, 1):
                idx = np.where((run_id_all == rid) & (y_all == c))[0]
                if len(idx) == 0:
                    continue
                k = max(1, min(chunks_per_class, len(idx)))
                for bi, part in enumerate(np.array_split(idx, k)):
                    out[part] = counter * 100 + bi
                counter += 1
    else:
        raise ValueError(f"未知 strategy: {strategy!r}")

    left = np.where(out < 0)[0]
    for i, ix in enumerate(left):
        out[ix] = 900000 + i
    return out


def block_level_split_4way(y_all, block_id_all,
                           val_frac=0.15, calib_frac=0.10, test_frac=0.10, seed=42):
    """[旧实现，保留对照]"""
    rng = np.random.RandomState(seed)
    unique_blocks = np.unique(block_id_all)
    block_label = {b: int(np.argmax(np.bincount(y_all[block_id_all == b], minlength=2)))
                   for b in unique_blocks}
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

    return (np.isin(block_id_all, train_b), np.isin(block_id_all, val_b),
            np.isin(block_id_all, calib_b), np.isin(block_id_all, test_b),
            sorted(train_b), sorted(val_b), sorted(calib_b), sorted(test_b))


def block_level_split_5way(y_all, block_id_all,
                           val_frac=0.15, calibt_frac=0.10, calibcp_frac=0.10,
                           test_frac=0.10, seed=42, min_calib_per_class=12,
                           require_balanced=True):
    """
    按 block 分层切 5 路：train / val / calibT / calibCP / test。
    require_balanced=True 时，若 calibT/calibCP/test 出现空类或每类样本过少则直接报错
    （原实现只打印 [warn] 就继续，会在空类上照样算出共形阈值）。
    """
    rng = np.random.RandomState(seed)
    unique_blocks = np.unique(block_id_all)
    block_label = {b: int(np.argmax(np.bincount(y_all[block_id_all == b], minlength=2)))
                   for b in unique_blocks}
    blocks_by_label = {0: [], 1: []}
    for b in unique_blocks:
        blocks_by_label[block_label[b]].append(b)

    train_b, val_b, calibT_b, calibCP_b, test_b = [], [], [], [], []
    warn_msgs = []
    for lab in (0, 1):
        blocks = np.array(sorted(blocks_by_label[lab]))
        n = len(blocks)
        if n < 5:
            train_b.extend(blocks.tolist())
            warn_msgs.append(f"[warn] label={lab} 仅 {n} 个 block，整类划入 train。")
            continue
        perm = rng.permutation(blocks)
        n_calibT = max(1, int(round(n * calibt_frac)))
        n_calibCP = max(1, int(round(n * calibcp_frac)))
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))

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
            warn_msgs.append(f"[warn] label={lab} calibCP 仅 {n_calibCP} 个 block "
                             f"(<{min_calib_per_class})，共形阈值方差会偏大。")
        a = 0
        val_b.extend(perm[a:a + n_val].tolist()); a += n_val
        calibT_b.extend(perm[a:a + n_calibT].tolist()); a += n_calibT
        calibCP_b.extend(perm[a:a + n_calibCP].tolist()); a += n_calibCP
        test_b.extend(perm[a:a + n_test].tolist()); a += n_test
        train_b.extend(perm[a:].tolist())

    for msg in warn_msgs:
        print("   " + msg)

    masks = {'train': np.isin(block_id_all, train_b), 'val': np.isin(block_id_all, val_b),
             'calibT': np.isin(block_id_all, calibT_b),
             'calibCP': np.isin(block_id_all, calibCP_b),
             'test': np.isin(block_id_all, test_b)}
    blocks = {'train': sorted(train_b), 'val': sorted(val_b), 'calibT': sorted(calibT_b),
              'calibCP': sorted(calibCP_b), 'test': sorted(test_b)}

    # ---- rev2 第 1.5 步：划分有效性硬检查 ----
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
                "\n   → 请改用类内连续分块：assign_blocks(run_id, y, "
                "strategy='class_chunks', chunks_per_class=8)\n"
                "   → 或先运行 check_split_health.py 判断该数据集适合哪种 block 方案。")
    return masks, blocks


def load_split_5way(split_npz_path, verbose=True):
    """返回 (blocks, source)，source ∈ {'5way', '4way-fallback'}。"""
    data = np.load(split_npz_path, allow_pickle=True)
    if {'calibT_blocks', 'calibCP_blocks'}.issubset(set(data.files)):
        blocks = {'train': data['train_blocks'].tolist(), 'val': data['val_blocks'].tolist(),
                  'calibT': data['calibT_blocks'].tolist(),
                  'calibCP': data['calibCP_blocks'].tolist(),
                  'test': data['test_blocks'].tolist()}
        source = '5way'
    else:
        calib = list(data['calib_blocks'].tolist())
        calibT, calibCP = calib[0::2], calib[1::2]
        if len(calibCP) == 0:
            calibT, calibCP = calib, calib
        blocks = {'train': data['train_blocks'].tolist(), 'val': data['val_blocks'].tolist(),
                  'calibT': calibT, 'calibCP': calibCP,
                  'test': data['test_blocks'].tolist()}
        source = '4way-fallback'
    if verbose:
        print(f"   [split] 来源={source} | " +
              " | ".join(f"{k}={len(v)}" for k, v in blocks.items()))
    return blocks, source


def split_blocks_to_masks(block_id_all, blocks):
    return {k: np.isin(block_id_all, v) for k, v in blocks.items()}


def check_split_balance(y_all, block_id_all, blocks, min_per_class=12,
                        names=('train', 'calibT', 'calibCP', 'test')):
    """按分区、按类统计试次数，返回 (problems, table)。"""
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


def make_blocks_for_subject(y_all, run_id_all,
                            strategy=BLOCK_STRATEGY, chunks_per_class=CHUNKS_PER_CLASS,
                            trials_per_block=8):
    return assign_blocks(run_id_all, y_all, strategy=strategy,
                         trials_per_block=trials_per_block,
                         chunks_per_class=chunks_per_class)


def load_or_make_split_5way(split_npz_path, y_all, run_id_all,
                           min_per_class=12, verbose=True,
                           strategy=BLOCK_STRATEGY,
                           chunks_per_class=CHUNKS_PER_CLASS):
    """
    rev2 第 1.5 步：优先复用教师产物，但先做**每类**校验；不可用则当场重建。
    详见 OpenBMI 双通道版同名函数文档。
    """
    blocks, source = load_split_5way(split_npz_path, verbose=verbose)
    block_id_all = make_blocks_for_subject(y_all, run_id_all, strategy=strategy,
                                           chunks_per_class=chunks_per_class)
    problems, table = check_split_balance(y_all, block_id_all, blocks,
                                          min_per_class=min_per_class)
    info = {'source': source, 'regenerated': False, 'problems': problems, 'table': table}
    if not problems:
        return split_blocks_to_masks(block_id_all, blocks), blocks, info

    if verbose:
        print(f"   [split] ⚠️ 旧划分不可用：{'; '.join(problems)}")
        print(f"   [split] → 按新方案重建（strategy={strategy}, "
              f"chunks_per_class={chunks_per_class}）")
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


def load_split_4way_from_teacher(split_npz_path):
    data = np.load(split_npz_path, allow_pickle=True)
    return (data['train_blocks'].tolist(), data['val_blocks'].tolist(),
            data['calib_blocks'].tolist(), data['test_blocks'].tolist())


def compute_reference_covariance(X_list, reg_scale=1e-3):
    X = np.concatenate(X_list, axis=0) if isinstance(X_list, list) else X_list
    n_trials, n_chans, n_time = X.shape
    X_centered = X - X.mean(axis=-1, keepdims=True)
    covs = np.matmul(X_centered, X_centered.transpose(0, 2, 1)) / (n_time - 1)
    total_cov = np.mean(covs, axis=0)
    reg = reg_scale * np.trace(total_cov) / n_chans
    return _safe_inv(sqrtm(total_cov + reg * np.eye(n_chans)).real)


def apply_alignment(X, R_inv_sqrt):
    X_centered = X - X.mean(axis=-1, keepdims=True)
    return np.einsum('ij, kjl -> kil', R_inv_sqrt, X_centered)


def compute_covariances(X, reg_scale=1e-4):
    N, C, T = X.shape
    X_c = X - X.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', X_c, X_c) / (T - 1)
    trace = np.trace(covs, axis1=1, axis2=2) / C
    return covs + (reg_scale * trace)[:, None, None] * np.eye(C)[None, :, :]


def compute_riemann_mean(covs, max_iter=10, tol=1e-5, reg=1e-6, max_samples=100, seed=0):
    covs = np.asarray(covs, dtype=np.float64)
    assert covs.ndim == 3 and covs.shape[1] == covs.shape[2], \
        f"covs 必须是 [N, C, C]，当前形状 {covs.shape}"
    if len(covs) > max_samples:
        idx = np.random.RandomState(seed).choice(len(covs), max_samples, replace=False)
        covs = covs[idx]
    n, C, _ = covs.shape
    C_cur = np.mean(covs, axis=0) + reg * np.eye(C)
    for _ in range(max_iter):
        try:
            C_sqrt = sqrtm(C_cur).real
            C_inv_sqrt = _safe_inv(C_sqrt)
        except Exception:
            break
        S_sum = np.zeros_like(C_cur)
        for c in covs:
            M = C_inv_sqrt @ c @ C_inv_sqrt
            M = (M + M.T) / 2.0
            evals, evecs = np.linalg.eigh(M)
            evals = np.clip(evals, 1e-8, None)
            S_sum += evecs @ np.diag(np.log(evals)) @ evecs.T
        S_mean = ((S_sum / n) + (S_sum / n).T) / 2.0
        evals, evecs = np.linalg.eigh(S_mean)
        evals = np.clip(evals, -20.0, 20.0)
        C_new = C_sqrt @ (evecs @ np.diag(np.exp(evals)) @ evecs.T) @ C_sqrt
        C_new = (C_new + C_new.T) / 2.0
        if not np.all(np.isfinite(C_new)):
            break
        if np.linalg.norm(C_new - C_cur) < tol:
            C_cur = C_new
            break
        C_cur = C_new
    return (C_cur + C_cur.T) / 2.0 + reg * np.eye(C)


def matrix_log_euclidean(cov, eps=1e-6):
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
        all_logits, all_labels = torch.cat(all_logits), torch.cat(all_labels)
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
        if i == n_bins - 1:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences >= lo) & (confidences < hi)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin > 0:
            ece += prop_in_bin * (confidences[in_bin].mean() - correct[in_bin].mean()).abs()
    nll = F.nll_loss(F.log_softmax(scaled_logits, dim=1), labels)
    brier = ((probs - F.one_hot(labels, num_classes=probs.shape[1]).float()) ** 2).sum(dim=1).mean()
    return {'ECE': ece.item(), 'NLL': nll.item(), 'Brier': brier.item()}


class DeploymentConformalPredictor:
    """[旧实现，保留对照]"""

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
        scores = 1.0 - F.softmax(s_logits.float() / T, dim=1)
        in_set = torch.zeros_like(scores, dtype=torch.bool)
        for c in range(self.n_classes):
            in_set[:, c] = scores[:, c] <= self.thresholds.get(c, 1.0)
        set_sizes = in_set.sum(dim=1)
        preds = torch.argmax(s_logits, dim=1)
        return preds, (set_sizes != 1), set_sizes


class MondrianConformalRejector:
    """类条件 (Mondrian) 共形 p 值 + 目标风险反解阈值（详见双通道版文档）。"""

    def __init__(self, alpha=0.10, n_classes=2, mode='coverage',
                 risk_target=None, min_class_samples=8,
                 shrink_lambda=0.5, prior_n0=40.0):
        self.alpha = alpha
        self.n_classes = n_classes
        self.mode = mode
        self.risk_target = alpha if risk_target is None else risk_target
        self.min_class_samples = min_class_samples
        # rev2 第 2 步：小标定集鲁棒化（D5 实测 calibCP 每类仅约 30 trial）
        self.shrink_lambda = float(shrink_lambda)
        self.prior_n0 = float(prior_n0)
        self.calib_scores = {c: np.array([], dtype=np.float64) for c in range(n_classes)}
        self.per_class_quantile = {}
        self.pooled_quantile = 1.0
        self.tau = 1.0
        self.pooled_scores = np.array([], dtype=np.float64)
        self.use_pooled = False
        self.diag = {}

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
        if hasattr(self, '_taus'):
            return self._taus[c]
        eta = getattr(self, '_etas', None)
        eta_c = eta[c] if eta is not None else 0.0
        q_c = self.per_class_quantile.get(c, self.pooled_quantile)
        return (1.0 - eta_c) * self.pooled_quantile + eta_c * q_c

    def _score_matrix(self, s_logits, temperature, labels=None):
        T = max(float(temperature), 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1).numpy()
        preds = probs.argmax(axis=1)
        n = len(preds)
        s_true = 1.0 - probs[np.arange(n), preds]
        tau_c = np.array([self._threshold_for(int(c)) for c in preds])
        width = np.maximum(1.0 - tau_c, 1e-8)
        return (s_true - tau_c) / width, preds

    def predict(self, s_logits, temperature=1.0):
        C, preds = self._score_matrix(s_logits, temperature, labels=None)
        return preds, C > 0.0, C

    def report(self):
        d = dict(self.diag)
        d.update({'tau': self.tau, 'mode': self.mode, 'use_pooled': self.use_pooled})
        for c in range(self.n_classes):
            d[f'tau_c{c}'] = round(self._threshold_for(c), 5)
        return d


def compute_risk_coverage_curve(scores, preds, labels):
    scores = np.asarray(scores, dtype=np.float64)
    preds, labels = np.asarray(preds), np.asarray(labels)
    order = np.argsort(scores)
    correct = (preds[order] == labels[order]).astype(np.float64)
    n = len(order)
    return np.arange(1, n + 1) / n, 1.0 - np.cumsum(correct) / np.arange(1, n + 1)


def compute_aurc_from_score(scores, preds, labels):
    cov, risk = compute_risk_coverage_curve(scores, preds, labels)
    aurc = float(np.mean(risk))
    correct = (preds == labels).astype(np.float64)
    oracle = np.sort(correct)[::-1]
    oracle_risk = 1.0 - np.cumsum(oracle) / np.arange(1, len(oracle) + 1)
    return aurc, aurc - float(np.mean(oracle_risk))


def compute_risk_at_cov(scores, preds, labels, target_cov=0.8):
    cov, risk = compute_risk_coverage_curve(scores, preds, labels)
    idx = int(np.clip(np.searchsorted(cov, target_cov - 1e-9), 0, len(cov) - 1))
    return float(risk[idx])


def matrix_eigen_summary(log_cov, topk=8):
    with torch.no_grad():
        x = log_cov.detach().float()
        x = x - x.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(x.reshape(x.shape[0], -1))
        return (sv / (sv.sum() + 1e-12))[:topk].cpu().numpy()


class KDAudit:
    """蒸馏分量审计器（w 归零比例 / T_i / 各损失是否真被计算 / LEM 谱 / 余弦）。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n_minibatch = 0
        self.w_zero_frac = self.w_mean = self.w_sum_over_bs = 0.0
        self.gate_skipped = 0
        self.T_mean, self.T_min, self.T_max = 0.0, 1e9, -1e9
        self.ce = 0.0
        self.losses = {'logit': 0.0, 'riemann': 0.0, 'feat': 0.0, 'attn': 0.0}
        self.loss_nonzero = {'logit': 0, 'riemann': 0, 'feat': 0, 'attn': 0}
        self.lem_eig = self.teacher_eig = None
        self.cos_mean = 0.0
        self.t_acc = self.s_acc = self.overlap = 0.0
        self.both_correct = self.only_teacher = self.only_student = 0.0

    @torch.no_grad()
    def update(self, s_out, labels, t_out, loss_dict=None):
        self.n_minibatch += 1
        t_probs = F.softmax(t_out['logits'], dim=1)
        s_probs = F.softmax(s_out['logits'], dim=1)
        b = torch.arange(labels.size(0), device=labels.device)
        pt, ps = t_probs[b, labels], s_probs[b, labels]
        t_pred, s_pred = t_probs.argmax(dim=1), s_probs.argmax(dim=1)
        w = (t_pred == labels).float() * torch.clamp(pt - ps, min=0.0)
        self.w_zero_frac += float((w <= 1e-8).float().mean())
        self.w_mean += float(w.mean())
        self.w_sum_over_bs += float(w.sum() / max(labels.size(0), 1))
        if float(w.sum()) <= 1e-6:
            self.gate_skipped += 1
        ent = -(t_probs * torch.log(t_probs + 1e-8)).sum(dim=1)
        Ti = 2.0 * (1.0 + ent)
        self.T_mean += float(Ti.mean())
        self.T_min, self.T_max = min(self.T_min, float(Ti.min())), max(self.T_max, float(Ti.max()))
        tc, sc = (t_pred == labels).float(), (s_pred == labels).float()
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
        s_cov, t_cov = s_out.get('s_log_cov'), t_out.get('motor_log_cov')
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
            'w_zero_frac': self.w_zero_frac / n, 'w_mean': self.w_mean / n,
            'w_sum_over_bs': self.w_sum_over_bs / n,
            'gate_skipped_frac': self.gate_skipped / n,
            'T_mean': self.T_mean / n, 'T_range': (self.T_min, self.T_max),
            'ce': self.ce / n,
            'loss_mean': {k: v / n for k, v in self.losses.items()},
            'loss_nonzero_frac': {k: self.loss_nonzero[k] / n for k in self.losses},
            'student_lem_spectrum': self.lem_eig, 'teacher_lem_spectrum': self.teacher_eig,
            'feat_cosine': self.cos_mean / n,
            'teacher_acc': self.t_acc / n, 'student_acc': self.s_acc / n,
            'both_correct': self.both_correct / n,
            'only_teacher_correct': self.only_teacher / n,
            'only_student_correct': self.only_student / n,
            'pred_overlap': self.overlap / n}


def format_audit(summary):
    L, Z = summary['loss_mean'], summary['loss_nonzero_frac']
    lines = [
        f"    [KD 审计] minibatch={summary['n_minibatch']}",
        f"      硬门控: w=0 比例={summary['w_zero_frac']*100:.1f}%  mean(w)={summary['w_mean']:.4f}  "
        f"sum(w)/B={summary['w_sum_over_bs']:.4f}  整体跳过比例={summary['gate_skipped_frac']*100:.1f}%",
        f"      CRLD T_i: mean={summary['T_mean']:.3f}  "
        f"range=({summary['T_range'][0]:.3f}, {summary['T_range'][1]:.3f})",
        f"      CE={summary['ce']:.4f} | logitKD={L['logit']:.4f}({Z['logit']*100:.0f}%) "
        f"riemann={L['riemann']:.4f}({Z['riemann']*100:.0f}%) "
        f"feat={L['feat']:.4f}({Z['feat']*100:.0f}%) attn={L['attn']:.4f}({Z['attn']*100:.0f}%)",
        f"      教师/学生训练准确率={summary['teacher_acc']*100:.1f}%/{summary['student_acc']*100:.1f}% | "
        f"预测一致率={summary['pred_overlap']*100:.1f}% | "
        f"仅教师对={summary['only_teacher_correct']*100:.1f}% "
        f"仅学生对={summary['only_student_correct']*100:.1f}%",
        f"      特征余弦相似度={summary['feat_cosine']:.4f}",
    ]
    if summary['student_lem_spectrum'] is not None:
        s, t = summary['student_lem_spectrum'], summary['teacher_lem_spectrum']
        lines.append(f"      学生 LEM 谱(前{len(s)}): " + ", ".join(f"{v:.3f}" for v in s))
        lines.append(f"      教师 LEM 谱(前{len(t)}): " + ", ".join(f"{v:.3f}" for v in t))
    return "\n".join(lines)


# ===========================================================================
# rev2 第 2 步 · 创新点 A：CRMA-LEM（跨空间流形对齐，共享主子空间 + LEM 投影）
# ===========================================================================
class SubspacePrincipalDirections(nn.Module):
    """
    共享主子空间投影器 —— CRMA 的核心。

    原 RVRD 用 `W ∈ R^{V×C}` 升维后做 V×V LEM，但 `Σ_rec = W Σ_x Wᵀ` 的秩恒 ≤ 输入
    通道数（实测：2 通道版 eff_rank = 2.00；8 通道版 ≈ 6.5），与教师满秩之间存在
    **结构上不可达**的距离（2 通道版实测 lem_dist ≈ 16.5）。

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
    RSD + CRMA-LEM + 几何插值温度（详见双通道版文档）。

    w_i = [(1−β)+β·Σw/(B·w̄)] · σ((rel_i−τ_conf)/s) · exp(−γ|gap_i−gap*|)
    T_eff = exp((1−u)·lnT_max + u·lnT_min),  u = H(p_t)/ln2
    消融：use_rsd / use_crld / use_crma 三个开关。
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
