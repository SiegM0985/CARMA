#!/usr/bin/env python3
"""
EEG-fMRI 数据加载与安全决策工具类 (适配 SubjectXX_taskX_preproc.vhdr)
改进版：
  - 4 路严格划分 train/val/calib/test
  - 训练集黎曼均值 + airm 切空间工具
  - 师生一致性 conformal 预测器
  - 可部署安全防护（覆盖率兜底 + 选择精度兜底）
"""

import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mne
from scipy.linalg import sqrtm, inv
from sklearn.metrics import accuracy_score

TASKS = ['task1', 'task2', 'task3']
TRIALS_PER_BLOCK = 4
EPOCH_TMIN = 0.0
EPOCH_TMAX = 3.0
EVENT_DICT = {'Left_MI': 1, 'Right_MI': 2}


def get_channel_indices(channel_names, full_channel_list):
    indices = []
    for name in channel_names:
        matched = False
        for i, full_name in enumerate(full_channel_list):
            if name.upper() == full_name.upper():
                indices.append(i)
                matched = True
                break
        if not matched:
            raise ValueError(f"通道 '{name}' 不存在于数据集通道列表中: {full_channel_list}")
    return indices


def load_subject_data(data_root, subj_id, tasks=TASKS):
    X_list, y_list, block_id_list = [], [], []
    global_ch_names = None

    for task_idx, task in enumerate(tasks):
        vhdr_path = os.path.join(data_root, f"Subject{subj_id}_{task}_preproc.vhdr")
        if not os.path.exists(vhdr_path):
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)

        if 'ECG' in raw.ch_names:
            raw.drop_channels(['ECG'])

        raw.filter(l_freq=7.0, h_freq=30.0, verbose=False)

        if global_ch_names is None:
            global_ch_names = raw.ch_names

        events, _ = mne.events_from_annotations(raw, verbose=False)
        task_events = [e for e in events if e[2] in EVENT_DICT.values()]
        if len(task_events) == 0:
            continue

        epochs = mne.Epochs(raw, np.array(task_events), event_id=EVENT_DICT,
                            tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
                            baseline=None, preload=True, verbose=False)

        data = epochs.get_data(copy=True) * 1e6
        labels = epochs.events[:, 2]

        n_trials = len(labels)
        block_within_task = np.arange(n_trials) // TRIALS_PER_BLOCK
        block_id = (task_idx + 1) * 1000 + block_within_task

        X_list.append(data.astype(np.float32))
        y_list.append(labels)
        block_id_list.append(block_id)

    if len(X_list) == 0:
        return None, None, None, None

    X_all = np.concatenate(X_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    block_id_all = np.concatenate(block_id_list, axis=0)
    return X_all, y_all, block_id_all, global_ch_names


def map_labels_to_binary(y_all):
    y_mapped = np.zeros_like(y_all)
    y_mapped[y_all == EVENT_DICT['Left_MI']] = 0
    y_mapped[y_all == EVENT_DICT['Right_MI']] = 1
    return y_mapped.astype(np.int64)


# =========================================================
# 4 路严格划分
# =========================================================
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


# =========================================================
# 局部 EA（自适应正则）
# =========================================================
def compute_reference_covariance(X, reg_scale=1e-3):
    if isinstance(X, list):
        X = np.concatenate(X, axis=0)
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


# =========================================================
# 黎曼几何工具
# =========================================================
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


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


# =========================================================
# 温度校准（修复 3 元组 bug）
# =========================================================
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
                    logits = self._extract_logits(
                        self.model(student_x.to(device), return_features=True)
                    )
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


# =========================================================
# 标准类别条件 conformal（基线）
# =========================================================
class ClasswiseConformalPredictor:
    def __init__(self, alpha=0.1, mode='class_wise', n_classes=2):
        self.alpha = alpha
        self.mode = mode
        self.n_classes = n_classes
        self.thresholds = {}

    def fit(self, logits, labels, temperature=1.0):
        probs = F.softmax(logits.float() / max(temperature, 0.05), dim=1)
        scores = 1.0 - probs[torch.arange(len(labels)), labels.long()]
        if self.mode == 'class_wise':
            for c in range(self.n_classes):
                mask = (labels == c)
                n_c = int(mask.sum())
                if n_c == 0:
                    self.thresholds[c] = 1.0
                    continue
                q_level = min(np.ceil((n_c + 1) * (1 - self.alpha)) / n_c, 1.0)
                self.thresholds[c] = float(torch.quantile(scores[mask], q_level))
        else:
            n = len(scores)
            q_level = min(np.ceil((n + 1) * (1 - self.alpha)) / n, 1.0)
            self.thresholds['global'] = float(torch.quantile(scores, q_level))

    def predict(self, logits, temperature=1.0):
        probs = F.softmax(logits.float() / max(temperature, 0.05), dim=1)
        scores = 1.0 - probs
        in_set = torch.zeros_like(scores, dtype=torch.bool)
        if self.mode == 'class_wise':
            for c in range(scores.shape[1]):
                in_set[:, c] = (scores[:, c] <= self.thresholds.get(c, 1.0))
        else:
            in_set = (scores <= self.thresholds.get('global', 1.0))
        set_sizes = in_set.sum(dim=1)
        return torch.argmax(logits, dim=1), (set_sizes != 1), set_sizes


# =========================================================
# 师生一致性驱动的 conformal 预测器
# =========================================================
class TeacherStudentConformalPredictor:
    """
    非一致性分数 = (1 - p_student(c))
                  + w_kl   * KL( t_probs || s_probs )
                  + w_cos  * (1 - cos(t_feat, s_feat))
                  + w_attn * KL( t_attn || s_attn_aligned )
    """

    def __init__(self, alpha=0.1, n_classes=2,
                 w_kl=0.3, w_cos=0.3, w_attn=0.3):
        self.alpha = alpha
        self.n_classes = n_classes
        self.w_kl = w_kl
        self.w_cos = w_cos
        self.w_attn = w_attn
        self.thresholds = {c: 1e9 for c in range(n_classes)}

    def _align_attention(self, s_attn, t_attn):
        """
        s_attn: [B, T_s]       学生时间注意力分布
        t_attn: [B, T_t, T_t]  教师自注意力权重
        返回：  [B]  注意力 KL 距离
        """
        t_dist = t_attn.mean(dim=1)
        t_dist = t_dist / (t_dist.sum(dim=-1, keepdim=True) + 1e-8)

        s_aligned = F.interpolate(
            s_attn.unsqueeze(1),
            size=t_dist.shape[1],
            mode='linear',
            align_corners=False
        ).squeeze(1)
        s_aligned = s_aligned / (s_aligned.sum(dim=-1, keepdim=True) + 1e-8)

        kl_attn = F.kl_div(
            torch.log(s_aligned + 1e-8),
            t_dist,
            reduction='none'
        ).sum(dim=1)
        return kl_attn

    def _score(self, s_logits, t_logits, s_feats, t_feats,
               s_attn, t_attn, temperature):
        T = max(temperature, 0.05)
        s_logits = s_logits.float()
        t_logits = t_logits.float()
        s_probs = F.softmax(s_logits / T, dim=1)
        t_probs = F.softmax(t_logits / T, dim=1)

        base = 1.0 - s_probs                                     # [B, C]
        kl = F.kl_div(F.log_softmax(s_logits / T, dim=1), t_probs,
                      reduction='none').sum(dim=1)               # [B]
        cos_dist = 1.0 - F.cosine_similarity(
            s_feats.float(), t_feats.float(), dim=1
        )                                                        # [B]
        attn_dist = self._align_attention(s_attn, t_attn)        # [B]

        bonus = (self.w_kl * kl
                 + self.w_cos * cos_dist
                 + self.w_attn * attn_dist).unsqueeze(1)         # [B, 1]
        return base + bonus

    def fit(self, s_logits, t_logits, s_feats, t_feats,
            s_attn, t_attn, labels, temperature=1.0):
        scores = self._score(s_logits, t_logits, s_feats, t_feats,
                             s_attn, t_attn, temperature)
        labels = labels.long()
        true_scores = scores[torch.arange(len(labels)), labels]
        for c in range(self.n_classes):
            mask = (labels == c)
            n_c = int(mask.sum())
            if n_c == 0:
                self.thresholds[c] = 1e9
                continue
            q_level = min(np.ceil((n_c + 1) * (1 - self.alpha)) / n_c, 1.0)
            self.thresholds[c] = float(torch.quantile(true_scores[mask], q_level))

    def predict(self, s_logits, t_logits, s_feats, t_feats,
                s_attn, t_attn, temperature=1.0):
        scores = self._score(s_logits, t_logits, s_feats, t_feats,
                             s_attn, t_attn, temperature)
        in_set = torch.zeros_like(scores, dtype=torch.bool)
        for c in range(self.n_classes):
            in_set[:, c] = scores[:, c] <= self.thresholds.get(c, 1e9)
        set_sizes = in_set.sum(dim=1)
        preds = torch.argmax(s_logits, dim=1)
        abstain = (set_sizes != 1)
        return preds, abstain, set_sizes


# =========================================================
# 安全防护：覆盖率兜底 + 选择精度兜底（可部署）
# =========================================================
def apply_safety_guard(probs, preds, abstain_mask,
                       target_min_coverage=0.80,
                       calib_sel_acc=None, calib_base_acc=None):
    n = len(preds)
    accept_mask = ~np.asarray(abstain_mask, dtype=bool)

    if calib_sel_acc is not None and calib_base_acc is not None:
        if calib_sel_acc < calib_base_acc:
            return np.ones(n, dtype=bool)

    cov = accept_mask.mean()
    if cov < target_min_coverage:
        confidences = probs.max(axis=1)
        rejected_idx = np.where(~accept_mask)[0]
        if len(rejected_idx) > 0:
            n_target = int(np.ceil(target_min_coverage * n))
            n_add = n_target - int(accept_mask.sum())
            if n_add > 0:
                order = rejected_idx[np.argsort(confidences[rejected_idx])[::-1]]
                accept_mask[order[:n_add]] = True

    return accept_mask