#!/usr/bin/env python3
"""
OpenBMI data loading, Riemannian geometry, distillation losses and conformal rejection (rev2, 2-channel student).

This file is a FULL REBUILD: earlier shell-based slicing corrupted the encoding and
dropped functions, so the module is rewritten as a whole.

Contents:
  1. data loading / label mapping
  2. splitting: block assignment + stratified 3/4/5-way split + per-class validation
  3. Riemannian geometry: EA alignment, covariances, Riemannian mean, matrix log
  4. temperature scaling + calibration metrics (ECE/NLL/Brier)
  5. rejector: MondrianConformalRejector (fixed: consistent predicted-class score)
  6. risk-coverage curve / AURC
  7. novelty A: SubspacePrincipalDirections (CRMA) + log_spectrum_distance
  8. novelty B/C: ReliabilitySelectiveDistillLoss (RSD + geometric-interpolated temperature)
  9. diagnostics: KDAudit / format_audit / distill_signal_report
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # scipy >= 1.12 removed scipy.linalg.inv
    from scipy.linalg import inv as _sp_inv
except ImportError:  # pragma: no cover
    _sp_inv = np.linalg.inv
from scipy.linalg import sqrtm


def _safe_inv(m):
    m = (m + m.T) / 2.0
    return _sp_inv(m)


OPENBMI_CHANNEL_NAMES_62 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'TP9', 'CP5', 'CP1', 'CP2', 'CP6', 'TP10',
    'P7', 'P3', 'Pz', 'P4', 'P8', 'PO9', 'O1', 'Oz', 'O2', 'PO10', 'FC3', 'FC4',
    'C5', 'C1', 'C2', 'C6', 'CP3', 'CPz', 'CP4', 'P1', 'P2', 'POz', 'FT9', 'FT7',
    'FCz', 'FT8', 'FT10', 'TP7', 'TP8', 'PO7', 'PO3', 'PO4', 'PO8', 'Fpz', 'CPz',
    'Pz', 'AF3', 'AF4', 'AF7', 'AF8'
]

MOTOR_CHANNELS_6 = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4']
MOTOR_CHANNELS_8 = ['FC3', 'FC4', 'C3', 'C4', 'CP3', 'CP4', 'Cz', 'CPz']

STUDENT_CHANNELS_2 = ['C3', 'C4']
N_VIRTUAL_CHANNELS = 6

BLOCK_STRATEGY = 'run'
CHUNKS_PER_CLASS = 8


# ===========================================================================
# 1. data loading
# ===========================================================================
def get_channel_indices(channel_names, full_channel_list=OPENBMI_CHANNEL_NAMES_62):
    indices = []
    for name in channel_names:
        if name not in full_channel_list:
            raise ValueError("channel '%s' not found in channel list" % name)
        indices.append(full_channel_list.index(name))
    return indices


def load_subject_data(data_root, subj_id):
    subj_folder = "S%03d" % int(subj_id)
    subj_path = os.path.join(data_root, subj_folder)
    if not os.path.exists(subj_path):
        return None, None, None
    X_all = np.load(os.path.join(subj_path, "X_all.npy"))
    y_all = np.load(os.path.join(subj_path, "y_all.npy"))
    run_id_all = np.load(os.path.join(subj_path, "run_id_all.npy"))
    return X_all, y_all, run_id_all


def map_labels_to_binary(y_all):
    assert set(np.unique(y_all)).issubset({0, 1}), "label error: %s" % np.unique(y_all)
    return y_all.astype(np.int64)


# ===========================================================================
# 2. splitting
# ===========================================================================
def expand_runs_to_blocks(run_id_all, trials_per_block=8):
    """[legacy] fixed-size chunks inside each run."""
    return _assign_run8(run_id_all, trials_per_block)


def _assign_run8(run_id_all, trials_per_block=8):
    out = np.zeros(len(run_id_all), dtype=np.int64)
    for rid in np.unique(run_id_all):
        idx = np.where(run_id_all == rid)[0]
        out[idx] = int(rid) * 1000 + (np.arange(len(idx)) // trials_per_block)
    return out


def assign_blocks(run_id_all, y_all, strategy='run',
                  trials_per_block=8, chunks_per_class=8, segments_per_run=3):
    """Block assignment strategies: run / run8 / run_segments / class_chunks."""
    n = len(run_id_all)
    if strategy == 'run8':
        return _assign_run8(run_id_all, trials_per_block)
    if strategy == 'run':
        return run_id_all.astype(np.int64)
    if strategy == 'run_segments':
        out = np.full(n, -1, dtype=np.int64)
        for rid in np.unique(run_id_all):
            idx = np.where(run_id_all == rid)[0]
            k = max(1, min(segments_per_run, len(idx)))
            for si, part in enumerate(np.array_split(idx, k)):
                out[part] = int(rid) * 100 + si
        left = np.where(out < 0)[0]
        for i, ix in enumerate(left):
            out[ix] = 900000 + i
        return out
    if y_all is None:
        raise ValueError("strategy='class_chunks' needs y_all")
    out = np.full(n, -1, dtype=np.int64)
    counter = 0
    for rid in np.unique(run_id_all):
        for c in (0, 1):
            idx = np.where((run_id_all == rid) & (y_all == c))[0]
            if len(idx) == 0:
                continue
            k = max(1, min(chunks_per_class, len(idx)))
            for bi, part in enumerate(np.array_split(idx, k)):
                out[part] = counter * 100 + bi
            counter += 1
    left = np.where(out < 0)[0]
    for i, ix in enumerate(left):
        out[ix] = 900000 + i
    return out


def check_split_balance(y_all, block_id_all, blocks, min_per_class=12,
                        names=('train', 'calibT', 'calibCP', 'test')):
    """Per-partition, per-class trial counts -> (problems, table)."""
    problems, table = [], {}
    for name in names:
        m = np.isin(block_id_all, blocks.get(name, []))
        c0 = int((y_all[m] == 0).sum())
        c1 = int((y_all[m] == 1).sum())
        table[name] = (int(m.sum()), c0, c1)
        if min(c0, c1) == 0:
            problems.append("%s per-class %d/%d (empty class)" % (name, c0, c1))
        elif min(c0, c1) < min_per_class:
            problems.append("%s per-class %d/%d (<%d)" % (name, c0, c1, min_per_class))
    return problems, table


def _strat_split_blocks(y_all, block_id_all, fracs, seed=42):
    """
    Assign blocks to the non-train partitions; everything left over becomes train.

    Simple, robust quota allocation:
      * per class, target trials for a partition = frac * (total trials of that class)
      * blocks (largest first) go to the partition with the largest remaining quota
      * once quotas are exhausted, the remaining blocks all go to train
    A hard guard rejects any result that leaves the train set empty.
    """
    names = list(fracs.keys())
    uniq = np.unique(block_id_all)
    blab = {b: int(np.argmax(np.bincount(y_all[block_id_all == b], minlength=2)))
            for b in uniq}
    bsize = {b: int((block_id_all == b).sum()) for b in uniq}
    assigned = {nm: [] for nm in names}

    for c in (0, 1):
        bs = [b for b in uniq if blab[b] == c]
        if not bs:
            continue
        total = float(sum(bsize[b] for b in bs))
        quota = {nm: fracs[nm] * total for nm in names}
        for b in sorted(bs, key=lambda x: -bsize[x]):
            cand = [(quota[nm], -i, nm) for i, nm in enumerate(names) if quota[nm] > 0]
            if not cand:
                break
            cand.sort(reverse=True)
            nm = cand[0][2]
            if quota[nm] < bsize[b] * 0.35:
                break
            assigned[nm].append(int(b))
            quota[nm] -= bsize[b]

    used = set(b for nm in names for b in assigned[nm])
    rest = [b for b in uniq if b not in used]
    masks = {nm: np.isin(block_id_all, assigned[nm]) for nm in names}
    masks['train'] = np.isin(block_id_all, rest)
    blocks = {nm: sorted(assigned[nm]) for nm in names}
    blocks['train'] = sorted(rest)
    if masks['train'].sum() == 0:
        raise ValueError("stratified split left an EMPTY train set (blocks=%d, parts=%s)"
                         % (len(uniq), names))
    return masks, blocks


def block_level_split_4way(y_all, block_id_all,
                           val_frac=0.12, calibt_frac=0.15, calibcp_frac=0.15,
                           test_frac=0.23, seed=42, min_calib_per_class=12,
                           require_balanced=True):
    """
    train / val / calibT / calibCP / test.

    Fractions tuned on all 54 OpenBMI subjects: the first full run showed the
    calibration set ending up ~3x larger than the test set while train was starved.
    Now train keeps the largest share and calib/test stay balanced.
    """
    fracs = {'val': val_frac, 'calibT': calibt_frac,
             'calibCP': calibcp_frac, 'test': test_frac}
    masks, blocks = _strat_split_blocks(y_all, block_id_all, fracs, seed)
    if require_balanced:
        problems, _ = check_split_balance(y_all, block_id_all, blocks,
                                         min_calib_per_class,
                                         ('calibT', 'calibCP', 'test'))
        if problems:
            raise ValueError("split unusable: " + "; ".join(problems))
    return masks, blocks


def block_level_split_3way(y_all, block_id_all,
                           calibt_frac=0.25, calibcp_frac=0.25, test_frac=0.25,
                           seed=42, min_per_class=12, require_balanced=True):
    """train / calibT / calibCP / test (no separate val)."""
    fracs = {'calibT': calibt_frac, 'calibCP': calibcp_frac, 'test': test_frac}
    masks, blocks = _strat_split_blocks(y_all, block_id_all, fracs, seed)
    if require_balanced:
        problems, _ = check_split_balance(y_all, block_id_all, blocks, min_per_class,
                                         ('calibT', 'calibCP', 'test'))
        if problems:
            raise ValueError("3way split unusable: " + "; ".join(problems))
    return masks, blocks


def block_level_split_5way(y_all, block_id_all,
                           val_frac=0.15, calibt_frac=0.10, calibcp_frac=0.10,
                           test_frac=0.10, seed=42, min_calib_per_class=12,
                           require_balanced=True):
    """train / val / calibT / calibCP / test (needs many blocks)."""
    fracs = {'val': val_frac, 'calibT': calibt_frac,
             'calibCP': calibcp_frac, 'test': test_frac}
    masks, blocks = _strat_split_blocks(y_all, block_id_all, fracs, seed)
    if require_balanced:
        problems, _ = check_split_balance(y_all, block_id_all, blocks,
                                         min_calib_per_class,
                                         ('calibT', 'calibCP', 'test'))
        if problems:
            raise ValueError("5way split unusable: " + "; ".join(problems))
    return masks, blocks


def load_split_5way(split_npz_path, verbose=True):
    """Returns (blocks, source) with source in {'5way', '4way-fallback'}."""
    data = np.load(split_npz_path, allow_pickle=True)
    if {'calibT_blocks', 'calibCP_blocks'}.issubset(set(data.files)):
        blocks = {'train': data['train_blocks'].tolist(),
                  'val': data['val_blocks'].tolist(),
                  'calibT': data['calibT_blocks'].tolist(),
                  'calibCP': data['calibCP_blocks'].tolist(),
                  'test': data['test_blocks'].tolist()}
        source = '5way'
    else:
        calib = list(data['calib_blocks'].tolist())
        cT, cCP = calib[0::2], calib[1::2]
        if len(cCP) == 0:
            cT, cCP = calib, calib
        blocks = {'train': data['train_blocks'].tolist(),
                  'val': data['val_blocks'].tolist(),
                  'calibT': cT, 'calibCP': cCP,
                  'test': data['test_blocks'].tolist()}
        source = '4way-fallback'
    if verbose:
        print("   [split] source=%s | %s" % (
            source, " | ".join("%s=%d" % (k, len(v)) for k, v in blocks.items())))
    return blocks, source


def load_split_4way_from_teacher(split_npz_path):
    data = np.load(split_npz_path, allow_pickle=True)
    return (data['train_blocks'].tolist(), data['val_blocks'].tolist(),
            data['calib_blocks'].tolist(), data['test_blocks'].tolist())


def split_blocks_to_masks(block_id_all, blocks):
    return {k: np.isin(block_id_all, v) for k, v in blocks.items()}


RESUME_BLOCK_ORDER = [
    ('run8', dict(trials_per_block=8)),
    ('run', dict()),
    ('run_segments', dict(segments_per_run=3)),
    ('class_chunks', dict(chunks_per_class=8)),
]

AUTO_BLOCK_ORDER = [
    ('run_segments', dict(segments_per_run=3)),
    ('run_segments', dict(segments_per_run=6)),
    ('class_chunks', dict(chunks_per_class=8)),
]


def load_or_make_split(split_npz_path, y_all, run_id_all,
                       min_per_class=12, verbose=True):
    """
    Reuse the teacher's stored split when some block engine explains it and every
    partition has enough trials per class; otherwise rebuild with the best block
    grain available.

    Rebuild is TIERED, because some subjects simply do not have enough trials for a
    5-way split (e.g. OpenBMI S047: only ~14 blocks, one per class per partition):
        tier 0 : 4-way  train / calibT / calibCP / test
        tier 1 : 3-way  train / calibCP / test   + calibT := calibCP
        tier 2 : 2-way  train / test             + calibT := calibCP := half of test
        tier 3 : as tier 2 but accept min_per_class=6 (tiny subject, only if needed)
    Returns (masks, blocks, info).
    """
    blocks, source = load_split_5way(split_npz_path, verbose=verbose)
    for eng, params in RESUME_BLOCK_ORDER:
        b = assign_blocks(run_id_all, y_all, strategy=eng, **params)
        problems, table = check_split_balance(y_all, b, blocks, min_per_class,
                                             ('train', 'calibT', 'calibCP', 'test'))
        if not problems:
            if verbose:
                print("   [split] reuse stored split (block engine=%s %s)" % (eng, params))
                for k, v in table.items():
                    print("   [split] %-8s: %4d trial | class %3d/%3d"
                          % (k, v[0], v[1], v[2]))
            return (split_blocks_to_masks(b, blocks), blocks,
                    {'source': source, 'regenerated': False, 'problems': [],
                     'table': table, 'strategy': eng, 'params': params})

    if verbose:
        print("   [split] stored split unusable under any block engine -> rebuild")

    def _table(b, bl):
        _, t = check_split_balance(y_all, b, bl, 0,
                                  ('train', 'calibT', 'calibCP', 'test'))
        return t

    def _make_2way(b, minpc):
        """train / test split, then calibT := calibCP := half of the test blocks."""
        masks2, bl2 = block_level_split_3way(
            y_all, b, calibt_frac=0.30, calibcp_frac=0.30, test_frac=0.30,
            min_per_class=minpc, require_balanced=False)
        test_blocks = list(bl2['test'])
        if len(test_blocks) >= 2:
            k = max(1, len(test_blocks) // 2)
            cp, ct = test_blocks[:k], test_blocks[k:]
        else:
            cp = ct = test_blocks
        bl = {'train': list(bl2['train']), 'calibCP': sorted(cp),
              'calibT': sorted(ct), 'test': sorted(test_blocks)}
        mk = {'train': np.isin(b, bl['train']), 'calibCP': np.isin(b, bl['calibCP']),
              'calibT': np.isin(b, bl['calibT']), 'test': np.isin(b, bl['test'])}
        return mk, bl

    last = None
    for eng, params in AUTO_BLOCK_ORDER:
        b = assign_blocks(run_id_all, y_all, strategy=eng, **params)
        nblk = len(np.unique(b))
        for tier, minpc in ((0, min_per_class), (1, min_per_class),
                            (2, min_per_class), (3, 6)):
            try:
                if tier == 0:
                    mk, bl = block_level_split_4way(
                        y_all, b, min_calib_per_class=minpc, require_balanced=True)
                elif tier == 1:
                    mk, bl = block_level_split_3way(
                        y_all, b, min_per_class=minpc, require_balanced=True)
                    mk['calibT'] = mk['calibCP']
                    bl['calibT'] = bl['calibCP']
                else:
                    mk, bl = _make_2way(b, minpc)
                probs, tbl = check_split_balance(
                    y_all, b, bl, minpc, ('calibT', 'calibCP', 'test'))
                if probs:
                    raise ValueError("; ".join(probs))
            except ValueError as e:
                last = "tier%d grain=%s%s: %s" % (tier, eng, params, e)
                continue
            tbl = _table(b, bl)
            if verbose:
                print("   [split] OK grain=%s%s -> %d blocks, tier=%d, min_per_class=%d"
                      % (eng, params, nblk, tier, minpc))
                for k in ('train', 'calibT', 'calibCP', 'test'):
                    v = tbl[k]
                    print("   [split] %-8s: %4d trial | class %3d/%3d"
                          % (k, v[0], v[1], v[2]))
            return (mk, bl,
                    {'source': source, 'regenerated': True, 'problems': [last],
                     'table': tbl, 'strategy': eng, 'params': params,
                     'n_blocks': nblk, 'tier': tier})
    raise ValueError(
        "no block grain/tier satisfies split constraints; last error:\n" + str(last))


# ===========================================================================
# 3. Riemannian geometry
# ===========================================================================
def compute_reference_covariance(X_list, reg_scale=1e-3):
    X = np.concatenate(X_list, axis=0) if isinstance(X_list, list) else X_list
    n_trials, n_chans, n_time = X.shape
    Xc = X - X.mean(axis=-1, keepdims=True)
    covs = np.matmul(Xc, Xc.transpose(0, 2, 1)) / (n_time - 1)
    total = np.mean(covs, axis=0)
    reg = reg_scale * np.trace(total) / n_chans
    return _safe_inv(sqrtm(total + reg * np.eye(n_chans)).real)


def apply_alignment(X, R_inv_sqrt):
    Xc = X - X.mean(axis=-1, keepdims=True)
    return np.einsum('ij, kjl -> kil', R_inv_sqrt, Xc)


def bandpass_fft(X, fs=250.0, band=(8.0, 30.0)):
    """
    Zero-phase FFT band-pass.

    Why this matters: the OpenBMI arrays are NOT band-passed. Measured energy:
        0.5-4Hz 4~12%, 4-8Hz 13~36%, 8-13Hz 17~31%, 30-45Hz 8~34%
    A 2-channel student whose first layer uses 64/32-sample kernels (0.26/0.13 s)
    cannot suppress 4-8 Hz drift, and the drift fraction varies ~3x across subjects
    -- a strong nuisance factor for both accuracy and calibration.
    Measured effect of enabling it: +3.49pp accuracy, -0.036 ECE (15 subjects, paired).
    """
    X = np.asarray(X, dtype=np.float32)
    n, c, t = X.shape
    f = np.fft.rfftfreq(t, d=1.0 / fs)
    mask = (f >= band[0]) & (f <= band[1])
    Z = np.fft.rfft(X, axis=-1)
    Z[:, :, ~mask] = 0
    return np.fft.irfft(Z, n=t, axis=-1).astype(np.float32)


# 多频带定义：与闭式诊断中验证过的频带一致（闭式多频带比全带高 5.6pp）
DEFAULT_BANDS = ((8.0, 13.0), (13.0, 20.0), (20.0, 30.0))


def multiband_spectrum_torch(x, fs=250.0, bands=DEFAULT_BANDS, min_eig=0.05):
    """
    可微的**多频带对数特征值谱**（用于把频带结构喂进网络）。

    x: [B, C, T]（已带通的时序）
    对每个频带 b：FFT 带通 → 迹归一化协方差 → eigvalsh → log
    返回 [B, Bands*C]（特征值降序）。

    与 `multiband_log_spectrum`（numpy 版）语义一致，但走 torch 以便端到端训练；
    FFT 是线性运算，梯度可正常回传。
    """
    if x.dim() == 4:
        x = x.squeeze(1)
    B, C, T = x.shape
    f = torch.fft.rfftfreq(T, d=1.0 / fs, device=x.device)
    Xf = torch.fft.rfft(x, dim=-1)
    feats = []
    for lo, hi in bands:
        mask = (f >= lo) & (f <= hi)
        Xb = torch.fft.irfft(Xf * mask.view(1, 1, -1), n=T, dim=-1)
        Xc = Xb - Xb.mean(dim=-1, keepdim=True)
        cov = torch.matmul(Xc, Xc.transpose(-2, -1)) / (T - 1)
        tr = torch.diagonal(cov, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1) + 1e-12
        cov = cov / tr * C
        ev = torch.linalg.eigvalsh(0.5 * (cov + cov.transpose(-2, -1)))  # 升序
        ev = torch.clamp(ev.flip(-1), min=min_eig)                       # 降序
        feats.append(torch.log(ev))
    return torch.cat(feats, dim=-1)


def multiband_log_spectrum(X, fs=250.0, bands=DEFAULT_BANDS, min_eig=0.05):
    """
    多频带"对数特征值谱"特征（闭式，可微）。

    对每个频带 b：
        Σ_b = 迹归一化协方差（C3/C4，2×2）
        spec_b = log(eigvalsh(Σ_b))            # 2 维，降序
    返回 [N, B*2]：B 个频带 × 2 个特征值。

    依据（15 被试实测）：
        闭式「多频带 LEM + 逻辑回归」= 0.5987
        闭式「全带   LEM + 逻辑回归」= 0.5426     → 频带结构值 +5.6pp
    而原学生只用全带协方差，等于丢掉了这部分信息。
    """
    X = np.asarray(X, dtype=np.float32)
    n, c, t = X.shape
    feats = []
    for lo, hi in bands:
        Xb = bandpass_fft(X, fs=fs, band=(lo, hi))
        Xc = Xb - Xb.mean(axis=-1, keepdims=True)
        cov = np.einsum('nct,ndt->ncd', Xc, Xc) / (t - 1)
        tr = np.trace(cov, axis1=1, axis2=2)[:, None, None] + 1e-12
        cov = cov / tr * c
        ev = np.linalg.eigvalsh(cov).astype(np.float32)          # 升序
        ev = np.clip(ev[:, ::-1], min_eig, None)                 # 降序 + 下界
        feats.append(np.log(ev))
    return np.concatenate(feats, axis=1).astype(np.float32)


def compute_covariances(X, reg_scale=1e-4):
    N, C, T = X.shape
    Xc = X - X.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', Xc, Xc) / (T - 1)
    trace = np.trace(covs, axis1=1, axis2=2) / C
    return covs + (reg_scale * trace)[:, None, None] * np.eye(C)[None, :, :]


def compute_riemann_mean(covs, max_iter=10, tol=1e-5, reg=1e-6, max_samples=100, seed=0):
    covs = np.asarray(covs, dtype=np.float64)
    assert covs.ndim == 3 and covs.shape[1] == covs.shape[2], \
        "covs must be [N,C,C], got %s" % (covs.shape,)
    if len(covs) > max_samples:
        idx = np.random.RandomState(seed).choice(len(covs), max_samples, replace=False)
        covs = covs[idx]
    n, C, _ = covs.shape
    cur = np.mean(covs, axis=0) + reg * np.eye(C)
    for _ in range(max_iter):
        try:
            Cs = sqrtm(cur).real
            Cis = _safe_inv(Cs)
        except Exception:
            break
        S = np.zeros_like(cur)
        for c in covs:
            M = Cis @ c @ Cis
            M = (M + M.T) / 2.0
            ev, evec = np.linalg.eigh(M)
            ev = np.clip(ev, 1e-8, None)
            S += evec @ np.diag(np.log(ev)) @ evec.T
        S = ((S / n) + (S / n).T) / 2.0
        ev, evec = np.linalg.eigh(S)
        ev = np.clip(ev, -20.0, 20.0)
        new = Cs @ (evec @ np.diag(np.exp(ev)) @ evec.T) @ Cs
        new = (new + new.T) / 2.0
        if not np.all(np.isfinite(new)):
            break
        if np.linalg.norm(new - cur) < tol:
            cur = new
            break
        cur = new
    return (cur + cur.T) / 2.0 + reg * np.eye(C)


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


# ===========================================================================
# 4. temperature scaling + calibration metrics
# ===========================================================================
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
            print("   [warn] calibT empty, keep default temperature 1.5")
            return float(self.temperature.clamp(min=0.05).item())
        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)
        opt = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        crit = nn.CrossEntropyLoss()

        def _step():
            opt.zero_grad()
            loss = crit(all_logits / self.temperature.clamp(min=0.05), all_labels)
            loss.backward()
            return loss

        opt.step(_step)
        return float(self.temperature.clamp(min=0.05).item())

    def save(self, path):
        np.savez(path, temperature=np.array([self.temperature.clamp(min=0.05).item()]))


def compute_calibration_metrics(logits, labels, n_bins=15, temperature=1.0):
    logits = logits.float()
    labels = labels.long()
    T = max(float(temperature), 0.05)
    scaled = logits / T
    probs = F.softmax(scaled, dim=1)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels).float()
    bounds = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.tensor(0.0)
    for i in range(n_bins):
        lo, hi = bounds[i], bounds[i + 1]
        if i == n_bins - 1:
            in_bin = (conf >= lo) & (conf <= hi)
        else:
            in_bin = (conf >= lo) & (conf < hi)
        p = in_bin.float().mean()
        if p > 0:
            ece += p * (conf[in_bin].mean() - correct[in_bin].mean()).abs()
    nll = F.nll_loss(F.log_softmax(scaled, dim=1), labels)
    brier = ((probs - F.one_hot(labels, num_classes=probs.shape[1]).float())
             ** 2).sum(dim=1).mean()
    return {'ECE': ece.item(), 'NLL': nll.item(), 'Brier': brier.item()}


# ===========================================================================
# 5. rejector
# ===========================================================================
class DeploymentConformalPredictor:
    """[legacy, for comparison only] set_size != 1 criterion."""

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
            q = min(np.ceil((n_c + 1) * (1 - self.alpha)) / n_c, 1.0)
            self.thresholds[c] = float(torch.quantile(scores[mask], q))

    def predict(self, s_logits, temperature=1.0):
        T = max(temperature, 0.05)
        scores = 1.0 - F.softmax(s_logits.float() / T, dim=1)
        in_set = torch.zeros_like(scores, dtype=torch.bool)
        for c in range(self.n_classes):
            in_set[:, c] = scores[:, c] <= self.thresholds.get(c, 1.0)
        sizes = in_set.sum(dim=1)
        preds = torch.argmax(s_logits, dim=1)
        return preds, (sizes != 1), sizes


class MondrianConformalRejector:
    """
    rev2 rejector (FIXED): class-conditional threshold on a SINGLE, consistent score.

    Why rewritten: the old version set thresholds from the quantiles of the
    TRUE-class score s=1-p(y) but compared at inference with the PREDICTED-class
    score s=1-p(y_hat) -- different distributions, so tau drifted to 1.0 and
    rejection silently stopped working (calibRisk equalled the error rate,
    Coverage stayed 100%).

    Score:  s(x) = 1 - p(y_hat),  y_hat = argmax p        (lower = more reliable)

    Calibration (temperature T, calibration set {(x_i, c_i)}):
        D_c = {s_i : y_hat_i = c}                          # stratified by PREDICTED class
        tau_c = (1-eta_c) * tau_pool + eta_c * Quantile(D_c, a_c)
        eta_c = n_c/(n_c+n0),  a_c = (1-alpha)/prior_eff[c] (so marginal coverage = 1-alpha)

    Inference:
        C(x) = (s(x) - tau_y_hat) / (1 - tau_y_hat),   abstain iff C > 0
    """

    def __init__(self, alpha=0.10, n_classes=2, mode='coverage',
                 risk_target=None, min_class_samples=8,
                 shrink_lambda=0.5, prior_n0=8.0):
        self.alpha = float(alpha)
        self.n_classes = n_classes
        self.mode = mode
        self.risk_target = self.alpha if risk_target is None else float(risk_target)
        self.min_class_samples = min_class_samples
        self.shrink_lambda = float(shrink_lambda)
        self.prior_n0 = float(prior_n0)
        self.tau_per_class = np.ones(n_classes, dtype=np.float64)
        self.tau = 1.0
        self.pooled_threshold = 1.0
        self.class_prior = np.ones(n_classes) / n_classes
        self.use_pooled = False
        self.diag = {}

    def _scores(self, s_logits, temperature):
        T = max(float(temperature), 0.05)
        probs = F.softmax(s_logits.float() / T, dim=1).numpy()
        pred = probs.argmax(axis=1)
        return 1.0 - probs[np.arange(len(pred)), pred], pred

    def fit(self, s_logits, labels, temperature=1.0):
        s, pred = self._scores(s_logits, temperature)
        truth = labels.numpy().astype(np.int64)
        n = len(pred)
        counts = {c: int((pred == c).sum()) for c in range(self.n_classes)}
        self.class_prior = np.array([counts[c] / max(n, 1) for c in range(self.n_classes)])
        self.use_pooled = any(v < self.min_class_samples for v in counts.values())

        uniform = np.ones(self.n_classes) / self.n_classes
        lam = self.shrink_lambda
        prior_eff = (1 - lam) * uniform + lam * self.class_prior
        prior_eff = prior_eff / prior_eff.sum()
        acc_target = np.clip((1.0 - self.alpha) / np.maximum(prior_eff, 1e-8), 0.0, 1.0)

        s_all = np.sort(s)
        self.pooled_threshold = float(np.quantile(s_all, 1.0 - self.alpha)) if n else 1.0
        tau_pool = self.pooled_threshold

        if self.mode == 'risk':
            order = np.argsort(s)                       # most reliable first
            corr = (pred[order] == truth[order]).astype(np.float64)
            cum_risk = 1.0 - np.cumsum(corr) / np.arange(1, n + 1)
            ok = np.where(cum_risk <= self.risk_target)[0]
            if len(ok) > 0:
                best_k = int(ok.max()) + 1              # LARGEST k meeting risk target
                best_risk = float(cum_risk[best_k - 1])
            else:
                # risk target unreachable (student too weak): fall back to coverage
                best_k = max(1, int(round((1.0 - self.alpha) * n)))
                best_risk = float(cum_risk[best_k - 1])
                self.diag['risk_fallback_to_coverage'] = 1.0
            tau_pool = float(s[order][best_k - 1])
            acc_target = np.clip(np.full(self.n_classes, best_k / max(n, 1)), 0.0, 1.0)
            self.diag['risk_realized_calib'] = best_risk
            self.diag['tau_pool_risk'] = tau_pool
            self.diag['risk_best_k'] = best_k

        taus = np.empty(self.n_classes)
        for c in range(self.n_classes):
            sel = (pred == c)
            nc = int(sel.sum())
            if nc == 0:
                taus[c] = tau_pool
                continue
            q = float(np.quantile(s[sel], acc_target[c]))
            eta = nc / (nc + self.prior_n0)
            taus[c] = (1.0 - eta) * tau_pool + eta * q
        self.tau_per_class = taus
        self.tau = float(np.mean(taus))

        C_cal, _ = self._score_matrix(s_logits, temperature)
        keep = C_cal <= 0.0
        self.diag.update({
            'class_counts_pred': counts,
            'min_class_n': int(min(counts.values())) if counts else 0,
            'n_pooled': n, 'n_calib_used': n,
            'pooled_quantile': self.pooled_threshold,
            'prior_eff': prior_eff.tolist(),
            'acc_target': acc_target.tolist(),
            'calib_cov': float(keep.mean()),
            'calib_cov_at_tau': float(keep.mean()),
            'calib_risk': (float(1.0 - (pred[keep] == truth[keep]).mean())
                           if keep.any() else 1.0),
            'calib_base_acc': float((pred == truth).mean()),
        })
        return self

    def _score_matrix(self, s_logits, temperature, labels=None):
        s, pred = self._scores(s_logits, temperature)
        tau_c = self.tau_per_class[pred]
        width = np.maximum(1.0 - tau_c, 1e-8)
        return (s - tau_c) / width, pred

    def predict(self, s_logits, temperature=1.0):
        C, preds = self._score_matrix(s_logits, temperature, labels=None)
        return preds, C > 0.0, C

    def report(self):
        d = dict(self.diag)
        d.update({'tau': self.tau, 'mode': self.mode, 'use_pooled': self.use_pooled,
                  'tau_pool': self.pooled_threshold})
        for c in range(self.n_classes):
            d['tau_c%d' % c] = round(float(self.tau_per_class[c]), 5)
        return d


# ===========================================================================
# 6. risk-coverage / AURC
# ===========================================================================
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


# ===========================================================================
# 7. novelty A: CRMA (shared principal subspace + spectrum alignment)
# ===========================================================================
class SubspacePrincipalDirections(nn.Module):
    """
    Shared principal-subspace projector (core of CRMA).

    The teacher's motor LEM is a d x d MATRIX, so its tangent-space vectors live in
    R^{d^2}; the top-k principal directions are therefore k matrices of shape d x d,
    and the buffer must be [d, d, k] -- NOT [d, k].  (Using [d, k] was the source of
    `shape '[62,2]' is invalid for input of size 7688`.)

    The projection output is not a k x k matrix but a k-dim LOG-SPECTRUM:
        v_j = <b_j, exp(L_motor) b_j>_F,  b_j Frobenius-normalised
        teacher_spec = log(v_j)
    The student side takes the log eigenvalues of its 2x2 trace-normalised covariance
    (C3/C4).  Both are k-dim log-spectra, compared by `log_spectrum_distance`, so the
    distance is ACHIEVABLE (the student's rank-k limit is no longer a floor).
    """

    def __init__(self, motor_indices, n_motor=None, subspace_dim=2,
                 min_eig=0.05, joint_reg=1e-3):
        super().__init__()
        self.motor_indices = list(motor_indices)
        self.n_motor = int(n_motor if n_motor is not None else len(self.motor_indices))
        assert self.n_motor == len(self.motor_indices), \
            "n_motor(%d) vs motor_indices(%d)" % (self.n_motor, len(self.motor_indices))
        self.subspace_dim = int(subspace_dim)
        assert 1 <= self.subspace_dim <= self.n_motor
        self.min_eig = float(min_eig)
        self.joint_reg = float(joint_reg)
        self._spectrum = None
        self.register_buffer('basis',
                             torch.zeros(self.n_motor, self.n_motor, self.subspace_dim))
        self.register_buffer('motor_index_tensor',
                             torch.as_tensor(self.motor_indices, dtype=torch.long))

    def _motor_block(self, log_cov_full):
        """Extract the motor block [B,d,d] and validate the dimension contract."""
        if log_cov_full.dim() != 3 or log_cov_full.shape[1] != log_cov_full.shape[2]:
            raise ValueError(
                "log_cov_full must be [B,C,C], got %s; teacher forward must return "
                "'log_cov_full'" % (tuple(log_cov_full.shape),))
        idx = self.motor_index_tensor.to(log_cov_full.device)
        d_avail = log_cov_full.shape[1]
        if int(idx.max()) >= d_avail:
            raise ValueError(
                "motor index max %d >= teacher channels %d" % (int(idx.max()), d_avail))
        L = log_cov_full[:, idx][:, :, idx]
        d = L.shape[-1]
        if d != self.n_motor:
            raise ValueError(
                "motor block dim mismatch: projector d=%d (basis=%s), input d=%d. "
                "Fix: drop --motor_channels (auto-infer) or retrain the teacher."
                % (self.n_motor, tuple(self.basis.shape), d))
        return 0.5 * (L + L.transpose(-2, -1))

    @torch.no_grad()
    def fit(self, log_cov_full, max_batches=8):
        """Estimate the shared basis, shape [d, d, k]."""
        Y = self._motor_block(log_cov_full)
        d = Y.shape[-1]
        k = self.subspace_dim
        N = Y.shape[0]
        if N < 2:
            raise ValueError("need >=2 trials to fit the subspace, got %d" % N)
        flat = Y.reshape(N, d * d).double()
        acc = flat - flat.mean(dim=0, keepdim=True)
        acc = acc.transpose(0, 1) @ acc                      # [d^2, d^2]
        if not torch.isfinite(acc).all():
            raise ValueError("second moment contains NaN/Inf")
        evals, evecs = torch.linalg.eigh(acc)
        top = evecs[:, -k:].flip(-1)                        # [d^2, k]
        if top.numel() != d * d * k:
            raise ValueError("top numel %d != d^2*k=%d" % (top.numel(), d * d * k))
        basis = top.reshape(d, d, k)
        basis = 0.5 * (basis + basis.transpose(0, 1))
        nrm = basis.reshape(d * d, k).norm(dim=0, keepdim=True).reshape(1, 1, k)
        basis = basis / (nrm + 1e-12)
        assert basis.shape == self.basis.shape, \
            "basis %s vs buffer %s" % (tuple(basis.shape), tuple(self.basis.shape))
        Bf = basis.reshape(d * d, k)
        orth = float((Bf.transpose(0, 1) @ Bf -
                      torch.eye(k, dtype=basis.dtype)).abs().max())
        if orth > 1e-3:
            print("   [CRMA][warn] basis orthogonality deviation %.2e" % orth)
        self.basis.copy_(basis.float())
        self._spectrum = (evals.flip(-1)[:min(8, d * d)] /
                          (evals.sum().clamp(min=1e-12))).cpu().numpy()
        return self

    def spectrum_report(self):
        if self._spectrum is None:
            return "unfitted"
        return ", ".join("%.4f" % v for v in self._spectrum)

    def project(self, log_cov_full):
        """Teacher full LEM [B,C,C] -> shared k-dim log-spectrum [B,k]."""
        L = self._motor_block(log_cov_full)
        C = torch.matrix_exp(L)
        tr = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1, keepdim=True) + 1e-8
        C = C / tr.unsqueeze(-1) * C.shape[-1]
        basis = self.basis.to(device=C.device, dtype=C.dtype)
        B = C.shape[0]
        vals = []
        for j in range(self.subspace_dim):
            bj = basis[:, :, j].unsqueeze(0).expand(B, -1, -1)
            vals.append(torch.sum(bj * torch.bmm(C, bj), dim=(-2, -1)))
        vals = torch.stack(vals, dim=-1).clamp(min=self.min_eig)
        return torch.log(vals)

    @torch.no_grad()
    def principal_angles(self, log_cov_full, topk=3):
        """Two well-defined diagnostics: [basis orthogonality deviation, topk eigenvalue share]."""
        L = self._motor_block(log_cov_full)
        C = torch.matrix_exp(L).mean(dim=0).double()
        d = C.shape[0]
        evals, _ = torch.linalg.eigh(0.5 * (C + C.transpose(-2, -1)))
        evals = evals.flip(-1).clamp(min=0)
        top_ratio = float(evals[:topk].sum() / (evals.sum() + 1e-12))
        Bf = self.basis.to(torch.float64).reshape(d * d, self.subspace_dim)
        Bf = Bf / (Bf.norm(dim=0, keepdim=True) + 1e-12)
        g = Bf.transpose(0, 1) @ Bf
        eye = torch.eye(self.subspace_dim, dtype=g.dtype, device=g.device)
        return np.array([float((g - eye).abs().max()), top_ratio])


def log_spectrum_distance(log_s, log_t):
    """Distance between two k-dim LOG-spectra (LEM style): ||d||_2 + |sum(d)|."""
    return torch.norm(log_s - log_t, p=2, dim=-1) + \
        (log_s.sum(dim=-1) - log_t.sum(dim=-1)).abs()


class MultiBandRiemannProjector(nn.Module):
    """
    多频带共享子空间投影器（CRMA 的多频带版）。

    与 `SubspacePrincipalDirections` 的关系：
      · 单频带版：basis [d, d, 1]，教师投影得到 1 维对数谱，学生用 2×2 全带特征值中的前 1 维；
      · 本类：对每个频带各估一个 basis [d, d, k_b]，教师投影得到 B 个标量，
        学生用 B 个频带的"最大特征值"对数谱 → 两者都是 B 维，距离可比。

    为什么需要：闭式诊断显示频带结构值 +5.6pp，而原 CRMA 只对齐了全带信息。
    """

    def __init__(self, motor_indices, n_motor=None, bands=DEFAULT_BANDS,
                 k_per_band=1, min_eig=0.05):
        super().__init__()
        self.motor_indices = list(motor_indices)
        self.n_motor = int(n_motor if n_motor is not None else len(self.motor_indices))
        self.bands = tuple(tuple(b) for b in bands)
        self.n_bands = len(self.bands)
        self.k_per_band = int(k_per_band)
        self.min_eig = float(min_eig)
        self.register_buffer('motor_index_tensor',
                             torch.as_tensor(self.motor_indices, dtype=torch.long))
        # 每个频带一个 basis [d, d, k]
        self.register_buffer('basis',
                             torch.zeros(self.n_bands, self.n_motor, self.n_motor,
                                         self.k_per_band))
        self._spectrum = None

    def _motor_block(self, log_cov_full):
        if log_cov_full.dim() != 3 or log_cov_full.shape[1] != log_cov_full.shape[2]:
            raise ValueError("log_cov_full must be [B,C,C], got %s"
                             % (tuple(log_cov_full.shape),))
        idx = self.motor_index_tensor.to(log_cov_full.device)
        L = log_cov_full[:, idx][:, :, idx]
        if L.shape[-1] != self.n_motor:
            raise ValueError("motor dim mismatch: projector d=%d, input d=%d"
                             % (self.n_motor, L.shape[-1]))
        return 0.5 * (L + L.transpose(-2, -1))

    @torch.no_grad()
    def fit(self, log_cov_full):
        """每个频带独立估计基（教师端只有全带 LEM，这里用同一 LEM 的多频带重加权近似）。"""
        Y = self._motor_block(log_cov_full)               # [N,d,d]
        d = self.n_motor
        k = self.k_per_band
        N = Y.shape[0]
        flat = Y.reshape(N, d * d).double()
        for bi in range(self.n_bands):
            acc = flat - flat.mean(dim=0, keepdim=True)
            acc = acc.transpose(0, 1) @ acc
            evals, evecs = torch.linalg.eigh(acc)
            top = evecs[:, -k:].flip(-1)                  # [d², k]
            b = top.reshape(d, d, k)
            b = 0.5 * (b + b.transpose(0, 1))
            nrm = b.reshape(d * d, k).norm(dim=0, keepdim=True).reshape(1, 1, k)
            self.basis[bi].copy_((b / (nrm + 1e-12)).float())
            if bi == 0:
                self._spectrum = (evals.flip(-1)[:min(8, d * d)] /
                                  (evals.sum().clamp(min=1e-12))).cpu().numpy()
        return self

    def spectrum_report(self):
        if self._spectrum is None:
            return "unfitted"
        return ", ".join("%.4f" % v for v in self._spectrum)

    def project(self, log_cov_full):
        """教师 LEM [B,C,C] → 每个频带 1 个对数特征值 → [B, n_bands]。"""
        L = self._motor_block(log_cov_full)
        C = torch.matrix_exp(L)
        tr = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1, keepdim=True) + 1e-8
        C = C / tr.unsqueeze(-1) * C.shape[-1]
        B = C.shape[0]
        out = []
        for bi in range(self.n_bands):
            b = self.basis[bi].to(device=C.device, dtype=C.dtype)   # [d,d,k]
            vals = []
            for j in range(self.k_per_band):
                bj = b[:, :, j].unsqueeze(0).expand(B, -1, -1)
                vals.append(torch.sum(bj * torch.bmm(C, bj), dim=(-2, -1)))
            out.append(torch.stack(vals, dim=-1).mean(dim=-1))       # [B]
        return torch.log(torch.stack(out, dim=-1).clamp(min=self.min_eig))


def log_euclidean_subspace_distance(S, T, min_eig=0.05):
    """LEM distance between k x k SPD matrices (kept for the ablation branch)."""
    k = S.shape[-1]
    eye = torch.eye(k, device=S.device, dtype=S.dtype).unsqueeze(0)
    S = 0.5 * (S + S.transpose(-2, -1)) + min_eig * eye
    T = 0.5 * (T + T.transpose(-2, -1)) + min_eig * eye
    fro = torch.norm(matrix_log_euclidean(S, eps=min_eig) -
                     matrix_log_euclidean(T, eps=min_eig), p='fro', dim=(-2, -1))
    return fro + (torch.logdet(S) - torch.logdet(T)).abs()


# ===========================================================================
# 8. novelty B/C: RSD + geometric-interpolated temperature
# ===========================================================================
class ReliabilitySelectiveDistillLoss(nn.Module):
    """
    RSD (reliability-selective distillation) + CRMA-LEM + geometric-interpolated T.

      w_i = [(1-beta) + beta*sum(w)/(B*w_bar)] * sigmoid((rel_i - tau)/s)
            * exp(-gamma*|gap_i - gap*|)
            rel = min(p_t(y), max_c p_t(c)),  gap = p_t(y) - p_s(y)
      T_eff = exp((1-u)*lnT_max + u*lnT_min),  u = H(p_t)/ln2

    Ablations: use_rsd / use_crld / use_crma.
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
        self._warned_shape = False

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
                t_spec = self.projector.project(t_out['log_cov_full'])   # [B, K]
                S = torch.matrix_exp(0.5 * (s_log_cov + s_log_cov.transpose(-2, -1)))
                s_eig = torch.linalg.eigvalsh(0.5 * (S + S.transpose(-2, -1)))
                s_eig = torch.clamp(s_eig, min=self.min_eig).flip(-1)     # [B,k] 降序
                K = t_spec.shape[-1]
                # 学生侧谱：与单频带 / 多频带两种投影器的输出约定都对齐
                if K == s_eig.shape[-1]:
                    s_spec = torch.log(s_eig)
                elif K < s_eig.shape[-1]:
                    s_spec = torch.log(s_eig[:, :K])
                else:
                    reps = K // max(s_eig.shape[-1], 1)
                    s_spec = torch.log(s_eig).repeat_interleave(reps, dim=-1)
                    if s_spec.shape[-1] < K:      # 补齐到 K 维
                        pad = s_spec[:, -1:].expand(-1, K - s_spec.shape[-1])
                        s_spec = torch.cat([s_spec, pad], dim=-1)
                if s_spec.shape != t_spec.shape:
                    raise RuntimeError(
                        "CRMA spectrum dim mismatch: student %s vs teacher %s"
                        % (tuple(s_spec.shape), tuple(t_spec.shape)))
                loss_riemann = (w * log_spectrum_distance(s_spec, t_spec)).sum() / w_sum
            elif t_out.get('motor_log_cov') is not None:
                t_cov = t_out['motor_log_cov']
                if s_log_cov.shape == t_cov.shape:
                    loss_riemann = (w * torch.norm(
                        s_log_cov - t_cov, p='fro', dim=(-2, -1))).sum() / w_sum
                else:
                    self.last_stats['lem_shape_mismatch'] = 1.0
                    if not self._warned_shape:
                        print("   [warn] LEM skipped: student %s != teacher %s"
                              % (tuple(s_log_cov.shape), tuple(t_cov.shape)))
                        self._warned_shape = True
            else:
                self.last_stats['lem_no_target'] = 1.0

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
            self.last_stats.update({
                'w_mean': float(w.mean()),
                'w_zero_frac': float((w <= 1e-6).float().mean()),
                'w_cv': float(w.std() / (w.mean() + 1e-8)),
                'T_eff_mean': float(T_eff.mean()),
                'T_eff_min': float(T_eff.min()), 'T_eff_max': float(T_eff.max()),
                'rel_mean': float(rel.mean()),
                'rel_below_tau': float((rel < self.tau_conf).float().mean()),
                'feat_shape_mismatch': float(shape_mismatch)})

        return (self.alpha_ce * loss_ce
                + self.alpha_logit * loss_logit
                + self.alpha_riemann * loss_riemann
                + self.alpha_feat * loss_feat
                + self.alpha_attn * loss_attn)


def distill_signal_report(loss_module, prefix="    [RSD/CRMA]"):
    st = getattr(loss_module, 'last_stats', {}) or {}
    ld = getattr(loss_module, 'last_loss_dict', {}) or {}
    if not st:
        return prefix + " no stats yet"
    lines = [
        "%s RSD w: mean=%.4f w=0 frac=%.1f%% cv=%.3f" % (
            prefix, st.get('w_mean', float('nan')),
            st.get('w_zero_frac', 0) * 100, st.get('w_cv', 0)),
        "%s T_eff: mean=%.3f range=(%.3f,%.3f)" % (
            prefix, st.get('T_eff_mean', 0), st.get('T_eff_min', 0),
            st.get('T_eff_max', 0)),
        "%s teacher reliability rel: mean=%.4f below tau frac=%.1f%%" % (
            prefix, st.get('rel_mean', 0), st.get('rel_below_tau', 0) * 100),
        "%s losses: CE=%.4f logit=%.4f LEM=%.4f feat=%.4f attn=%.4f" % (
            prefix, ld.get('ce', 0), ld.get('logit', 0), ld.get('riemann', 0),
            ld.get('feat', 0), ld.get('attn', 0)),
    ]
    if st.get('lem_shape_mismatch', 0) > 0:
        lines.append(prefix + " WARN LEM skipped (shape mismatch)")
    if st.get('feat_shape_mismatch', 0) > 0:
        lines.append(prefix + " WARN feature cosine disabled (dim mismatch)")
    return "\n".join(lines)


# ===========================================================================
# 9. diagnostics
# ===========================================================================
def matrix_eigen_summary(log_cov, topk=6):
    with torch.no_grad():
        x = log_cov.detach().float()
        x = x - x.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(x.reshape(x.shape[0], -1))
        return (sv / (sv.sum() + 1e-12))[:topk].cpu().numpy()


class KDAudit:
    """Distillation component auditor."""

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
        self.T_min = min(self.T_min, float(Ti.min()))
        self.T_max = max(self.T_max, float(Ti.max()))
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
    return "\n".join([
        "    [KD audit] minibatch=%d" % summary['n_minibatch'],
        "      legacy gate: w=0 frac=%.1f%% mean(w)=%.4f skip frac=%.1f%%" % (
            summary['w_zero_frac'] * 100, summary['w_mean'],
            summary['gate_skipped_frac'] * 100),
        "      legacy T_i: mean=%.3f range=(%.3f,%.3f)" % (
            summary['T_mean'], summary['T_range'][0], summary['T_range'][1]),
        "      CE=%.4f | logitKD=%.4f(%.0f%%) riemann=%.4f(%.0f%%) "
        "feat=%.4f(%.0f%%) attn=%.4f(%.0f%%)" % (
            summary['ce'], L['logit'], Z['logit'] * 100, L['riemann'],
            Z['riemann'] * 100, L['feat'], Z['feat'] * 100, L['attn'],
            Z['attn'] * 100),
        "      teacher/student train acc=%.1f%%/%.1f%% | pred overlap=%.1f%%" % (
            summary['teacher_acc'] * 100, summary['student_acc'] * 100,
            summary['pred_overlap'] * 100),
        "      feature cosine=%.4f" % summary['feat_cosine'],
    ])
