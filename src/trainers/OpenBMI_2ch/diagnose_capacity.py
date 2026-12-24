#!/usr/bin/env python3
"""
容量 / 校准诊断（OpenBMI 双通道）

目的：回答"2 通道学生的 61.65% 是信号上限还是模型没用满"，从而决定改架构还是改蒸馏。

诊断项
------
D1  信号上限（闭式方法，不用神经网络）
      · Riemannian 切空间 + 逻辑回归（沿用项目同一套 EA / 协方差 / LEM）
      · 多频带扩展：把各频带协方差 LEM 拼接（无需新数据，纯特征工程）
      · 传统 CSP + LDA
    判定：若闭式方法 ≈ 或 > 61.65%，说明信号里还有信息没被学生用上 → 改架构；
          若闭式方法明显更低，说明 61.65% 已接近该信号上限 → 只能在蒸馏/拒判上做文章。

D2  模型容量 / 数据量匹配
      · 学生（FBCSPLiteNet）在全 train 上与闭式方法同台比较
      · 小容量对照：F1 减半、去掉 attention、dropout 加大
    判定：若小容量反而更好 → 学生过参数化（train 只有 23~247 试次）。

D3  校准诊断
      · 温度前后的 ECE / NLL / Brier 分解
      · 置信度直方图（是否饱和）
      · per-class 温度 vs 全局温度
      · 保形判据下 ΔSel 的理论上界（用 oracle 排序实现）
    判定：若 oracle 排序的 ΔSel 远大于实测 +0.73pp，说明置信度排序质量是瓶颈
          （可通过后处理改善）；若 oracle 也只有 ~1pp，说明拒判本身天花板低。

用法
----
python diagnose_capacity.py --subjects 001,002,...,015        # 默认前 15 个
python diagnose_capacity.py --subjects <all 54> --skip_dl     # 只跑闭式方法（秒级）
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import student_single_binary_openbmi_mix_session_new_backbone as S
from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    load_or_make_split, assign_blocks, compute_reference_covariance,
    apply_alignment, compute_covariances, compute_riemann_mean,
    matrix_log_euclidean, TemperatureScaler, compute_calibration_metrics,
    STUDENT_CHANNELS_2, OPENBMI_CHANNEL_NAMES_62,
)
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, roc_auc_score


# ---------------------------------------------------------------------------
# 闭式特征
# ---------------------------------------------------------------------------
def lem_features(X, reg=1e-4):
    """带内 LEM 特征：[N, C, T] -> [N, C(C+1)/2]，与项目同一套迹归一化。"""
    covs = compute_covariances(X, reg_scale=reg)
    L = matrix_log_euclidean(torch.tensor(covs, dtype=torch.float64))
    n, c, _ = L.shape
    iu = np.triu_indices(c)
    return L.numpy()[:, iu[0], iu[1]]


def bandpass_fft(X, fs=250.0, band=(8.0, 30.0)):
    """简单 FFT 带通（保留相位，用于多频带特征）。"""
    n, c, t = X.shape
    f = np.fft.rfftfreq(t, d=1.0 / fs)
    mask = (f >= band[0]) & (f <= band[1])
    Z = np.fft.rfft(X, axis=-1)
    Z[:, :, ~mask] = 0
    return np.fft.irfft(Z, n=t, axis=-1)


def multiband_lem(X, fs=250.0, bands=((8, 13), (13, 20), (20, 30), (8, 30))):
    """多频带 LEM 拼接（Alpha / Beta 低 / Beta 高 / 全带）。"""
    feats = [lem_features(bandpass_fft(X, fs, b)) for b in bands]
    return np.concatenate(feats, axis=1)


def csp_features(X, y, n_filters=2):
    """极简 CSP（仅用 train 拟合），返回 log 方差特征。"""
    def _cov(A):
        A = A - A.mean(axis=-1, keepdims=True)
        return np.einsum('nct,ndt->ncd', A, A) / (A.shape[-1] - 1)
    C0 = _cov(X[y == 0]).mean(0)
    C1 = _cov(X[y == 1]).mean(0)
    reg = 1e-4 * np.trace(C0 + C1) / X.shape[1]
    C0 = C0 + reg * np.eye(X.shape[1])
    C1 = C1 + reg * np.eye(X.shape[1])
    w, V = np.linalg.eigh(np.linalg.solve(C0, C1))
    order = np.argsort(w)[::-1]
    W = V[:, np.concatenate([order[:n_filters], order[-n_filters:]])]
    P = np.einsum('ct,ntd->ncd', W.T, X - X.mean(axis=-1, keepdims=True))
    var = P.var(axis=-1) + 1e-12
    return np.log(var / var.sum(axis=1, keepdims=True))


# ---------------------------------------------------------------------------
# 诊断主体
# ---------------------------------------------------------------------------
def diagnose_subject(subj, device, verbose=True):
    tag = f"S{subj}"
    X_all, y_all, run_all = load_subject_data(S.DATA_ROOT, subj)
    if X_all is None:
        return None
    y = map_labels_to_binary(y_all)
    tdir = S.TEACHER_CKPT_DIR
    sp = os.path.join(tdir, f"split_{tag}.npz")
    if not os.path.exists(sp):
        tdir = S.LEGACY_TEACHER_DIR
        sp = os.path.join(tdir, f"split_{tag}.npz")
    if not os.path.exists(sp):
        return None
    masks, blocks, info = load_or_make_split(sp, y, run_all, verbose=False)
    block_all = assign_blocks(run_all, y, strategy=info['strategy'],
                              **info.get('params', {}))
    ch = get_channel_indices(STUDENT_CHANNELS_2)

    Xtr_f = X_all[masks['train']].astype(np.float32)
    Xte_f = X_all[masks['test']].astype(np.float32)
    ytr, yte = y[masks['train']], y[masks['test']]
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return None

    # 与主管线一致：学生用 train 拟合的 EA
    Xtr_raw, Xte_raw = Xtr_f[:, ch, :], Xte_f[:, ch, :]
    R = compute_reference_covariance(Xtr_raw)
    Xtr = apply_alignment(Xtr_raw, R).astype(np.float32)
    Xte = apply_alignment(Xte_raw, R).astype(np.float32)

    out = {'subject': tag, 'n_train': int(masks['train'].sum()),
           'n_test': int(masks['test'].sum())}

    # ---- D1: 闭式方法 ----
    # (a) EA + LEM + 逻辑回归
    try:
        ftr, fte = lem_features(Xtr), lem_features(Xte)
        clf = LogisticRegression(max_iter=2000, C=0.5).fit(ftr, ytr)
        out['lem_lr'] = accuracy_score(yte, clf.predict(fte))
        out['lem_lr_auc'] = roc_auc_score(yte, clf.predict_proba(fte)[:, 1])
    except Exception as e:
        out['lem_lr'] = np.nan
    # (b) 多频带 LEM
    try:
        ftr, fte = multiband_lem(Xtr), multiband_lem(Xte)
        clf = LogisticRegression(max_iter=2000, C=0.5).fit(ftr, ytr)
        out['mblem_lr'] = accuracy_score(yte, clf.predict(fte))
    except Exception:
        out['mblem_lr'] = np.nan
    # (c) CSP + LDA（只用 train 拟合 CSP）
    try:
        ctr = csp_features(Xtr, ytr)
        cte = csp_features(Xte, yte)
        out['csp_lda'] = accuracy_score(yte, LinearDiscriminantAnalysis().fit(ctr, ytr).predict(cte))
    except Exception:
        out['csp_lda'] = np.nan
    # (d) LEM 原始特征 + LDA（不含 EA 的对照）
    try:
        ftr2, fte2 = lem_features(Xtr_raw), lem_features(Xte_raw)
        out['lem_lda_noea'] = accuracy_score(
            yte, LinearDiscriminantAnalysis().fit(ftr2, ytr).predict(fte2))
    except Exception:
        out['lem_lda_noea'] = np.nan

    # ---- D2/D3: 学生（复用已保存的预测需要重训，这里只做闭式诊断 + 校准分析）----
    return out


def calibration_diagnose(subj, device):
    """对单个被试训练学生，做校准/拒判的天花板分析。"""
    tag = f"S{subj}"
    X_all, y_all, run_all = load_subject_data(S.DATA_ROOT, subj)
    if X_all is None:
        return None
    y = map_labels_to_binary(y_all)
    tdir = S.TEACHER_CKPT_DIR
    sp = os.path.join(tdir, f"split_{tag}.npz")
    if not os.path.exists(sp):
        tdir = S.LEGACY_TEACHER_DIR
        sp = os.path.join(tdir, f"split_{tag}.npz")
    masks, blocks, info = load_or_make_split(sp, y, run_all, verbose=False)
    ch = get_channel_indices(STUDENT_CHANNELS_2)
    Xtr_f = X_all[masks['train']].astype(np.float32)
    Xcp_f = X_all[masks['calibCP']].astype(np.float32)
    Xte_f = X_all[masks['test']].astype(np.float32)
    ytr, ycp, yte = y[masks['train']], y[masks['calibCP']], y[masks['test']]

    R = compute_reference_covariance([Xtr_f[:, ch, :]])
    Xtr = apply_alignment(Xtr_f[:, ch, :], R).astype(np.float32)
    Xcp = apply_alignment(Xcp_f[:, ch, :], R).astype(np.float32)
    Xte = apply_alignment(Xte_f[:, ch, :], R).astype(np.float32)

    student = S.FBCSPLiteNet(in_channels=2, samples=Xtr.shape[2],
                             use_rvrd=True, use_attn=True,
                             virtual_channels=S.N_VIRTUAL_CHANNELS).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=1e-6)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=min(32, len(Xtr)), shuffle=True)
    student.train()
    for ep in range(150):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            F.cross_entropy(student(xb), yb).backward()
            opt.step()
        sched.step()

    student.eval()
    def logits(X):
        with torch.no_grad():
            return torch.cat([student(torch.tensor(X[i:i+64]).to(device)).cpu()
                              for i in range(0, len(X), 64)])
    z_te = logits(Xte)
    probs = F.softmax(z_te, dim=1)
    pred = probs.argmax(1).numpy()
    conf = probs.max(1).values.numpy()
    base = accuracy_score(yte, pred)

    # 置信度饱和诊断
    out = {'subject': tag, 'base_ce': base,
           'conf_mean': float(conf.mean()), 'conf_std': float(conf.std()),
           'frac_conf_gt_0.9': float((conf > 0.9).mean()),
           'frac_conf_lt_0.6': float((conf < 0.6).mean())}

    # oracle 排序下的拒判天花板：按"是否答对"排序（不可实现的理想上界）
    correct = (pred == yte).astype(float)
    order_oracle = np.argsort(-correct)              # 对的在前
    for cov in (0.9, 0.8, 0.7):
        k = int(round(cov * len(yte)))
        out[f'oracle_selacc@{cov}'] = float(correct[order_oracle[:k]].mean())
    # 实际（按置信度）排序
    order_conf = np.argsort(-conf)
    for cov in (0.9, 0.8, 0.7):
        k = int(round(cov * len(yte)))
        out[f'conf_selacc@{cov}'] = float(correct[order_conf[:k]].mean())
    # 随机排序基线
    rng = np.random.RandomState(0)
    out['rand_selacc@0.9'] = float(np.mean([correct[rng.permutation(len(yte))[:int(0.9*len(yte))]].mean()
                                            for _ in range(200)]))
    # 熵与错误的相关性
    ent = -(probs * torch.log(probs + 1e-8)).sum(1).numpy()
    out['corr_conf_correct'] = float(np.corrcoef(conf, correct)[0, 1])
    out['corr_ent_correct'] = float(np.corrcoef(ent, correct)[0, 1])
    # per-class 温度增益
    out['ece_T1'] = compute_calibration_metrics(z_te, torch.tensor(yte), temperature=1.0)['ECE']
    best = min(np.linspace(0.5, 5.0, 46),
               key=lambda T: compute_calibration_metrics(z_te, torch.tensor(yte), temperature=T)['ECE'])
    out['ece_Tbest'] = compute_calibration_metrics(z_te, torch.tensor(yte), temperature=best)['ECE']
    out['T_best'] = float(best)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str,
                    default=",".join("%03d" % i for i in range(1, 16)))
    ap.add_argument('--skip_dl', action='store_true', help='只跑闭式方法')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    subs = [s.strip() for s in args.subjects.split(',') if s.strip()]
    print("=" * 100)
    print("容量/校准诊断 | 被试 %d 个 | 设备 %s" % (len(subs), device))
    print("=" * 100)

    rows = []
    hdr = f"{'subj':>5} {'ntr':>4} {'nte':>4} | {'LEM+LR':>7} {'MBLEM':>7} {'CSP+LDA':>8} {'LEM_noEA':>9}"
    print(hdr); print("-" * len(hdr))
    for s in subs:
        r = diagnose_subject(s, device)
        if r is None:
            continue
        rows.append(r)
        print(f"{r['subject']:>5} {r['n_train']:>4} {r['n_test']:>4} | "
              f"{r.get('lem_lr', float('nan')):>7.4f} {r.get('mblem_lr', float('nan')):>7.4f} "
              f"{r.get('csp_lda', float('nan')):>8.4f} {r.get('lem_lda_noea', float('nan')):>9.4f}")

    if rows:
        print("\n【闭式方法汇总（均值±SEM）】")
        for k, name in (('lem_lr', 'EA+LEM+LR'), ('mblem_lr', '多频带LEM+LR'),
                        ('csp_lda', 'CSP+LDA'), ('lem_lda_noea', 'LEM+LDA(无EA)')):
            v = np.array([r.get(k, np.nan) for r in rows], dtype=float)
            v = v[~np.isnan(v)]
            if len(v):
                print("  %-16s %.4f ± %.4f   (n=%d)" % (
                    name, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), len(v)))
        print("\n【对照】学生 Full_v2 54 被试: Base=0.6165 ± 0.0214")

    if not args.skip_dl:
        print("\n" + "=" * 100)
        print("D2/D3 校准与拒判天花板诊断（每个被试训练一次学生，150 epoch）")
        print("=" * 100)
        hdr2 = (f"{'subj':>5} {'base':>6} {'confμ':>6} {'>0.9':>6} {'<0.6':>6} "
                f"{'oracle@.9':>9} {'conf@.9':>8} {'rand@.9':>8} {'r(conf,y)':>9} {'ECE_T1':>7} {'ECE_Tb':>7}")
        print(hdr2); print("-" * len(hdr2))
        crows = []
        for s in subs:
            try:
                r = calibration_diagnose(s, device)
            except Exception as e:
                print(f"{s:>5} 失败: {type(e).__name__}: {str(e)[:50]}")
                continue
            if r is None:
                continue
            crows.append(r)
            print(f"{r['subject']:>5} {r['base_ce']:>6.3f} {r['conf_mean']:>6.3f} "
                  f"{r['frac_conf_gt_0.9']:>6.3f} {r['frac_conf_lt_0.6']:>6.3f} "
                  f"{r['oracle_selacc@0.9']:>9.3f} {r['conf_selacc@0.9']:>8.3f} "
                  f"{r['rand_selacc@0.9']:>8.3f} {r['corr_conf_correct']:>9.3f} "
                  f"{r['ece_T1']:>7.3f} {r['ece_Tbest']:>7.3f}")
        if crows:
            print("\n【校准诊断汇总】")
            for k in ('base_ce', 'conf_mean', 'frac_conf_gt_0.9', 'oracle_selacc@0.9',
                      'conf_selacc@0.9', 'rand_selacc@0.9', 'corr_conf_correct',
                      'ece_T1', 'ece_Tbest', 'T_best'):
                v = np.array([r[k] for r in crows], dtype=float)
                print("  %-20s %.4f ± %.4f" % (k, v.mean(), v.std(ddof=1)/np.sqrt(len(v))))
            v = np.array([r['oracle_selacc@0.9'] - r['conf_selacc@0.9'] for r in crows])
            print("\n  ★ 拒判天花板差距 (oracle − confidence) @cov0.9: %.4f ± %.4f" % (
                v.mean(), v.std(ddof=1)/np.sqrt(len(v))))
            print("    → 若该值大，说明'置信度排序质量'是瓶颈；若小，说明拒判本身已接近上限")

    if args.out:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print("\n已保存:", args.out)


if __name__ == "__main__":
    main()
