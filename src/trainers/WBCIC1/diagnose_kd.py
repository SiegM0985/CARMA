#!/usr/bin/env python3
"""
第 0 步诊断脚本 —— 用可复现的数值证据确认三组实验"蒸馏空转 / 覆盖率崩坏"的根因。

覆盖 5 项独立诊断（全部只读，不修改任何已有产物）：

  D1  原始 2 通道 4 路划分规模            —— 暴露 calib/test 样本量过小
  D2  教师级 margin 硬门控饱和统计         —— 证明 w=1[t_pred=y]·max(0,Δp) 大面积归零
  D3  CRLD 动态温度与 KD 梯度尺度           —— 证明 T_i∈[2,3.39] 且乘 T_i² 后梯度随 T_i 单调放大
  D4  RVRD 秩亏（rank-2 瓶颈）             —— 证明 2→6 线性升维的协方差秩 ≤2，LEM 残差不可达
  D5  共形覆盖率在 calibCP / test 之间的迁移 —— 证明"名义 90% 实测 39%"是分布错配

用法：
  python diagnose_kd.py --mode all --subjects 001,007,025
  python diagnose_kd.py --mode d2,d5 --subjects 003
"""

import os
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from wbcic_utils_new_backbone import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    compute_reference_covariance, apply_alignment,
    load_split_5way, matrix_log_euclidean, set_seed,
    compute_aurc_from_score, MondrianConformalRejector
)

DATA_ROOT = r"D:\Coding\WBCIC"
TEACHER_CKPT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_rev2_teacher_58ch"
# 若还没跑 rev2 教师，可用旧目录做诊断（只读取 split 与 ckpt）：
LEGACY_TEACHER_DIRS = [
    r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\WBCIC_new_backbone_teacher1",
]

STUDENT_CHANNELS = ['C3', 'C4']
MOTOR_CHANNELS_6 = ['FC3', 'C3', 'CP3', 'FC4', 'C4', 'CP4']


def resolve_teacher_dir(subj_tag, preferred):
    if os.path.exists(os.path.join(preferred, f"split_{subj_tag}.npz")):
        return preferred
    for d in LEGACY_TEACHER_DIRS:
        if os.path.exists(os.path.join(d, f"split_{subj_tag}.npz")):
            return d
    return None


def load_subject_bundle(subj, teacher_dir_pref):
    subj_tag = f"sub-{subj}"
    X_all, y_all, run_all = load_subject_data(DATA_ROOT, subj)
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    tdir = resolve_teacher_dir(subj_tag, teacher_dir_pref)
    if tdir is None:
        print(f"   [skip] {subj_tag}: 找不到任何 split 文件")
        return None

    blocks, _src = load_split_5way(os.path.join(tdir, f"split_{subj_tag}.npz"), verbose=True)
    masks = {k: np.isin(run_all, v) for k, v in blocks.items()}

    bundle = {
        'subj_tag': subj_tag, 'teacher_dir': tdir,
        'X_all': X_all, 'y_all': y_all, 'run_all': run_all,
        'blocks': blocks, 'masks': masks,
        'ckpt': os.path.join(tdir, f"teacher_best_{subj_tag}_binary.pth"),
    }
    return bundle


# ---------------------------------------------------------------------------
# D1 划分规模
# ---------------------------------------------------------------------------
def diag_split_sizes(b):
    print(f"\n  D1 · 划分规模 ({b['subj_tag']})")
    y, m = b['y_all'], b['masks']
    total = len(y)
    print(f"     总试次 {total} | 唯一 block 数 {len(np.unique(b['run_all']))}")
    rows = []
    for k in ['train', 'val', 'calibT', 'calibCP', 'test']:
        n = int(m[k].sum())
        if n == 0:
            print(f"     {k:8s}: 空")
            rows.append((k, 0, 0, 0))
            continue
        c0 = int((y[m[k]] == 0).sum())
        c1 = int((y[m[k]] == 1).sum())
        print(f"     {k:8s}: {n:4d} trial ({n/total*100:5.1f}%) | 类分布 {c0}/{c1}")
        rows.append((k, n, c0, c1))
    n_cp0 = rows[3][2] if len(rows) > 3 else 0
    n_cp1 = rows[3][3] if len(rows) > 3 else 0
    if min(n_cp0, n_cp1) < 30:
        print(f"     ⚠️ calibCP 每类仅 {n_cp0}/{n_cp1} trial —— "
              f"分位数阈值(0.90)的标准误约 {np.sqrt(0.9*0.1/min(max(n_cp0,1),max(n_cp1,1))):.3f}，"
              f"覆盖率会剧烈抖动。")
    return rows


# ---------------------------------------------------------------------------
# D2 + D3：教师级 margin 门控与 CRLD 温度（只需教师前向，无需训练学生）
# ---------------------------------------------------------------------------
@torch.no_grad()
def diag_margin_and_temperature(b, device, max_trials=600, batch_size=128):
    print(f"\n  D2/D3 · margin 硬门控与 CRLD 温度 ({b['subj_tag']})")
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None

    from teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
    from wbcic_utils_new_backbone import compute_covariances, compute_riemann_mean

    X_train = b['X_all'][b['masks']['train']].astype(np.float32)
    y_train = b['y_all'][b['masks']['train']]
    if len(X_train) > max_trials:
        idx = np.random.RandomState(0).choice(len(X_train), max_trials, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    teacher = RiemannEEGConformerTeacher(n_chans=58).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    C_ref = compute_riemann_mean(compute_covariances(X_train))
    teacher.tsm.set_reference(C_ref)

    loader = DataLoader(TensorDataset(torch.tensor(X_train),
                                      torch.tensor(y_train, dtype=torch.long)),
                        batch_size=batch_size, shuffle=False)

    # 学生侧：用一个"已收敛的学生"不可得，这里用两种代理刻画 gate 的结构性饱和：
    #   proxy A (乐观): p_s = 教师预测概率打 0.95 折（假设学生只比教师差一点）
    #   proxy B (保守): p_s = 0.5（学生完全没学到）
    # 真实门控介于两者之间；只要 A 都大面积归零，就说明门控结构上必然失效。
    stats = {'n': 0, 'w_zero_A': 0.0, 'w_zero_B': 0.0,
             'w_mean_A': 0.0, 'w_mean_B': 0.0,
             'gate_skip_A': 0, 'gate_skip_B': 0,
             't_acc': 0.0, 'T_mean': 0.0, 'T_min': 1e9, 'T_max': -1e9,
             'pt_y_mean': 0.0, 'pt_y_p10': [], 'pt_y_p90': [],
             'grad_scale_mean': 0.0, 'entropy_mean': 0.0}

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        t_logits = teacher(x)
        t_probs = F.softmax(t_logits, dim=1)
        b_idx = torch.arange(y.size(0), device=device)
        pt = t_probs[b_idx, y]
        t_pred = t_probs.argmax(dim=1)
        correct = (t_pred == y).float()

        stats['n'] += 1
        stats['t_acc'] += float(correct.mean())
        stats['pt_y_mean'] += float(pt.mean())
        stats['pt_y_p10'].append(float(torch.quantile(pt, 0.10)))
        stats['pt_y_p90'].append(float(torch.quantile(pt, 0.90)))

        for tag, ps in (('A', torch.clamp(pt * 0.95, max=1.0)), ('B', torch.full_like(pt, 0.5))):
            margin = torch.clamp(pt - ps, min=0.0)
            w = correct * margin
            stats[f'w_zero_{tag}'] += float((w <= 1e-8).float().mean())
            stats[f'w_mean_{tag}'] += float(w.mean())
            if float(w.sum()) <= 1e-6:
                stats[f'gate_skip_{tag}'] += 1

        ent = -(t_probs * torch.log(t_probs + 1e-8)).sum(dim=1)
        Ti = 2.0 * (1.0 + ent)
        stats['T_mean'] += float(Ti.mean())
        stats['T_min'] = min(stats['T_min'], float(Ti.min()))
        stats['T_max'] = max(stats['T_max'], float(Ti.max()))
        stats['entropy_mean'] += float(ent.mean())
        # CRLD 实际送进 KD 的梯度尺度：kl_per 已含 1/T^2，再乘 T^2 => 有效尺度 ∝ T^2
        stats['grad_scale_mean'] += float((Ti ** 2).mean())

    n = max(stats['n'], 1)
    p10 = float(np.mean(stats['pt_y_p10']))
    p90 = float(np.mean(stats['pt_y_p90']))
    print(f"     教师训练集准确率 {stats['t_acc']/n*100:.1f}% | "
          f"p_t(y): mean={stats['pt_y_mean']/n:.4f}, p10={p10:.4f}, p90={p90:.4f}")
    for tag, name in (('A', '乐观代理 p_s=0.95·p_t'), ('B', '保守代理 p_s=0.5')):
        print(f"     门控[{name}] w=0 比例={stats[f'w_zero_{tag}']/n*100:5.1f}% | "
              f"mean(w)={stats[f'w_mean_{tag}']/n:.5f} | "
              f"整体跳过 minibatch 比例={stats[f'gate_skip_{tag}']/n*100:5.1f}%")
    print(f"     CRLD: 归一化熵 mean={stats['entropy_mean']/n:.4f} (上限 ln2={np.log(2):.4f}) | "
          f"T_i mean={stats['T_mean']/n:.3f} range=({stats['T_min']:.3f},{stats['T_max']:.3f})")
    print(f"     KD 有效梯度尺度 T_i^2 mean={stats['grad_scale_mean']/n:.3f} "
          f"(固定温度基线 T=2 时为 4.000 → 相对放大 {stats['grad_scale_mean']/n/4.0:.2f}×)")
    if stats['w_zero_A'] / n > 0.5:
        print("     ⚠️ 结论：即使学生只比教师差 5%，门控也已 >50% 归零 —— "
              "KD 会随训练推进整体关闭（与消融无效一致）。")
    return stats


# ---------------------------------------------------------------------------
# D4：RVRD 秩亏
# ---------------------------------------------------------------------------
@torch.no_grad()
def diag_rvrd_rank(b, device, max_trials=384, batch_size=128, virtual_channels=6):
    print(f"\n  D4 · RVRD 秩亏 ({b['subj_tag']})")
    from teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
    from wbcic_utils_new_backbone import compute_covariances, compute_riemann_mean
    from student_single_binary_new_backbone_wo_EA import VirtualRiemannAdapter

    ch_stu = get_channel_indices(STUDENT_CHANNELS)
    ch_mot = get_channel_indices(MOTOR_CHANNELS_6)

    X_train_full = b['X_all'][b['masks']['train']].astype(np.float32)
    if len(X_train_full) > max_trials:
        idx = np.random.RandomState(0).choice(len(X_train_full), max_trials, replace=False)
        X_train_full = X_train_full[idx]

    X_train_sub_raw = X_train_full[:, ch_stu, :]
    R = compute_reference_covariance(X_train_sub_raw)
    X_train_sub = apply_alignment(X_train_sub_raw, R).astype(np.float32)

    adapter = VirtualRiemannAdapter(in_channels=2, virtual_channels=virtual_channels,
                                    debug=True).to(device)

    # 教师
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None
    teacher = RiemannEEGConformerTeacher(n_chans=58).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    C_ref = compute_riemann_mean(compute_covariances(X_train_full))
    teacher.tsm.set_reference(C_ref)

    loader = DataLoader(TensorDataset(torch.tensor(X_train_sub), torch.tensor(X_train_full)),
                        batch_size=batch_size, shuffle=False)

    s_eigs, t_eigs, eff_ranks, s_r, t_r, lem_d = [], [], [], [], [], []
    for x_sub, x_full in loader:
        x_sub, x_full = x_sub.to(device), x_full.to(device)
        s_logcov = adapter(x_sub)
        s_eig = adapter.last_debug['eig_full']
        eff_ranks.append(adapter.last_debug['eff_rank'])

        t_logcov = teacher.compute_local_motor_log_cov(x_full)
        td = torch.linalg.eigvalsh(t_logcov.double())
        td = torch.clamp(td, min=0)
        td_n = (td / (td.sum(dim=-1, keepdim=True) + 1e-12)).mean(dim=0).cpu().numpy()

        s_eigs.append(s_eig)
        t_eigs.append(td_n)
        lem_d.append(float(torch.norm(s_logcov - t_logcov, p='fro', dim=(-2, -1)).mean()))

    s_eig = np.mean(s_eigs, axis=0)
    t_eig = np.mean(t_eigs, axis=0)
    print(f"     学生虚拟通道协方差(迹归一化后)特征值占比: " +
          ", ".join(f"{v:.4f}" for v in s_eig))
    print(f"     教师 6 导联协方差(迹归一化后)特征值占比: " +
          ", ".join(f"{v:.4f}" for v in t_eig))
    print(f"     学生协方差平均有效秩(99% 能量) = {np.mean(eff_ranks):.2f} / {virtual_channels}")
    print(f"     ⚠️ 线性重建 x_rec=W·x_2ch (W∈R^{6*2}) 的协方差秩 ≤ 2，"
          f"教师满秩 6 → 存在 4 个方向上不可消除的残差。")
    print(f"     初始化时 LEM 距离 mean={np.mean(lem_d):.4f} "
          f"(这就是 RVRD 损失的不可达下界的一部分，且对 W 的梯度在零空间上恒为 0)。")
    return {'student_eig': s_eig, 'teacher_eig': t_eig, 'eff_rank': float(np.mean(eff_ranks))}


# ---------------------------------------------------------------------------
# D5：分布漂移 + 共形覆盖率迁移
# ---------------------------------------------------------------------------
@torch.no_grad()
def diag_conformal_transfer(b, device, alpha=0.10, max_trials=1200, batch_size=128):
    print(f"\n  D5 · 共形覆盖率迁移 ({b['subj_tag']})")
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None
    from teacher_single_binary_new_backbone import RiemannEEGConformerTeacher
    from wbcic_utils_new_backbone import compute_covariances, compute_riemann_mean

    ch_stu = get_channel_indices(STUDENT_CHANNELS)
    m = b['masks']
    X_cp = b['X_all'][m['calibCP']].astype(np.float32)
    y_cp = b['y_all'][m['calibCP']]
    X_te = b['X_all'][m['test']].astype(np.float32)
    y_te = b['y_all'][m['test']]

    # ---- 信号级漂移：trace 归一化后的逐导联方差比 ----
    def norm_cov_stats(X):
        Xc = X - X.mean(axis=-1, keepdims=True)
        C = np.einsum('nct,ndt->ncd', Xc, Xc) / (X.shape[2] - 1)
        tr = np.trace(C, axis1=1, axis2=2)
        Cn = C / (tr[:, None, None] + 1e-12)
        return Cn.mean(axis=0), float(np.mean(tr))

    Ccp, trcp = norm_cov_stats(X_cp)
    Cte, trte = norm_cov_stats(X_te)
    ratio = np.diag(Cte) / (np.diag(Ccp) + 1e-12)
    print(f"     信号级: calibCP 平均协方差迹={trcp:.3e} | test={trte:.3e} | "
          f"迹比={trte/(trcp+1e-12):.3f}")
    print(f"     归一化后逐导联方差比 test/calibCP (前 12 个导联): " +
          ", ".join(f"{r:.3f}" for r in ratio[:12]))
    worst = int(np.argmax(np.abs(np.log(ratio + 1e-12))))
    print(f"     最大漂移导联 idx={worst} 比值={ratio[worst]:.3f}")

    # ---- 教师 logit 级漂移 ----
    teacher = RiemannEEGConformerTeacher(n_chans=58).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(
        b['X_all'][m['train']].astype(np.float32))))

    def collect_logits(X, y):
        if len(X) > max_trials:
            idx = np.random.RandomState(0).choice(len(X), max_trials, replace=False)
            X, y = X[idx], y[idx]
        out, ys = [], []
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i + batch_size]).to(device)
            out.append(teacher(xb).cpu())
            ys.append(torch.tensor(y[i:i + batch_size]))
        return torch.cat(out), torch.cat(ys)

    z_cp, yy_cp = collect_logits(X_cp, y_cp)
    z_te, yy_te = collect_logits(X_te, y_te)

    for name, z, yy in (('calibCP', z_cp, yy_cp), ('test', z_te, yy_te)):
        p = F.softmax(z, dim=1)
        mx = p.max(dim=1).values
        acc = (p.argmax(dim=1) == yy).float().mean()
        print(f"     教师 {name:8s}: acc={acc*100:.2f}% | logit|Δ|={float((z[:,1]-z[:,0]).std()):.4f} | "
              f"maxprob mean={float(mx.mean()):.4f} p10={float(torch.quantile(mx,0.1)):.4f} "
              f"p90={float(torch.quantile(mx,0.9)):.4f}")

    # ---- 无温度的纯共形：分数 = 1 - p_true，看 calibCP 分位数迁移到 test ----
    def scores(z, yy):
        p = F.softmax(z, dim=1)
        return (1.0 - p[torch.arange(len(yy)), yy]).numpy()

    s_cp = scores(z_cp, yy_cp)
    s_te = scores(z_te, yy_te)
    q = float(np.quantile(s_cp, 1.0 - alpha))
    print(f"     纯共形(T=1, 无类条件): calibCP 的 {1-alpha:.0%} 分位阈值={q:.4f} | "
          f"calibCP 接收率={float((s_cp <= q).mean())*100:.2f}% | "
          f"test 接收率={float((s_te <= q).mean())*100:.2f}%  (名义 {1-alpha:.0%})")

    # ---- 类条件 Mondrian ----
    rej = MondrianConformalRejector(alpha=alpha, n_classes=2, mode='coverage')
    rej.fit(z_cp, yy_cp, temperature=1.0)
    _, abst_cp, C_cp = rej.predict(z_cp, temperature=1.0)
    _, abst_te, C_te = rej.predict(z_te, temperature=1.0)
    print(f"     Mondrian(类条件, coverage 模式): calibCP 接收率={1-abst_cp.mean():.2%} | "
          f"test 接收率={1-abst_te.mean():.2%}  (名义 {1-alpha:.0%})")
    print(f"     τ={rej.tau:.4f} | 标定集每类样本数={rej.diag.get('class_counts')} | "
          f"pooled={rej.use_pooled}")
    gap = (1 - abst_cp.mean()) - (1 - abst_te.mean())
    if abs(gap) > 0.15:
        print(f"     ⚠️ 结论：calibCP 与 test 的接收率相差 {gap*100:.1f} 个百分点 —— "
              f"覆盖率保证在 test 上失效，根因是标定/测试分布错配（而非模型能力）。")
    return {'calib_cov': float(1 - abst_cp.mean()), 'test_cov': float(1 - abst_te.mean()),
            'tau': rej.tau, 'gap': float(gap)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='all',
                        help='all 或逗号分隔 d1,d2,d3,d4,d5')
    parser.add_argument('--subjects', type=str, default='001,007,025')
    parser.add_argument('--teacher_dir', type=str, default=TEACHER_CKPT_DIR)
    parser.add_argument('--out_csv', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modes = {'d1', 'd2', 'd3', 'd4', 'd5'} if args.mode == 'all' else \
        {x.strip().lower() for x in args.mode.split(',') if x.strip()}

    subjects = [f"{int(s):03d}" for s in args.subjects.split(',')]
    print("=" * 90)
    print(f"🔬 WBCIC 第 0 步诊断 | 设备={device} | 模式={sorted(modes)} | 被试={subjects}")
    print("=" * 90)

    records = []
    for subj in subjects:
        print(f"\n{'─'*90}\n▶ 被试 {subj}")
        b = load_subject_bundle(subj, args.teacher_dir)
        if b is None:
            continue
        print(f"   教师目录: {b['teacher_dir']}")

        if 'd1' in modes:
            diag_split_sizes(b)
        st = None
        if modes & {'d2', 'd3'}:
            st = diag_margin_and_temperature(b, device)
        if 'd4' in modes:
            rk = diag_rvrd_rank(b, device)
            if rk:
                records.append({'subject': b['subj_tag'], 'diag': 'd4',
                                'eff_rank': rk['eff_rank']})
        if 'd5' in modes:
            ct = diag_conformal_transfer(b, device)
            if ct:
                records.append({'subject': b['subj_tag'], 'diag': 'd5', **ct})
        if st:
            records.append({'subject': b['subj_tag'], 'diag': 'd2d3',
                            'w_zero_A': st['w_zero_A'] / max(st['n'], 1),
                            'T_mean': st['T_mean'] / max(st['n'], 1),
                            'grad_scale': st['grad_scale_mean'] / max(st['n'], 1)})

        del b
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if records:
        print("\n" + "=" * 90)
        print("📋 诊断汇总")
        print("=" * 90)
        keys = sorted({k for r in records for k in r})
        print(" | ".join(keys))
        for r in records:
            print(" | ".join(str(r.get(k, ''))[:14] for k in keys))
        out = args.out_csv or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "diagnose_summary.csv")
        with open(out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(records)
        print(f"\n已保存: {out}")

    print("\n" + "=" * 90)
    print("✅ 诊断完成。判读指引：")
    print("   D2 w=0 比例高 / gate 跳过比例高  → 硬门控在结构上必然关闭 KD（消融无效的机制）")
    print("   D3 T_i 区间窄且 T_i^2 放大梯度   → CRLD 的'动态'实为弱调制 + 方向相反的缩放")
    print("   D4 有效秩≈2 且教师≈6            → RVRD 线性升维存在不可消除的秩亏残差")
    print("   D5 calibCP 与 test 接收率差 >15pp → 覆盖率崩坏源于标定/测试分布错配")
    print("=" * 90)


if __name__ == "__main__":
    main()
