#!/usr/bin/env python3
"""
第 0 步诊断脚本 (OpenBMI) —— 双通道版与 8 通道版共用。

诊断项与 WBCIC 版完全对应：
  D1  划分规模（暴露 calibCP 样本量过小 → 分位数阈值方差大）
  D2  教师级 margin 硬门控饱和统计（证明 w 大面积归零、KD 会整体关闭）
  D3  CRLD 动态温度 T_i 与 KD 有效梯度尺度 T_i^2
  D4  RVRD 秩亏（2→6 线性升维 rank ≤2，教师 6 导联满秩）
  D5  共形覆盖率在 calibCP / test 间的迁移（解释"名义 90% 实测 39%"）

用法：
  python diagnose_kd.py --subjects 001,007,025 --motor_channels 6
  python diagnose_kd.py --subjects 003 --motor_channels 8 --virtual_channels 8
"""

import os
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from bmi_utils_mix_session import (
    load_subject_data, map_labels_to_binary, get_channel_indices,
    expand_runs_to_blocks, compute_reference_covariance, apply_alignment,
    assign_blocks, BLOCK_STRATEGY, CHUNKS_PER_CLASS,
    load_split_5way, set_seed, MondrianConformalRejector,
    MOTOR_CHANNELS_6, MOTOR_CHANNELS_8, STUDENT_CHANNELS_2
)

DATA_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"
TEACHER_DIR_6 = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_teacher_62ch_6motor"
TEACHER_DIR_8 = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_rev2_teacher_62ch_8motor"
LEGACY_TEACHER_DIRS = [
    r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\OpenBMI_Teacher_new_backbone",
]
# ⚠️ 实测：legacy 目录里的权重是 8 导联电机流形版（6 导联版被覆盖过）。
#    因此本脚本默认 motor_channels=8；若你重训了 6 导联教师，请传 --motor_channels 6。
DEFAULT_MOTOR_CHANNELS = 8


def resolve_teacher_dir(subj_tag, preferred):
    if os.path.exists(os.path.join(preferred, f"split_{subj_tag}.npz")):
        return preferred
    for d in LEGACY_TEACHER_DIRS:
        if os.path.exists(os.path.join(d, f"split_{subj_tag}.npz")):
            return d
    return None


def load_subject_bundle(subj, teacher_dir_pref, data_root, trials_per_block=8,
                        block_strategy=BLOCK_STRATEGY, chunks_per_class=CHUNKS_PER_CLASS):
    subj_tag = f"S{subj}"
    try:
        X_all, y_all, run_all = load_subject_data(data_root, subj)
    except Exception as e:
        print(f"   [skip] {subj_tag} 读取失败: {e}")
        return None
    if X_all is None:
        return None
    y_all = map_labels_to_binary(y_all)

    tdir = resolve_teacher_dir(subj_tag, teacher_dir_pref)
    if tdir is None:
        print(f"   [skip] {subj_tag}: 找不到任何 split 文件（请先跑教师）")
        return None

    blocks, _src = load_split_5way(os.path.join(tdir, f"split_{subj_tag}.npz"), verbose=True)
    block_all = assign_blocks(run_all, y_all, strategy=block_strategy,
                              trials_per_block=trials_per_block,
                              chunks_per_class=chunks_per_class)
    masks = {k: np.isin(block_all, v) for k, v in blocks.items()}
    return {'subj_tag': subj_tag, 'teacher_dir': tdir, 'X_all': X_all, 'y_all': y_all,
            'run_all': run_all, 'blocks': blocks, 'masks': masks,
            'ckpt': os.path.join(tdir, f"teacher_best_{subj_tag}_binary.pth")}


# ---------------------------------------------------------------------------
def diag_split_sizes(b):
    print(f"\n  D1 · 划分规模 ({b['subj_tag']})")
    y, m = b['y_all'], b['masks']
    total = len(y)
    print(f"     总试次 {total} | 唯一 block 数 {len(np.unique(b['blocks']['train'] + b['blocks']['val'] + b['blocks']['calibT'] + b['blocks']['calibCP'] + b['blocks']['test']))}")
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
    c0, c1 = rows[3][2], rows[3][3]
    if min(c0, c1) < 30:
        print(f"     ⚠️ calibCP 每类仅 {c0}/{c1} trial — 0.90 分位数的标准误很大，"
              f"覆盖率会剧烈抖动。")
    if rows[4][1] < 60:
        print(f"     ⚠️ test 仅 {rows[4][1]} trial — 单被试指标方差极大，"
              f"必须在被试层面做 paired 统计才能看出消融差异。")
    return rows


@torch.no_grad()
def diag_margin_and_temperature(b, device, motor_channels, max_trials=600, batch_size=128):
    print(f"\n  D2/D3 · margin 硬门控与 CRLD 温度 ({b['subj_tag']})")
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None
    from teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
    from bmi_utils_mix_session import compute_covariances, compute_riemann_mean

    X_train = b['X_all'][b['masks']['train']].astype(np.float32)
    y_train = b['y_all'][b['masks']['train']]
    if len(X_train) > max_trials:
        idx = np.random.RandomState(0).choice(len(X_train), max_trials, replace=False)
        X_train, y_train = X_train[idx], y_train[idx]

    teacher = RiemannTangentConformerTeacher(
        n_chans=X_train.shape[1], input_window_samples=X_train.shape[2],
        motor_channels=motor_channels).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(X_train)))

    loader = DataLoader(TensorDataset(torch.tensor(X_train),
                                      torch.tensor(y_train, dtype=torch.long)),
                        batch_size=batch_size, shuffle=False)
    st = {'n': 0, 'w_zero_A': 0.0, 'w_zero_B': 0.0, 'w_mean_A': 0.0, 'w_mean_B': 0.0,
          'skip_A': 0, 'skip_B': 0, 'acc': 0.0, 'T_mean': 0.0, 'T_min': 1e9, 'T_max': -1e9,
          'pt_mean': 0.0, 'p10': [], 'p90': [], 'gscale': 0.0}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        tp = F.softmax(teacher(x), dim=1)
        bidx = torch.arange(y.size(0), device=device)
        pt = tp[bidx, y]
        correct = (tp.argmax(dim=1) == y).float()
        st['n'] += 1
        st['acc'] += float(correct.mean())
        st['pt_mean'] += float(pt.mean())
        st['p10'].append(float(torch.quantile(pt, 0.10)))
        st['p90'].append(float(torch.quantile(pt, 0.90)))
        for tag, ps in (('A', torch.clamp(pt * 0.95, max=1.0)),
                        ('B', torch.full_like(pt, 0.5))):
            w = correct * torch.clamp(pt - ps, min=0.0)
            st[f'w_zero_{tag}'] += float((w <= 1e-8).float().mean())
            st[f'w_mean_{tag}'] += float(w.mean())
            if float(w.sum()) <= 1e-6:
                st[f'skip_{tag}'] += 1
        ent = -(tp * torch.log(tp + 1e-8)).sum(dim=1)
        Ti = 2.0 * (1.0 + ent)
        st['T_mean'] += float(Ti.mean())
        st['T_min'] = min(st['T_min'], float(Ti.min()))
        st['T_max'] = max(st['T_max'], float(Ti.max()))
        st['gscale'] += float((Ti ** 2).mean())

    n = max(st['n'], 1)
    print(f"     教师训练集准确率 {st['acc']/n*100:.1f}% | p_t(y): mean={st['pt_mean']/n:.4f} "
          f"p10={np.mean(st['p10']):.4f} p90={np.mean(st['p90']):.4f}")
    for tag, name in (('A', '乐观代理 p_s=0.95·p_t'), ('B', '保守代理 p_s=0.5')):
        print(f"     门控[{name}] w=0={st[f'w_zero_{tag}']/n*100:5.1f}% | "
              f"mean(w)={st[f'w_mean_{tag}']/n:.5f} | 跳过比例={st[f'skip_{tag}']/n*100:5.1f}%")
    print(f"     CRLD T_i mean={st['T_mean']/n:.3f} "
          f"range=({st['T_min']:.3f},{st['T_max']:.3f}) | "
          f"梯度尺度 T_i^2 mean={st['gscale']/n:.3f} (T≡2 基线 4.000 → "
          f"{st['gscale']/n/4.0:.2f}×)")
    if st['w_zero_A'] / n > 0.5:
        print("     ⚠️ 即使学生只比教师差 5%，门控已 >50% 归零 → KD 必然整体关闭。")
    return st


@torch.no_grad()
def diag_rvrd_rank(b, device, motor_channels, virtual_channels, max_trials=384, batch_size=128):
    print(f"\n  D4 · RVRD 秩亏 ({b['subj_tag']})")
    from teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
    from bmi_utils_mix_session import compute_covariances, compute_riemann_mean
    from student_single_binary_openbmi_mix_session_new_backbone import VirtualRiemannAdapter

    n_stu = len(STUDENT_CHANNELS_2)
    ch_stu = get_channel_indices(STUDENT_CHANNELS_2)
    X_full = b['X_all'][b['masks']['train']].astype(np.float32)
    if len(X_full) > max_trials:
        idx = np.random.RandomState(0).choice(len(X_full), max_trials, replace=False)
        X_full = X_full[idx]
    X_sub_raw = X_full[:, ch_stu, :]
    R = compute_reference_covariance([X_sub_raw])
    X_sub = apply_alignment(X_sub_raw, R).astype(np.float32)

    adapter = VirtualRiemannAdapter(in_channels=n_stu, virtual_channels=virtual_channels,
                                    debug=True).to(device)
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None
    teacher = RiemannTangentConformerTeacher(
        n_chans=X_full.shape[1], input_window_samples=X_full.shape[2],
        motor_channels=motor_channels).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(X_full)))

    loader = DataLoader(TensorDataset(torch.tensor(X_sub), torch.tensor(X_full)),
                        batch_size=batch_size, shuffle=False)
    s_eigs, t_eigs, efr, lem_d = [], [], [], []
    for xs, xf in loader:
        xs, xf = xs.to(device), xf.to(device)
        s_log = adapter(xs)
        s_eigs.append(adapter.last_debug['eig_full'])
        efr.append(adapter.last_debug['eff_rank'])
        t_log = teacher.compute_local_motor_log_cov(xf)
        td = torch.clamp(torch.linalg.eigvalsh(t_log.double()), min=0)
        t_eigs.append((td / (td.sum(dim=-1, keepdim=True) + 1e-12)).mean(dim=0).cpu().numpy())
        lem_d.append(float(torch.norm(s_log - t_log, p='fro', dim=(-2, -1)).mean()))

    s_eig, t_eig = np.mean(s_eigs, axis=0), np.mean(t_eigs, axis=0)
    print("     学生(迹归一化)特征值占比: " + ", ".join(f"{v:.4f}" for v in s_eig))
    print("     教师局部导联特征值占比:   " + ", ".join(f"{v:.4f}" for v in t_eig))
    print(f"     学生协方差平均有效秩 = {np.mean(efr):.2f} / {virtual_channels}")
    print(f"     ⚠️ 线性重建 x_rec=W·x (W∈R^{{{virtual_channels}×{n_stu}}}) 的协方差秩 ≤ {n_stu}，"
          f"教师为 {len(motor_channels)} → 存在不可消除的残差方向。")
    print(f"     初始化 LEM 距离 mean={np.mean(lem_d):.4f}")
    return {'eff_rank': float(np.mean(efr)), 'lem_dist': float(np.mean(lem_d))}


@torch.no_grad()
def diag_conformal_transfer(b, device, motor_channels, alpha=0.10, max_trials=1200,
                            batch_size=128):
    print(f"\n  D5 · 共形覆盖率迁移 ({b['subj_tag']})")
    if not os.path.exists(b['ckpt']):
        print(f"     [skip] 找不到教师权重: {b['ckpt']}")
        return None
    from teacher_single_binary_openbmi_mix_session_new_backbone import RiemannTangentConformerTeacher
    from bmi_utils_mix_session import compute_covariances, compute_riemann_mean

    m = b['masks']
    X_cp, y_cp = b['X_all'][m['calibCP']].astype(np.float32), b['y_all'][m['calibCP']]
    X_te, y_te = b['X_all'][m['test']].astype(np.float32), b['y_all'][m['test']]

    def norm_cov_stats(X):
        Xc = X - X.mean(axis=-1, keepdims=True)
        C = np.einsum('nct,ndt->ncd', Xc, Xc) / (X.shape[2] - 1)
        tr = np.trace(C, axis1=1, axis2=2)
        return (C / (tr[:, None, None] + 1e-12)).mean(axis=0), float(np.mean(tr))

    Ccp, trcp = norm_cov_stats(X_cp)
    Cte, trte = norm_cov_stats(X_te)
    ratio = np.diag(Cte) / (np.diag(Ccp) + 1e-12)
    worst = int(np.argmax(np.abs(np.log(ratio + 1e-12))))
    print(f"     信号级: calibCP 平均协方差迹={trcp:.3e} | test={trte:.3e} | "
          f"迹比={trte/(trcp+1e-12):.3f} | 最大导联漂移 idx={worst} 比值={ratio[worst]:.3f}")

    teacher = RiemannTangentConformerTeacher(
        n_chans=X_te.shape[1], input_window_samples=X_te.shape[2],
        motor_channels=motor_channels).to(device)
    teacher.load_state_dict(torch.load(b['ckpt'], map_location=device))
    teacher.eval()
    teacher.tsm.set_reference(compute_riemann_mean(compute_covariances(
        b['X_all'][m['train']].astype(np.float32))))

    def collect(X, y):
        if len(X) > max_trials:
            idx = np.random.RandomState(0).choice(len(X), max_trials, replace=False)
            X, y = X[idx], y[idx]
        zs, ys = [], []
        for i in range(0, len(X), batch_size):
            zs.append(teacher(torch.tensor(X[i:i + batch_size]).to(device)).cpu())
            ys.append(torch.tensor(y[i:i + batch_size]))
        return torch.cat(zs), torch.cat(ys)

    z_cp, yy_cp = collect(X_cp, y_cp)
    z_te, yy_te = collect(X_te, y_te)
    for name, z, yy in (('calibCP', z_cp, yy_cp), ('test', z_te, yy_te)):
        p = F.softmax(z, dim=1)
        mx = p.max(dim=1).values
        print(f"     教师 {name:8s}: acc={float((p.argmax(1)==yy).float().mean())*100:.2f}% | "
              f"maxprob mean={float(mx.mean()):.4f} p10={float(torch.quantile(mx,0.1)):.4f} "
              f"p90={float(torch.quantile(mx,0.9)):.4f}")

    def sc(z, yy):
        p = F.softmax(z, dim=1)
        return (1.0 - p[torch.arange(len(yy)), yy]).numpy()

    s_cp, s_te = sc(z_cp, yy_cp), sc(z_te, yy_te)
    q = float(np.quantile(s_cp, 1.0 - alpha))
    print(f"     纯共形(T=1): 阈值={q:.4f} | calibCP 接收率={float((s_cp<=q).mean())*100:.2f}% | "
          f"test 接收率={float((s_te<=q).mean())*100:.2f}% (名义 {1-alpha:.0%})")

    rej = MondrianConformalRejector(alpha=alpha, n_classes=2, mode='coverage')
    rej.fit(z_cp, yy_cp, temperature=1.0)
    _, ab_cp, _ = rej.predict(z_cp, temperature=1.0)
    _, ab_te, _ = rej.predict(z_te, temperature=1.0)
    cov_cp, cov_te = float(1 - ab_cp.mean()), float(1 - ab_te.mean())
    print(f"     Mondrian: calibCP={cov_cp:.2%} | test={cov_te:.2%} (名义 {1-alpha:.0%}) | "
          f"τ={rej.tau:.4f} | 类计数={rej.diag.get('class_counts')} pooled={rej.use_pooled}")
    gap = cov_cp - cov_te
    if abs(gap) > 0.15:
        print(f"     ⚠️ calibCP 与 test 接收率相差 {gap*100:.1f}pp → 覆盖率保证在 test 上失效"
              f"（根因是标定/测试分布错配，不是模型能力）。")
    return {'calib_cov': cov_cp, 'test_cov': cov_te, 'tau': rej.tau, 'gap': gap}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='all', help='all 或 d1,d2,d3,d4,d5')
    parser.add_argument('--subjects', type=str, default='001,007,025')
    parser.add_argument('--motor_channels', type=int, default=DEFAULT_MOTOR_CHANNELS,
                        choices=[6, 8])
    parser.add_argument('--virtual_channels', type=int, default=6)
    parser.add_argument('--data_root', type=str, default=DATA_ROOT)
    parser.add_argument('--teacher_dir', type=str, default=None)
    parser.add_argument('--out_csv', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modes = {'d1', 'd2', 'd3', 'd4', 'd5'} if args.mode == 'all' else \
        {x.strip().lower() for x in args.mode.split(',') if x.strip()}
    motor_channels = MOTOR_CHANNELS_6 if args.motor_channels == 6 else MOTOR_CHANNELS_8
    if args.virtual_channels is None:
        args.virtual_channels = args.motor_channels
    tdir = args.teacher_dir or (TEACHER_DIR_6 if args.motor_channels == 6 else TEACHER_DIR_8)

    subjects = [f"{int(s):03d}" for s in args.subjects.split(',')]
    print("=" * 92)
    print(f"🔬 OpenBMI 第 0 步诊断 | 设备={device} | 模式={sorted(modes)}")
    print(f"   运动导联({len(motor_channels)}): {motor_channels}")
    print(f"   虚拟通道数={args.virtual_channels} | 被试={subjects} | 教师目录={tdir}")
    print("=" * 92)

    records = []
    for subj in subjects:
        print(f"\n{'─'*92}\n▶ 被试 {subj}")
        b = load_subject_bundle(subj, tdir, args.data_root)
        if b is None:
            continue
        if 'd1' in modes:
            diag_split_sizes(b)
        if modes & {'d2', 'd3'}:
            st = diag_margin_and_temperature(b, device, motor_channels)
            if st:
                n = max(st['n'], 1)
                records.append({'subject': b['subj_tag'], 'diag': 'd2d3',
                                'w_zero_A': round(st['w_zero_A']/n, 4),
                                'T_mean': round(st['T_mean']/n, 4),
                                'grad_scale': round(st['gscale']/n, 4)})
        if 'd4' in modes:
            rk = diag_rvrd_rank(b, device, motor_channels, args.virtual_channels)
            if rk:
                records.append({'subject': b['subj_tag'], 'diag': 'd4', **rk})
        if 'd5' in modes:
            ct = diag_conformal_transfer(b, device, motor_channels)
            if ct:
                records.append({'subject': b['subj_tag'], 'diag': 'd5', **ct})
        del b
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if records:
        keys = sorted({k for r in records for k in r})
        out = args.out_csv or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          f"diagnose_summary_{args.motor_channels}ch.csv")
        with open(out, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(records)
        print("\n" + "=" * 92)
        print("📋 诊断汇总")
        print(" | ".join(keys))
        for r in records:
            print(" | ".join(str(r.get(k, ''))[:14] for k in keys))
        print(f"\n已保存: {out}")

    print("\n" + "=" * 92)
    print("✅ 判读指引：D2 w=0 比例高 → 硬门控关闭 KD；D3 T_i 窄且 T_i² 放大梯度 → CRLD 弱调制；")
    print("   D4 有效秩≈2 且教师=6/8 → RVRD 秩亏；D5 calibCP 与 test 差 >15pp → 覆盖率崩坏源于分布错配。")
    print("=" * 92)


if __name__ == "__main__":
    main()
