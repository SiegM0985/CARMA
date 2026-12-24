#!/usr/bin/env python3
"""
CRMA 投影器**离线自检**（不需要教师权重、不需要数据）。

作用：把 SubspacePrincipalDirections 的每一步中间张量形状打印出来，
并用合成数据跑一遍 fit / project / 距离，确认形状链自洽。

用法（在 OpenBMI_2ch 目录下）：
    python selftest_crma.py
    python selftest_crma.py --d 62 --k 2 --n 40
"""

import argparse
import numpy as np
import torch

from bmi_utils_mix_session import (
    SubspacePrincipalDirections, log_euclidean_subspace_distance,
    OPENBMI_CHANNEL_NAMES_62, get_channel_indices
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=62, help='教师通道数（OpenBMI=62, WBCIC=58）')
    ap.add_argument('--k', type=int, default=2, help='共享子空间维数')
    ap.add_argument('--n', type=int, default=40, help='合成试次数')
    ap.add_argument('--channels', type=str, default=None,
                    help="电机导联，逗号分隔；缺省=全部 d 个通道")
    args = ap.parse_args()

    d, k, n = args.d, args.k, args.n
    if args.channels:
        motor = [c.strip() for c in args.channels.split(',') if c.strip()]
    else:
        motor = list(OPENBMI_CHANNEL_NAMES_62[:d])
    idx = get_channel_indices(motor)
    print(f"[selftest] d={d} k={k} n={n} | 电机导联数={len(motor)} "
          f"| 下标范围 [{min(idx)}, {max(idx)}]")

    # ---- 合成教师 LEM：[n, d, d]，对称 ----
    torch.manual_seed(0)
    A = torch.randn(n, d, d, dtype=torch.float64)
    L = 0.5 * (A + A.transpose(-2, -1)) * 0.1
    print(f"[selftest] log_cov_full 形状 = {tuple(L.shape)}")

    proj = SubspacePrincipalDirections(motor_indices=idx, n_motor=len(motor),
                                       subspace_dim=k)
    print(f"[selftest] 构造后 basis 形状 = {tuple(proj.basis.shape)} "
          f"(期望 [{len(motor)}, {k}])")

    # ---- 逐步复现 fit 的内部形状 ----
    Y = proj._motor_block(L)
    print(f"[selftest] _motor_block → {tuple(Y.shape)}")
    flat = Y.reshape(n, len(motor) * len(motor))
    print(f"[selftest] reshape(n, d*d) → {tuple(flat.shape)}")
    acc = flat - flat.mean(dim=0, keepdim=True)
    acc = acc.transpose(0, 1) @ acc
    print(f"[selftest] 二阶矩 acc → {tuple(acc.shape)}")
    evals, evecs = torch.linalg.eigh(acc)
    print(f"[selftest] evecs → {tuple(evecs.shape)}")
    top = evecs[:, -k:].flip(-1)
    print(f"[selftest] top → {tuple(top.shape)} | numel={top.numel()} "
          f"| 目标 reshape = [{len(motor)}, {k}] → 需要 numel={len(motor)*k}")

    # ---- 真正调用 fit ----
    proj.fit(L)
    print(f"[selftest] ✅ fit 成功 | basis = {tuple(proj.basis.shape)}")
    print(f"[selftest] 谱(前8) = {proj.spectrum_report()}")

    # ---- project ----
    T = proj.project(L)
    print(f"[selftest] ✅ project 成功 | T = {tuple(T.shape)}")

    # ---- 学生侧（2 通道）与距离 ----
    S_log = torch.randn(n, 2, 2, dtype=torch.float64) * 0.1
    S_log = 0.5 * (S_log + S_log.transpose(-2, -1))
    S = torch.matrix_exp(S_log)
    print(f"[selftest] S = {tuple(S.shape)} | T = {tuple(T.shape)}")
    dist = log_euclidean_subspace_distance(S, T)
    print(f"[selftest] ✅ 距离成功 | dist = {tuple(dist.shape)} "
          f"mean={float(dist.mean()):.4f}")

    # ---- 主方向夹角 ----
    ang = proj.principal_angles(L)
    print(f"[selftest] 主方向夹角余弦 = {np.round(ang, 4)}")

    print("\n[selftest] 全部通过 ✅ —— 形状链自洽。")
    print("若上面的 numel 与实际报错中的 7688 一致，说明报错来自**另一个版本的 utils**：")
    print("  请确认你运行目录里的 bmi_utils_mix_session.py 与 flida_rev2/OpenBMI_2ch/ 下的是同一份：")
    print("  python -c \"import bmi_utils_mix_session as m; print(m.__file__)\"")


if __name__ == "__main__":
    main()
