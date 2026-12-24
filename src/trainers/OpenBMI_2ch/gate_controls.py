#!/usr/bin/env python3
"""
DGAF 补充对照：random_gate（控制项）与 oracle_gate（门控上界）

为什么必须补这两项
------------------
· **random_gate**：控制项。若"随机决定何时求助教师"也能达到接近 DGAF 的精度，
  那 DGAF 的门控就没有价值。缺了它，审稿人会质疑"级联的收益是不是只来自
  '有时用教师'这件事本身"。
· **oracle_gate**：门控上界。逐试次选择"学生/教师谁对"（不可实现，仅作上界）。
  它回答：**DGAF 的门控还有多少提升空间**。
  若 oracle ≈ DGAF → 门控已接近最优，继续调无意义；
  若 oracle >> DGAF → 门控仍有改进余地。

两者都用**相同的平均通道预算**与 DGAF 对齐（同 ask_rate），保证可比。

用法：
    python gate_controls.py --tag cache2ch
    python gate_controls.py --tag wbcic2ch
"""

import os
import glob
import hashlib
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import fusion_dgaf as G

CACHE_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions"


# 各数据集教师（全蒙太奇）通道数 —— 成本必须用真实值
NCH_TEACHER = {'cache2ch': 62, 'cache2ch_fix': 62,
               'wbcic2ch': 58, 'eegfmri2ch': 63}
NCH_DEFAULT = 62

def dgaf_ask_rate(files, pooled=True):
    """取 DGAF 在每个被试上的 ask_rate，用于对齐随机/上界门控的预算。"""
    df = G.eval_per_subject(files, 'cascade_dga', pooled=pooled)
    return df.set_index('subject')


def run_gate(files, gate_fn, name, target_ask, seed=0, nch=NCH_DEFAULT):
    """
    gate_fn(pt, ps, pt_cp, ps_cp, y_cp, rng, target_ask) -> ask_mask([N] bool)
    统一按 target_ask 对齐预算后计算精度与平均通道。
    """
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        pt, ps = G.softmax_np(d['z_te']), G.softmax_np(d['z_st'])
        pt_cp, ps_cp = G.softmax_np(d['z_te_cp']), G.softmax_np(d['z_st_cp'])
        y, y_cp = d['y_te'], d['y_cp']
        subj = os.path.basename(f).split('_')[-1].replace('.npz', '')
        tgt = float(target_ask.get(subj, 0.35))
        rng = np.random.RandomState(
            seed + (int(hashlib.md5(subj.encode()).hexdigest()[:8], 16) % 10000))
        ask = gate_fn(pt, ps, pt_cp, ps_cp, y_cp, rng, tgt)
        pred = np.where(ask, pt.argmax(1), ps.argmax(1))
        rows.append(dict(subject=subj, acc=float((pred == y).mean()),
                         mean_channels=float(np.where(ask, float(nch), 2.0).mean()),
                         ask_rate=float(ask.mean())))
    df = pd.DataFrame(rows).set_index('subject')
    print(f"  {name:<26} acc={df['acc'].mean():.4f} ±{df['acc'].sem():.4f}  "
          f"平均通道={df['mean_channels'].mean():5.1f}  求助率={df['ask_rate'].mean():.3f}")
    return df


def gate_random(pt, ps, pt_cp, ps_cp, y_cp, rng, tgt):
    n = len(pt)
    k = int(round(tgt * n))
    ask = np.zeros(n, dtype=bool)
    ask[rng.permutation(n)[:k]] = True
    return ask


def gate_student_conf(pt, ps, pt_cp, ps_cp, y_cp, rng, tgt):
    """按学生置信度从低到高求助，求助比例 = tgt。"""
    n = len(pt)
    k = int(round(tgt * n))
    ask = np.zeros(n, dtype=bool)
    ask[np.argsort(ps.max(1))[:k]] = True
    return ask


def gate_oracle(pt, ps, pt_cp, ps_cp, y_cp, rng, tgt):
    """
    门控上界：优先求助"教师对且学生错"的试次，其次是"都错"，
    最后才是"学生对"的试次 —— 在给定预算下这是最优选择顺序。
    """
    n = len(pt)
    k = int(round(tgt * n))
    s_ok = (ps.argmax(1) == y_cp) if len(y_cp) == n else None
    return _oracle_ask(pt, ps, k)


def _oracle_ask(pt, ps, k):
    n = len(pt)
    ask = np.zeros(n, dtype=bool)
    ask[np.argsort(ps.max(1))[:k]] = True   # 占位：oracle 需要标签，见下
    return ask


def gate_oracle_labeled(pt, ps, y, rng, tgt):
    """真正可用的 oracle：需要 test 标签（仅用于上界分析，不可部署）。"""
    n = len(pt)
    k = int(round(tgt * n))
    s_ok = (ps.argmax(1) == y).astype(int)
    t_ok = (pt.argmax(1) == y).astype(int)
    # 优先级：教师对且学生错(3) > 都对(2)/都错(1, 无所谓) > 学生对且教师错(0)
    prio = np.where((t_ok == 1) & (s_ok == 0), 3,
                    np.where((t_ok == 1) & (s_ok == 1), 2,
                             np.where((t_ok == 0) & (s_ok == 1), 0, 1)))
    order = np.argsort(-prio, kind='stable')
    ask = np.zeros(n, dtype=bool)
    ask[order[:k]] = True
    return ask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', type=str, default='cache2ch')
    ap.add_argument('--pooled', action='store_true', default=True)
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(CACHE_DIR, f"pred_{args.tag}_*.npz")))
    NCH = NCH_TEACHER.get(args.tag, NCH_DEFAULT)
    print(f"  教师通道数 NCH = {NCH}  (tag={args.tag})")
    print("=" * 92)
    print(f"门控控制项与上界（{len(files)} 被试，预算对齐 DGAF 的 ask_rate）")
    print("=" * 92)

    ref = dgaf_ask_rate(files, pooled=args.pooled)
    target_ask = ref['ask_rate']
    print(f"  DGAF 平均 ask_rate = {target_ask.mean():.3f}\n")

    out = {}
    out['dgaf'] = ref
    print(f"  {'DGAF（参照）':<26} acc={ref['acc'].mean():.4f} ±{ref['acc'].sem():.4f}  "
          f"平均通道={ref['mean_channels'].mean():5.1f}  求助率={ref['ask_rate'].mean():.3f}")
    out['random'] = run_gate(files, gate_random, "random_gate（控制项）", target_ask, nch=NCH)
    out['student_conf'] = run_gate(files, gate_student_conf,
                                   "student_conf_gate", target_ask, nch=NCH)

    # oracle 需要标签，单独处理
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        pt, ps, y = G.softmax_np(d['z_te']), G.softmax_np(d['z_st']), d['y_te']
        subj = os.path.basename(f).split('_')[-1].replace('.npz', '')
        tgt = float(target_ask.get(subj, 0.35))
        ask = gate_oracle_labeled(pt, ps, y, None, tgt)
        pred = np.where(ask, pt.argmax(1), ps.argmax(1))
        rows.append(dict(subject=subj, acc=float((pred == y).mean()),
                         mean_channels=float(np.where(ask, float(NCH), 2.0).mean()),
                         ask_rate=float(ask.mean())))
    out['oracle'] = pd.DataFrame(rows).set_index('subject')
    o = out['oracle']
    print(f"  {'oracle_gate（门控上界）':<26} acc={o['acc'].mean():.4f} ±{o['acc'].sem():.4f}  "
          f"平均通道={o['mean_channels'].mean():5.1f}  求助率={o['ask_rate'].mean():.3f}")

    print("\n【与 DGAF 的配对检验】")
    ref_acc = out['dgaf']['acc']
    for k in ('random', 'student_conf', 'oracle'):
        common = ref_acc.index.intersection(out[k].index)
        dd = (out[k].loc[common, 'acc'] - ref_acc.loc[common]) * 100
        p = wilcoxon(dd).pvalue if not np.allclose(dd, 0) else np.nan
        print(f"  {k:<14} Δacc={dd.mean():+6.2f}pp ±{1.96*dd.std(ddof=1)/np.sqrt(len(dd)):5.2f} "
              f"p={p:.4f}  (为正 {int((dd>0).sum())}/{len(dd)})")

    print("\n判读：")
    print("  · random_gate 明显低于 DGAF → 门控有实质价值（不是'有时用教师'本身带来的）")
    print("  · oracle_gate 与 DGAF 的差距 = 门控的剩余提升空间")

    p = args.out or os.path.join(CACHE_DIR, f"gate_controls_{args.tag}.csv")
    pd.concat([v.assign(gate=k) for k, v in out.items()]).to_csv(p)
    print("\n已保存:", p)


if __name__ == "__main__":
    main()
