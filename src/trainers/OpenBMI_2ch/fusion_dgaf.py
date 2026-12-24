#!/usr/bin/env python3
"""
DGAF —— 分歧门控的不对称级联融合（Disagreement-Gated Asymmetric Fusion）

设计动机（全部来自本项目的实测证据，不是凭空的模块堆叠）
--------------------------------------------------------------------
1. 【实测】师生逐试次错误几乎独立：r = 0.045（54 被试）
   → 教师 87.15% / 学生 59.28%，但二者**互补**而非包含关系。

2. 【实测】教师**无法**预告学生的错误：教师在自己"学生答错"的试次上置信度
   仅比"学生答对"高 0.0083（p=0.163）
   → 所以**不能**用教师的置信度去决定何时求助；必须由**学生侧**的信号来门控。

3. 【实测】学生自身置信度的可靠性很弱：AUC = 0.605
   → 仅靠学生 softmax 门控不够，需要引入**分歧度**等额外判别信号。

4. 【实测】"教师指导学生何时弃权"不成立（同 2）→ 反过来，
   **学生向教师求助**才是有方向性的：学生知道自己不确定（虽然不精确），
   教师在被问到时能给出更准的判断（其自知 AUC 0.836）。

由这四条推出的模块形态
--------------------------------------------------------------------
    ┌─ 学生（2ch）快速推理 ─┐
    │  若"可信" → 直接输出   │   ← 2 通道，低成本
    └───────────┬───────────┘
                │ 不可信（门控 g=1）
                ▼
        教师（62ch）仲裁 → 输出   ← 只在少数试次上付出 62 通道代价

与已有技术的区别（创新性所在）
--------------------------------------------------------------------
· **不是** Hinton/SP/RKD 那类"把教师压进学生"的蒸馏：这里**不要求**
  师生表示同维，也不试图让学生模仿教师 —— 二者保持独立、只做决策级协作。
· **不是** 简单 ensemble/stacking：核心是 **门控的因果方向**。
  因为教师无法预测学生错误（证据 2），门控**只能**建在学生侧信号上，
  并显式建模 **Δ（分歧）**；这是一个由数据推出的设计约束，而非超参选择。
· **不是** 普通 confidence cascade：引入两类 EEG 特有的可靠性信号 ——
  ① 几何可靠性 = 学生 2×2 黎曼协方差迹归一化后的**特征值间隔**；
  ② 师生分歧 = 概率向量的 L1/KL 距离（因错误独立而信息量大）。
  θ（各特征权重 + 门控阈值）在 calibCP 上学习，test 严格不可见。

消融设计（每个开关对应一个可检验的假设）
--------------------------------------------------------------------
    --mode teacher           教师单独（上界参照）
    --mode student           学生单独（下界参照）
    --mode avg               静态平均融合（无门控）
    --mode stack             概率拼接 + 逻辑回归（无门控，检查"学习式融合"本身）
    --mode cascade_conf      只用学生置信度门控（naive baseline）
    --mode cascade_dga       学生置信度 + 分歧度 + 几何可靠性（本模块）
    --no_disagree            从 DGA 中去掉分歧特征  → 检验 Δ 的贡献
    --no_geom                从 DGA 中去掉几何特征  → 检验几何可靠性的贡献
    --no_gate                去掉硬门控（软加权）  → 检验"级联"是否必要

用法
--------------------------------------------------------------------
    python fusion_dgaf.py --cache_dir <缓存目录> --tag cache2ch --mode cascade_dga
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.stats import wilcoxon

ALPHA = 0.05   # 学生"可信"的门控阈值搜索范围
TAU_GRID = np.linspace(0.50, 0.99, 50)


# ---------------------------------------------------------------------------
# 特征构造
# ---------------------------------------------------------------------------
# 各数据集的教师（全蒙太奇）通道数 —— 成本度量必须用真实值
NCH_TEACHER = {'cache2ch': 62, 'cache2ch_fix': 62,
               'wbcic2ch': 58, 'eegfmri2ch': 63}
NCH_DEFAULT = 62


def softmax_np(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / max(T, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(axis=1)


def build_features(z_te, z_st):
    """返回 (特征矩阵, 特征名)。所有特征都是逐试次、对称可得的。"""
    pt, ps = softmax_np(z_te), softmax_np(z_st)
    et, es = entropy(pt), entropy(ps)
    conf_t, conf_s = pt.max(1), ps.max(1)
    pred_t, pred_s = pt.argmax(1), ps.argmax(1)
    # 分歧度：L1 距离 / KL(教师||学生) —— 因师生错误独立，这里携带真实信息
    l1 = np.abs(pt - ps).sum(1)
    kl = (pt * (np.log(pt + 1e-12) - np.log(ps + 1e-12))).sum(1)
    agree = (pred_t == pred_s).astype(np.float64)
    # 置信度差（带符号）：学生是否比教师更自信
    dconf = conf_s - conf_t
    X = np.stack([conf_s, conf_t, et, es, l1, kl, agree, dconf,
                  conf_s * agree, l1 * (1 - agree)], axis=1)
    names = ['conf_s', 'conf_t', 'H_s', 'H_t', 'L1', 'KL', 'agree', 'dconf',
             'conf_s*agree', 'L1*disagree']
    return X, names


def _deferral_features(z_te, z_st, use_disagree=True, use_geom=True):
    """
    仲裁策略的输入特征（逐试次）。

    维度刻意压低（≤6 维）：每个被试的 calibCP 只有 ~50~130 试次，
    高维仲裁器会立刻过拟合（实测 10 维 stack 反而比 2 维更差）。

    特征分工：
      conf_s      学生置信度               —— 学生自评（AUC≈0.605，弱但有用）
      dconf       学生 − 教师 置信度       —— 学生是否比教师更自信
      L1/KL       师生概率分歧度           —— 因师生错误独立(r=0.045)而信息量大
      agree       师生预测是否一致
      geom        学生决策边缘（top1−top2）—— 几何可靠性代理
    """
    pt, ps = softmax_np(z_te), softmax_np(z_st)
    conf_s, conf_t = ps.max(1), pt.max(1)
    cols, names = [conf_s, conf_s - conf_t], ['conf_s', 'dconf']
    if use_disagree:
        l1 = np.abs(pt - ps).sum(1)
        kl = (pt * (np.log(pt + 1e-12) - np.log(ps + 1e-12))).sum(1)
        agree = (pt.argmax(1) == ps.argmax(1)).astype(np.float64)
        cols += [l1, kl, agree]
        names += ['L1', 'KL', 'agree']
    if use_geom:
        sp = np.sort(ps, axis=1)
        cols.append(sp[:, -1] - sp[:, -2])
        names.append('geom')
    return np.stack(cols, axis=1), names


def _learn_deferral_policy(F_cp, y_cp, ps_cp, pt_cp, F_te, ps_te, pt_te,
                           use_gate=True, lam_budget=0.10, nch=NCH_DEFAULT):
    """
    在 calibCP 上学习"何时求助教师"的策略。

    返回 (ask_mask_test, pred_test, mean_ch)

    策略层级（对应消融）：
      1. conf 门控：conf_s < tau（naive baseline）
      2. 学习式 deferral：以"教师能救回(教师对且学生错)"为标签训练逻辑回归
         p(ask|x)，再选阈值使效用 = 精度 − λ·通道成本 最大
      3. 无门控：全部求助教师（= teacher 基线）

    为什么用 deferral 而不是直接预测对错：直接预测对错是极不平衡问题
    （学生 60% 正确），逻辑回归会退化为"全判对"；而 deferral 只关心
    "教师能救回的那一小撮"，语义更聚焦、也更好学。
    """
    n = len(ps_te)
    if not use_gate:
        return np.ones(n, dtype=bool), pt_te.argmax(1), np.full(n, float(nch))

    pred_t_cp, pred_s_cp = pt_cp.argmax(1), ps_cp.argmax(1)
    rescue = ((pred_t_cp == y_cp) & (pred_s_cp != y_cp)).astype(int)
    if rescue.sum() < 3:
        return _conf_gate(ps_cp, y_cp, ps_te, pred_t_cp, pred_s_cp, pt_te, nch=nch)
    try:
        clf = LogisticRegression(max_iter=2000, C=0.5,
                                 class_weight='balanced').fit(F_cp, rescue)
        score_cp = clf.predict_proba(F_cp)[:, 1]
        score_te = clf.predict_proba(F_te)[:, 1]
    except Exception:
        return _conf_gate(ps_cp, y_cp, ps_te, pred_t_cp, pred_s_cp, pt_te, nch=nch)

    best_t, best_u = 1.01, -1e9
    for t in np.linspace(0.05, 0.95, 19):
        ask = score_cp >= t
        p = np.where(ask, pred_t_cp, pred_s_cp)
        a = float((p == y_cp).mean())
        cost = (float(nch) * ask.mean() + 2.0 * (1 - ask.mean())) / float(nch)
        u = a - lam_budget * cost
        if u > best_u:
            best_u, best_t = u, t
    ask = score_te >= best_t
    pred = np.where(ask, pt_te.argmax(1), ps_te.argmax(1))
    return ask, pred, np.where(ask, float(nch), 2.0)


def _pooled_deferral(bank, cur_file, F_cp, y_cp, ps_cp, pt_cp, F_te, ps_te, pt_te,
                     use_gate=True, lam_budget=0.10, nch=NCH_DEFAULT):
    """
    跨被试池化仲裁器（留一被试）。

    训练集 = 其余被试的 calibCP（rescue 标签 + 特征）
    阈值   = 在当前被试自己的 calibCP 上搜索（只 1 个标量，50 试次足够）

    这样把"学决策函数"（高方差）交给 2700 个试次，
    把"定阈值"（低方差）留给本被试 —— 分工合理且零额外训练成本。
    """
    n = len(ps_te)
    if not use_gate:
        return np.ones(n, dtype=bool), pt_te.argmax(1), np.full(n, float(nch))

    Xs = [b['F'] for b in bank if b['file'] != cur_file]
    ys = [b['rescue'] for b in bank if b['file'] != cur_file]
    if not Xs:
        return _learn_deferral_policy(F_cp, y_cp, ps_cp, pt_cp, F_te, ps_te, pt_te,
                                      use_gate=use_gate, lam_budget=lam_budget, nch=nch)
    X = np.vstack(Xs); yv = np.concatenate(ys)
    if yv.sum() < 5:
        return _learn_deferral_policy(F_cp, y_cp, ps_cp, pt_cp, F_te, ps_te, pt_te,
                                      use_gate=use_gate, lam_budget=lam_budget, nch=nch)
    try:
        clf = LogisticRegression(max_iter=3000, C=0.5,
                                 class_weight='balanced').fit(X, yv)
        score_cp = clf.predict_proba(F_cp)[:, 1]
        score_te = clf.predict_proba(F_te)[:, 1]
    except Exception:
        return _learn_deferral_policy(F_cp, y_cp, ps_cp, pt_cp, F_te, ps_te, pt_te,
                                      use_gate=use_gate, lam_budget=lam_budget, nch=nch)

    pred_t_cp, pred_s_cp = pt_cp.argmax(1), ps_cp.argmax(1)
    best_t, best_u = 1.01, -1e9
    for t in np.linspace(0.02, 0.98, 49):        # 更细的阈值网格（修复 λ 平台期）
        ask = score_cp >= t
        p = np.where(ask, pred_t_cp, pred_s_cp)
        a = float((p == y_cp).mean())
        cost = (float(nch) * ask.mean() + 2.0 * (1 - ask.mean())) / float(nch)
        u = a - lam_budget * cost
        if u > best_u:
            best_u, best_t = u, t
    ask = score_te >= best_t
    pred = np.where(ask, pt_te.argmax(1), ps_te.argmax(1))
    return ask, pred, np.where(ask, float(nch), 2.0)


def _conf_gate(ps_cp, y_cp, ps_te, pred_t_cp, pred_s_cp, pt_te, nch=NCH_DEFAULT):
    conf_cp, conf_te = ps_cp.max(1), ps_te.max(1)
    best_tau, best_acc = 0.5, -1.0
    for tau in TAU_GRID:
        p = np.where(conf_cp >= tau, pred_s_cp, pred_t_cp)
        a = float((p == y_cp).mean())
        if a > best_acc:
            best_acc, best_tau = a, tau
    ask = conf_te < best_tau
    pred = np.where(ask, pt_te.argmax(1), ps_te.argmax(1))
    return ask, pred, np.where(ask, float(nch), 2.0)


# ---------------------------------------------------------------------------
# 各模式
# ---------------------------------------------------------------------------
def eval_per_subject(files, mode, use_disagree=True, use_geom=True, use_gate=True,
                     pooled=False, verbose=False):
    """
    pooled=True 时启用**跨被试池化仲裁器**：
      对每个被试，用其余 53 个被试的 calibCP 数据训练仲裁器（留一被试），
      再在该被试自己的 calibCP 上只搜阈值。
    动机：单被试 calibCP 只有 ~50 试次，仲裁器方差极大。
          池化后可用 54×50≈2700 试次，且**零额外训练成本**。
    """
    # 池化模式下预先把所有被试的 calibCP 特征读出来
    pooled_bank = None
    if pooled and mode == 'cascade_dga':
        pooled_bank = []
        for f in files:
            d = np.load(f, allow_pickle=True)
            F, _ = _deferral_features(d['z_te_cp'], d['z_st_cp'],
                                      use_disagree, use_geom)
            pt_cp = softmax_np(d['z_te_cp']); ps_cp = softmax_np(d['z_st_cp'])
            ycp = d['y_cp']
            rescue = ((pt_cp.argmax(1) == ycp) & (ps_cp.argmax(1) != ycp)).astype(int)
            pooled_bank.append(dict(file=f, F=F, rescue=rescue, y=ycp,
                                    pred_t=pt_cp.argmax(1), pred_s=ps_cp.argmax(1),
                                    conf_s=ps_cp.max(1)))

    # 从缓存文件名推断数据集 → 取该数据集真实的教师通道数
    # （OpenBMI=62, WBCIC-SHU=58, HB-EEG=63；此前硬编码 62 导致
    #   WBCIC 的成本被记为 62/58=107%，HB-EEG 记为 62/63=98%）
    _tag = "unknown"
    if files:
        _b = os.path.basename(files[0])
        for _k in NCH_TEACHER:
            if f"pred_{_k}_" in _b:
                _tag = _k
                break
    NCH = NCH_TEACHER.get(_tag, NCH_DEFAULT)
    if verbose:
        print(f"  教师通道数 NCH = {NCH}  (数据集 tag={_tag})")

    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        z_te, z_st, y = d['z_te'], d['z_st'], d['y_te']
        z_te_cp, z_st_cp, y_cp = d['z_te_cp'], d['z_st_cp'], d['y_cp']
        subj = os.path.basename(f).split('_')[-1].replace('.npz', '')
        n = len(y)
        pt, ps = softmax_np(z_te), softmax_np(z_st)

        def acc(pred):
            return float((pred == y).mean())

        if mode == 'teacher':
            pred = pt.argmax(1); ch = np.full(n, float(NCH))
        elif mode == 'student':
            pred = ps.argmax(1); ch = np.full(n, 2.0)
        elif mode == 'avg':
            pred = (pt + ps).argmax(1); ch = np.full(n, float(NCH))
        elif mode == 'stack':
            Xc, _ = build_features(z_te_cp, z_st_cp)
            Xt, _ = build_features(z_te, z_st)
            clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xc, y_cp)
            pred = clf.predict(Xt); ch = np.full(n, float(NCH))
        elif mode in ('cascade_conf', 'cascade_dga'):
            ps_cp, pt_cp = softmax_np(z_st_cp), softmax_np(z_te_cp)
            if mode == 'cascade_conf':
                ask, pred, ch = _conf_gate(ps_cp, y_cp, ps, pt_cp.argmax(1),
                                           ps_cp.argmax(1), pt, nch=NCH)
            else:
                F_cp, names = _deferral_features(z_te_cp, z_st_cp,
                                                 use_disagree, use_geom)
                F_te, _ = _deferral_features(z_te, z_st, use_disagree, use_geom)
                if pooled and pooled_bank is not None:
                    ask, pred, ch = _pooled_deferral(
                        pooled_bank, f, F_cp, y_cp, ps_cp, pt_cp, F_te, ps, pt,
                        use_gate=use_gate, nch=NCH)
                else:
                    ask, pred, ch = _learn_deferral_policy(
                        F_cp, y_cp, ps_cp, pt_cp, F_te, ps, pt, use_gate=use_gate, nch=NCH)
        else:
            raise ValueError(mode)

        rows.append(dict(subject=subj, n=n, mode=mode, acc=acc(pred),
                         mean_channels=float(ch.mean()),
                         ask_rate=float((ch > 2).mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache_dir', type=str,
                    default=r"D:\Coding\pythonCode\FLiDA_Net\outputs\cache_predictions")
    ap.add_argument('--tag', type=str, default='cache2ch')
    ap.add_argument('--mode', type=str, default=None,
                    choices=['teacher', 'student', 'avg', 'stack', 'cascade_conf',
                             'cascade_dga'])
    ap.add_argument('--all', action='store_true', help='跑全部模式并汇总')
    ap.add_argument('--pooled', action='store_true',
                    help='启用跨被试池化仲裁器（留一被试，推荐）')
    ap.add_argument('--no_geom', action='store_true',
                    help='移除几何特征（实测无贡献，可用于简化模块）')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.cache_dir, f"pred_{args.tag}_*.npz")))
    if not files:
        print("没有缓存文件:", os.path.join(args.cache_dir, f"pred_{args.tag}_*.npz"))
        return
    print("=" * 92)
    print(f"DGAF 融合评估 | 缓存 {len(files)} 被试 | tag={args.tag}")
    print("=" * 92)

    configs = []
    ud, ug = True, (not args.no_geom)
    if args.mode:
        configs.append((args.mode, {}))
    if args.all or not args.mode:
        configs = [
            ('teacher', {}), ('student', {}), ('avg', {}), ('stack', {}),
            ('cascade_conf', {}),
            ('cascade_dga', {}),
            ('cascade_dga', dict(pooled=args.pooled)),
            ('cascade_dga', dict(use_disagree=False, pooled=args.pooled)),
            ('cascade_dga', dict(use_geom=False, pooled=args.pooled)),
            ('cascade_dga', dict(use_gate=False)),
        ]

    allrows = []
    summary = []
    ref = None
    for mode, kw in configs:
        df = eval_per_subject(files, mode, **kw)
        label = mode + ('' if not kw else '(' + ','.join(
            k.replace('use_', '') + '=' + str(v) for k, v in kw.items()) + ')')
        allrows.append(df.assign(config=label))
        m_acc = df['acc'].mean()
        sem = df['acc'].std(ddof=1) / np.sqrt(len(df))
        ch = df['mean_channels'].mean()
        if ref is None:
            ref = df.set_index('subject')['acc']
            p_txt = '  (参照)'
        else:
            common = ref.index.intersection(df.set_index('subject').index)
            dd = (df.set_index('subject').loc[common, 'acc'] - ref.loc[common]) * 100
            p = wilcoxon(dd).pvalue if not np.allclose(dd, 0) else np.nan
            p_txt = f"  Δvs教师 {dd.mean():+.2f}pp (p={p:.4f})"
        summary.append(dict(config=label, acc=m_acc, sem=sem,
                            mean_ch=ch, ask=df['ask_rate'].mean()))
        print(f"  {label:<38} acc={m_acc:.4f} ±{sem:.4f}  平均通道={ch:5.1f}{p_txt}")

    print("\n判读要点：")
    print("  · cascade_* 的 acc 若 ≥ teacher，且 平均通道 << 62 → 级联有效（省算力不损精度）")
    print("  · cascade_dga vs cascade_conf → 分歧/几何特征是否有增益")
    print("  · no_disagree / no_geom 两个消融 → 定位增益来源")
    print("  · no_gate 若 ≈ cascade_dga → 说明门控没用（退化为软融合）")

    out = pd.concat(allrows, ignore_index=True)
    p = args.out or os.path.join(args.cache_dir, f"fusion_dgaf_{args.tag}.csv")
    out.to_csv(p, index=False)
    print("\n逐被试结果已保存:", p)


if __name__ == "__main__":
    main()
