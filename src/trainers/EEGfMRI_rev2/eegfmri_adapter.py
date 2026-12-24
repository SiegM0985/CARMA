#!/usr/bin/env python3
"""
EEG-fMRI rev2 适配器：复用 OpenBMI rev2 的完整方法论，替换数据源。

设计原则
--------
OpenBMI_2ch 的 rev2 管线已经过 54 被试验证（拒判覆盖率 94.8%、配对检验可跑）。
EEG-fMRI 只需要**换掉数据加载**，其余（多频带黎曼特征、带通、Mondrian 共形拒判、
KDAudit、风险-覆盖指标）应当完全一致 —— 这样"三数据集方法论统一"才真正成立。

本脚本通过 monkeypatch 把 `student_single_binary_openbmi_mix_session_new_backbone` 的
数据源替换为 EEG-fMRI 的 BrainVision 读取，并额外提供**跨 task 留一**评估模式
（诊断显示：被试内饱和 → 需要 domain-shift 设定才能让方法效应量可见）。

EEG-fMRI 数据集
---------------
  D:\\Coding\\EEG-fMRI\\SubjectXX_taskY_preproc.vhdr   (BrainVision)
  17 被试 × 3 task；事件 Left_MI=1 / Right_MI=2（二分类）
  epoch 0~3s，250Hz → 750 采样点；原始 loader 已带通 7-30Hz

用法
----
  # 被试内（与 OpenBMI 同设定，5 路划分）
  python eegfmri_adapter.py --subjects 01,02,03 --epochs 150

  # 跨 task 留一（train=task1+2, calib/test=task3）—— 推荐用于观察方法效应
  python eegfmri_adapter.py --subjects 01,02 --mode cross_task --epochs 150
"""

import os
import sys
import json
import argparse
import warnings
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPENBMI = os.path.join(os.path.dirname(_HERE), "OpenBMI_2ch")
for p in (_HERE, _OPENBMI):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch

# ---- 复用 OpenBMI rev2 的全部逻辑 ----
import student_single_binary_openbmi_mix_session_new_backbone as S
import bmi_utils_mix_session as U

# 先保存原始划分函数（被试内模式要用它）
_orig_load_or_make_split = U.load_or_make_split

DATA_ROOT_EEGFMRI = r"D:\Coding\EEG-fMRI"
TEACHER_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Teacher_rev2"
STUDENT_DIR = r"D:\Coding\pythonCode\FLiDA_Net\outputs\checkpoints\EEGfMRI_Student_rev2"
TASKS = ('task1', 'task2', 'task3')
EVENT_DICT = {'Left_MI': 1, 'Right_MI': 2}
EPOCH_TMIN, EPOCH_TMAX = 0.0, 3.0
FS = 250.0


# ===========================================================================
# 数据加载（BrainVision）
# ===========================================================================
def load_subject_data_eegfmri(data_root, subj_id, tasks=TASKS):
    """返回 (X_all, y_all, run_id_all, ch_names)，签名与 OpenBMI 版一致。"""
    import mne
    Xs, ys, rs = [], [], []
    ch_names = None
    for ti, task in enumerate(tasks):
        vhdr = os.path.join(data_root, f"Subject{subj_id}_{task}_preproc.vhdr")
        if not os.path.exists(vhdr):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
        if 'ECG' in raw.ch_names:
            raw.drop_channels(['ECG'])
        if ch_names is None:
            ch_names = list(raw.ch_names)
        events, _ = mne.events_from_annotations(raw, verbose=False)
        task_events = [e for e in events if e[2] in EVENT_DICT.values()]
        if not task_events:
            continue
        epochs = mne.Epochs(raw, np.array(task_events), event_id=EVENT_DICT,
                            tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
                            baseline=None, preload=True, verbose=False)
        X = epochs.get_data(copy=True).astype(np.float32) * 1e6      # V -> uV
        y = epochs.events[:, 2].astype(np.int64)
        Xs.append(X)
        ys.append(y)
        rs.append(np.full(len(y), ti + 1, dtype=np.int64))            # run = task 编号
    if not Xs:
        return None, None, None, None
    return (np.concatenate(Xs), np.concatenate(ys),
            np.concatenate(rs), ch_names)


def _within_split(y_all, run_all, verbose=True, chunks_per_class=12, seed=42):
    """
    EEG-fMRI 被试内划分（train / calibT / calibCP / test）。

    为什么不用 OpenBMI 的 4 路配额：EEG-fMRI 每个被试 576 试次、按 run 分段只有 9 个块，
    块粒度太粗导致配额分配把 train 挤空（实测 train=64 / test=192，比例颠倒）。
    这里改用 class_chunks 粒度（每个 task 每类 12 块 → 36 块），分配精度足够。
    目标比例：train 66% / calibT 12% / calibCP 12% / test 10%
    """
    fracs = {'calibT': 0.12, 'calibCP': 0.12, 'test': 0.10}
    last = None
    for cpc in (chunks_per_class, 8, 6, 4, 3):
        b = U.assign_blocks(run_all, y_all, strategy='class_chunks',
                            chunks_per_class=cpc)
        try:
            masks, blocks = U._strat_split_blocks(y_all, b, fracs, seed=seed)
        except ValueError as e:
            last = str(e)
            continue
        tbl = {}
        for k in ('train', 'calibT', 'calibCP', 'test'):
            mk = masks[k]
            tbl[k] = (int(mk.sum()), int((y_all[mk] == 0).sum()),
                      int((y_all[mk] == 1).sum()))
        bad = [k for k, v in tbl.items() if min(v[1], v[2]) < 12]
        if bad:
            last = "每类不足12: %s" % {k: tbl[k] for k in bad}
            continue
        info = {'source': 'within-rebuilt', 'regenerated': True,
                'strategy': 'class_chunks', 'params': {'chunks_per_class': cpc},
                'table': tbl}
        if verbose:
            print("   [split] 被试内重建（class_chunks=%d）：" % cpc)
            for k, v in tbl.items():
                print("   [split] %-8s: %4d trial | class %3d/%3d"
                      % (k, v[0], v[1], v[2]))
        return masks, blocks, info
    raise ValueError("EEG-fMRI 被试内划分失败: %s" % last)


def make_cross_task_split(y, run_id, test_task=3, chunks_per_class=8):
    """
    跨 task 留一划分（train = 其余 task；calibT/calibCP/test 从 test_task 内切）。

    实现要点（这里踩过坑，务必保持）：
      · `run_id_all` 是 **task 编号（1/2/3）**，不是试次下标。
        因此 train 用 run 编号；而 test_task 内部要再分块，必须用**独立的
        block id 空间**（这里用 10000 + 类内块号），否则 np.isin 无法区分。
      · EEG-fMRI 的 labels 是 1/2（不是 0/1），事件映射见 EVENT_DICT。

    为什么需要跨 task：诊断显示被试内设定下学生已饱和（EEG-fMRI Subj01 = 100%），
    方法效应量恒为 0；跨 task 引入 domain shift 才能让"方法有没有用"变得可测。
    """
    test_mask = (run_id == test_task)
    idx_test = np.where(test_mask)[0]
    if len(idx_test) < 24:
        raise ValueError("test task 试次过少 (%d < 24)" % len(idx_test))

    # ---- test_task 内部：按类内时间顺序切块，块 id 用 10000+ 空间 ----
    block_ids = np.full(len(y), -1, dtype=np.int64)
    counter = 0
    for c in (0, 1):
        sel = idx_test[y[idx_test] == c]
        if len(sel) == 0:
            continue
        k = max(1, min(chunks_per_class, len(sel)))
        for bi, part in enumerate(np.array_split(sel, k)):
            block_ids[part] = 10000 + counter * 100 + bi
            counter += 1

    # ---- 再把这些块按类分层切成 calibT / calibCP / test（全部块都留在 test_task 内）----
    rng = np.random.RandomState(42)
    fracs = (('calibT', 0.30), ('calibCP', 0.30), ('test', 0.40))
    assign = {k: [] for k, _ in fracs}
    uniq = np.unique(block_ids[block_ids >= 0])
    for c in (0, 1):
        bs = np.array([b for b in uniq
                       if y[block_ids == b].size and
                       int(np.argmax(np.bincount(y[block_ids == b], minlength=2))) == c])
        if len(bs) == 0:
            continue
        perm = rng.permutation(bs)
        n = len(perm)
        a = max(1, int(round(n * fracs[0][1])))
        b_ = max(1, int(round(n * fracs[1][1])))
        if a + b_ >= n:
            a = b_ = max(1, (n - 1) // 2)
        assign['calibT'] += perm[:a].tolist()
        assign['calibCP'] += perm[a:a + b_].tolist()
        assign['test'] += perm[a + b_:].tolist()

    train_mask = (~test_mask)
    masks = {'train': train_mask,
             'calibT': np.isin(block_ids, assign['calibT']),
             'calibCP': np.isin(block_ids, assign['calibCP']),
             'test': np.isin(block_ids, assign['test'])}
    blocks = {'train': sorted(set(run_id[train_mask].tolist())),
              'calibT': sorted(assign['calibT']),
              'calibCP': sorted(assign['calibCP']),
              'test': sorted(assign['test'])}
    return masks, blocks


def install_data_source(mode='within', test_task=3):
    """
    把 OpenBMI 学生模块的数据源替换成 EEG-fMRI。

    重要：学生脚本用的是 `from ... import load_subject_data` 这种**直接导入**，
    因此 `run_pipeline` 里调用的是模块命名空间中的名字。
    必须同时 patch：
      · S.load_subject_data / S.map_labels_to_binary （属性）
      · U.load_subject_data / U.map_labels_to_binary （utils 模块，防止其它路径调用）
    只 patch 其中一处会导致"静默 0 被试"（本次踩过）。
    """
    def _load(data_root, subj_id):
        X, y, run, _ch = load_subject_data_eegfmri(DATA_ROOT_EEGFMRI, subj_id)
        return X, y, run

    def _map(y):
        # EEG-fMRI 的标签是 1/2（Left_MI=1, Right_MI=2），必须显式映射，
        # 不能沿用 OpenBMI 的 y-1（那会得到 {0,1} 之外的 1/2 混淆）。
        y = np.asarray(y, dtype=np.int64)
        out = np.full_like(y, -1)
        out[y == EVENT_DICT['Left_MI']] = 0
        out[y == EVENT_DICT['Right_MI']] = 1
        if (out < 0).any():
            raise ValueError("EEG-fMRI 出现未知标签: %s" % np.unique(y))
        return out

    for mod in (S, U):
        mod.load_subject_data = _load
        mod.map_labels_to_binary = _map
        mod.load_or_make_split = None   # 占位，下面按 mode 覆盖
    S.DATA_ROOT = DATA_ROOT_EEGFMRI

    # 划分：被试内 → 用 OpenBMI 的 load_or_make_split（需 split npz）；
    #        跨 task → 直接用 make_cross_task_split，自建 npz
    def _split(split_path, y_all, run_all, min_per_class=12, verbose=True):
        if mode == 'cross_task':
            masks, blocks = make_cross_task_split(y_all, run_all, test_task=test_task)
            # 注意：平衡表必须用 masks 直接统计，不能用 block 编号去 np.isin ——
            # 跨 task 的 test 块用 10000+ 编号空间，与试次下标不通用（这里踩过坑）。
            tbl = {}
            for k in ('train', 'calibT', 'calibCP', 'test'):
                mk = masks[k]
                tbl[k] = (int(mk.sum()), int((y_all[mk] == 0).sum()),
                          int((y_all[mk] == 1).sum()))
            probs = [k for k, v in tbl.items() if min(v[1], v[2]) == 0]
            if probs:
                print("   [warn] 跨 task 划分中这些分区某类为空: %s" % probs)
            info = {'source': 'cross_task', 'regenerated': True, 'strategy': 'task',
                    'params': {'test_task': test_task}, 'table': tbl}
            if verbose:
                print("   [split] 跨 task 留一 (test_task=%d)：" % test_task)
                for k, v in tbl.items():
                    print("   [split] %-8s: %4d trial | class %3d/%3d"
                          % (k, v[0], v[1], v[2]))
            return masks, blocks, info
        # 被试内：EEG-fMRI 每个 task 192 试次、块粒度很粗（3 段/task → 9 块），
        # 直接套 OpenBMI 的 4 路配额会把 train 挤空、calib 撑爆（实测 train 64 / test 192）。
        # 因此改用更细的 class_chunks 粒度自己重建划分。
        return _within_split(y_all, run_all, verbose=verbose)

    # 关键：学生脚本用 `from ... import load_or_make_split` 直接导入，
    # run_pipeline 调用的是**模块命名空间**里的名字，必须 patch S 上的属性。
    S.load_or_make_split = _split
    # 学生导联：EEG-fMRI 也用 C3/C4（原脚本同设定）
    S.STUDENT_CHANNELS_2 = ['C3', 'C4']
    return S


def adapt_mne_montage(utils_mod):
    """EEG-fMRI 的通道名可能带 'EEG ' 前缀，做一次容错匹配。"""
    orig = utils_mod.get_channel_indices

    def _get(names, full=None):
        if full is None:
            return orig(names)
        norm = {str(c).upper().replace('EEG', '').strip(): i for i, c in enumerate(full)}
        out = []
        for n in names:
            key = str(n).upper().replace('EEG', '').strip()
            if key in norm:
                out.append(norm[key])
            else:
                out.append(orig([n], full)[0])
        return out
    utils_mod.get_channel_indices = _get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', type=str, default=','.join("%02d" % i for i in range(1, 18)))
    ap.add_argument('--mode', choices=['within', 'cross_task'], default='within')
    ap.add_argument('--test_task', type=int, default=3)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--flags', type=str, default='')
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--out_dir', type=str, default=STUDENT_DIR)
    ap.add_argument('--teacher_dir', type=str, default=TEACHER_DIR)
    ap.add_argument('--tag_style', type=str, default='Subject%02d',
                    help="教师产物命名风格：OpenBMI 用 'S%%03d'，EEG-fMRI 用 'Subject%%02d'")
    ap.add_argument('--motor_channels', type=str, default='full',
                    help="电机导联集合。EEG-fMRI 教师用全通道流形 (d=63)，"
                         "因此默认 'full'；传 'auto' 则走自动推断。")
    args = ap.parse_args()

    # 被试标签风格：EEG-fMRI 的教师产物是 split_Subject01.npz / teacher_best_Subject01_binary.pth
    S.SUBJECT_TAG_STYLE = args.tag_style
    print("   [info] 被试标签风格 = %s  →  例: %s"
          % (args.tag_style, S.subject_tag(args.subjects.split(',')[0])))

    install_data_source(mode=args.mode, test_task=args.test_task)
    # mne 读入的通道名先探一次 —— 必须在 run_pipeline 之前完成，
    # 因为 run_pipeline 会用通道表长度去判定"教师是否全通道流形"。
    _sub0 = args.subjects.split(',')[0]
    _x, _y, _r, ch = load_subject_data_eegfmri(DATA_ROOT_EEGFMRI, _sub0)
    if ch is not None:
        print("   [info] EEG-fMRI 通道数 = %d，前 6 个: %s" % (len(ch), ch[:6]))
        # 必须同时更新：通道表、get_channel_indices 的默认参数、电机导联解析的兜底表
        U.OPENBMI_CHANNEL_NAMES_62 = list(ch)
        S.OPENBMI_CHANNEL_NAMES_62 = list(ch)
        S.MOTOR_CHANNELS_6 = list(ch[:6])
        S.MOTOR_CHANNELS_8 = list(ch[:8])
        try:
            U.get_channel_indices.__defaults__ = (list(ch),)
        except Exception:
            pass
        # 同步 OpenBMI_2ch 模块命名空间里其它可能引用通道表的地方
        import student_single_binary_openbmi_mix_session_new_backbone as _s
        _s.OPENBMI_CHANNEL_NAMES_62 = list(ch)
        print("   [info] 已同步通道表：S=%d, U=%d" % (len(_s.OPENBMI_CHANNEL_NAMES_62),
                                                      len(U.OPENBMI_CHANNEL_NAMES_62)))

    flags, parts = {}, []
    for f in (args.flags.split(',') if args.flags else []):
        f = f.strip()
        if f:
            flags[f] = True
            parts.append(f)
    tag = args.tag or ("cross_task%d" % args.test_task if args.mode == 'cross_task'
                       else "Full_FLiDA")
    if parts:
        tag = tag + "_" + "_".join(parts)

    S.run_pipeline(ablation_flags=flags, exp_tag=tag,
                   subjects=[s.strip() for s in args.subjects.split(',') if s.strip()],
                   epochs=args.epochs, out_dir=args.out_dir,
                   teacher_dir=args.teacher_dir, audit=True,
                   motor_channel_set=(None if args.motor_channels.lower() == 'auto'
                                      else args.motor_channels))


if __name__ == "__main__":
    main()
