import os
import numpy as np
import scipy.io as sio
import mne

# ==================== 参数配置 ====================
DATA_ROOT = r"D:\Coding\OpenBMI"
OUTPUT_ROOT = r"D:\Coding\pythonCode\FLiDA_Net\data\processed\OpenBMI"

LOW_CUT = 4.0  # 频带下限 Hz
HIGH_CUT = 40.0  # 频带上限 Hz
TARGET_FS = 250  # 重采样目标频率 (输出 1000 个采样点)

# 运动想象截取段：提示音开始后 0 ~ 4 秒
EVENT_TMIN = 0.0
EVENT_TMAX = 4.0
OUTPUT_POINTS = int((EVENT_TMAX - EVENT_TMIN) * TARGET_FS)  # 1000

# 坏试次剔除参数
AMP_REJECT_THRESH = 150.0  # μV
VAR_REJECT_FACTOR = 15.0


# ==================== 核心功能函数 ====================
def reject_bad_trials(X, thresh_amp=AMP_REJECT_THRESH, thresh_var_factor=VAR_REJECT_FACTOR):
    """剔除振幅过大或方差极端的噪声试次"""
    n_trials, n_chans, n_time = X.shape
    keep = np.ones(n_trials, dtype=bool)

    max_amp = np.max(np.abs(X), axis=(1, 2))
    keep = keep & (max_amp <= thresh_amp)

    var_per_trial = np.var(X, axis=2)
    max_var = np.max(var_per_trial, axis=1)
    if np.any(keep):
        median_var = np.median(max_var[keep])
        if median_var > 0:
            keep = keep & (max_var <= thresh_var_factor * median_var)
    return keep


def process_phase(data_struct, run_id):
    """处理单个 phase (train 或 test) 的数据，返回 X, y, run_id_arr"""
    try:
        # OpenBMI .mat 结构解包
        x_data = data_struct['x'][0, 0].astype(np.float64)  # (n_samples, 62)
        t_events = data_struct['t'][0, 0].squeeze()  # (n_trials,)
        y_labels = data_struct['y_dec'][0, 0].squeeze()  # (n_trials,)

        # 标签映射：OpenBMI 的 1/2 映射为 0/1 (二分类)
        y_labels = y_labels - 1

        n_chans = x_data.shape[1]
        ch_names = [f"Ch{i + 1}" for i in range(n_chans)]

        # 组装 MNE Raw 对象
        info = mne.create_info(ch_names=ch_names, sfreq=1000.0, ch_types='eeg')
        raw = mne.io.RawArray(x_data.T, info, verbose='ERROR')

        # 滤波
        raw.filter(LOW_CUT, HIGH_CUT, fir_design='firwin', verbose='ERROR')

        # 构造 MNE 事件数组
        events = np.zeros((len(t_events), 3), dtype=int)
        events[:, 0] = t_events
        events[:, 2] = y_labels

        # 同步重采样 (信号与事件同时重采样至 250Hz)
        raw, events_resampled = raw.resample(TARGET_FS, events=events, verbose='ERROR')

        # 提取 Epochs (0~4秒)
        epochs = mne.Epochs(raw, events_resampled, tmin=EVENT_TMIN, tmax=EVENT_TMAX,
                            baseline=None, preload=True, verbose='ERROR')

        X = epochs.get_data()  # (n_trials, 62, 1001)

        # 强制裁剪至严格的 1000 个采样点
        X = X[:, :, :OUTPUT_POINTS]
        labels = epochs.events[:, 2]

        # 局部伪迹剔除
        keep = reject_bad_trials(X)
        X = X[keep]
        labels = labels[keep]
        run_ids = np.full(len(labels), run_id, dtype=np.int64)

        return X, labels, run_ids

    except Exception as e:
        print(f"      [错误] 数据块解析失败: {e}")
        return None, None, None


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    subjects = list(range(1, 55))  # OpenBMI 共 54 位被试
    sessions = [1, 2]

    print("=" * 70)
    print("OpenBMI 二分类预处理 (左右手运动想象)")
    print(f"输入路径: {DATA_ROOT}")
    print(f"输出路径: {OUTPUT_ROOT}")
    print("=" * 70)

    for subj in subjects:
        print(f"\n>>> 处理被试 S{subj:03d}")
        X_list, y_list, run_id_list = [], [], []

        for ses in sessions:
            # 文件名通常为 sess01_subj01_EEG_MI.mat
            fname = f"sess{ses:02d}_subj{subj:02d}_EEG_MI.mat"
            filepath = os.path.join(DATA_ROOT, fname)

            if not os.path.exists(filepath):
                print(f"  [警告] 缺失文件: {fname}")
                continue

            try:
                # 使用 SciPy 读取 .mat 文件
                mat_data = sio.loadmat(filepath)

                # 巧妙设计 Run ID：Session 1 Train=11, Test=12；Session 2 Train=21, Test=22
                # 这样在下游模型中按 run_id 划分，可以确保严格隔离，绝对防泄露
                if 'EEG_MI_train' in mat_data:
                    X_tr, y_tr, r_tr = process_phase(mat_data['EEG_MI_train'], run_id=ses * 10 + 1)
                    if X_tr is not None:
                        X_list.append(X_tr);
                        y_list.append(y_tr);
                        run_id_list.append(r_tr)

                if 'EEG_MI_test' in mat_data:
                    X_te, y_te, r_te = process_phase(mat_data['EEG_MI_test'], run_id=ses * 10 + 2)
                    if X_te is not None:
                        X_list.append(X_te);
                        y_list.append(y_te);
                        run_id_list.append(r_te)

            except Exception as e:
                print(f"  [错误] 无法加载文件 {fname}: {e}")

        if len(X_list) == 0:
            print(f"  ✗ 跳过被试 S{subj:03d}：无有效数据。")
            continue

        # 拼接该被试所有数据
        X_all = np.concatenate(X_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)
        run_id_all = np.concatenate(run_id_list, axis=0)

        # 动态量级校正 (如果原始数据是 Volts 级，则放大至 μV)
        # 正常脑电信号方差应在 1~50 μV 左右。如果最大值小于 0.01，说明是 V 级单位。
        if np.max(np.abs(X_all)) < 1e-2:
            X_all = X_all * 1e6

        # 落盘保存
        subj_out = os.path.join(OUTPUT_ROOT, f"S{subj:03d}")
        os.makedirs(subj_out, exist_ok=True)

        np.save(os.path.join(subj_out, "X_all.npy"), X_all.astype(np.float32))
        np.save(os.path.join(subj_out, "y_all.npy"), y_all.astype(np.int64))
        np.save(os.path.join(subj_out, "run_id_all.npy"), run_id_all.astype(np.int64))

        counts = np.bincount(y_all, minlength=2)
        print(f"  ✓ S{subj:03d} 保存成功 | 总试次: {len(y_all)} | 维度: {X_all.shape} | 类别分布(0/1): {counts}")

    print("\n✅ 所有 OpenBMI 被试处理完毕，已适配无泄露 downstream 划分协议！")


if __name__ == "__main__":
    main()