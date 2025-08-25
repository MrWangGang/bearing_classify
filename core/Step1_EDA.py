import matplotlib
import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter, hilbert, welch, stft
import os
matplotlib.use("tkagg")

# --- 1. 定义数据文件路径 ---
file_paths_to_plot = {
    'Normal': './data/NORMAL/97.mat',
    'DEIR': './data/DEIR/105.mat',
    'DEB': './data/DEB/118.mat',
    'DEOR': './data/DEOR/130.mat'
}

# --- 2. 核心绘图函数 ---
def plot_all_comparisons():

    # 2.1 设置图表参数和布局
    num_categories = len(file_paths_to_plot)
    # 设置图表尺寸为 1024x768 像素 (dpi=100)
    fig, axes = plt.subplots(num_categories, 3, figsize=(10.24, 7.68), gridspec_kw={'wspace': 0.3, 'hspace': 1.0})

    SAMPLING_FREQUENCY = 12000
    BANDPASS_LOW = 1000
    BANDPASS_HIGH = 5000

    # 设计带通滤波器
    nyquist = 0.5 * SAMPLING_FREQUENCY
    low_cutoff = BANDPASS_LOW / nyquist
    high_cutoff = BANDPASS_HIGH / nyquist
    b, a = butter(4, [low_cutoff, high_cutoff], btype='band')

    # 2.2 遍历所有类别并绘制子图
    for i, (label, file_path) in enumerate(file_paths_to_plot.items()):
        try:
            # 加载数据
            matlab_file = scipy.io.loadmat(file_path)
            keys = [k for k in matlab_file if k.endswith('_DE_time')]
            if not keys:
                print(f"Warning: File '{file_path}' has no valid signal key.")
                continue
            full_signal = matlab_file[keys[0]].reshape(-1)

            # 对比图只取前 480 个数据点
            segment_signal = full_signal[:480]

            # ----------------- 数据处理 -----------------
            # 1. 包络分析
            filtered_signal = lfilter(b, a, full_signal)
            amplitude_envelope = np.abs(hilbert(filtered_signal))

            # 2. 包络谱 (Welch)
            frequencies_welch, Pxx = welch(amplitude_envelope, fs=SAMPLING_FREQUENCY, nperseg=2048)

            # 3. 包络时频图 (STFT)
            f_stft, t_stft, Zxx = stft(
                amplitude_envelope,
                fs=SAMPLING_FREQUENCY,
                nperseg=256,
                noverlap=128,
                window='hann'
            )
            Zxx_abs = np.abs(Zxx)

            # ----------------- 绘图 -----------------

            # 子图 1: 时域图
            ax = axes[i, 0]
            ax.plot(segment_signal)
            ax.set_title(f'{label}: Time-Domain', fontsize=10)
            ax.set_ylim(-10, 10)
            ax.set_xlabel('Data Points', fontsize=8)
            ax.set_ylabel('Amplitude', fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.6)

            # 子图 2: 包络谱图
            ax = axes[i, 1]
            ax.semilogy(frequencies_welch, Pxx)
            ax.set_title(f'{label}: Envelope Spectrum', fontsize=10)
            ax.set_xlabel('Frequency (Hz)', fontsize=8)
            ax.set_ylabel('PSD', fontsize=8)
            ax.set_xlim(0, 500) # 限制频率范围，使故障频率更清晰
            ax.grid(True, linestyle='--', alpha=0.6)

            # 子图 3: 包络时频图
            ax = axes[i, 2]
            mesh = ax.pcolormesh(t_stft, f_stft, np.log(Zxx_abs + 1e-10), shading='auto')
            ax.set_title(f'{label}: Envelope Spectrogram', fontsize=10)
            ax.set_xlabel('Time (s)', fontsize=8)
            ax.set_ylabel('Frequency (Hz)', fontsize=8)
            ax.set_ylim(0, 500) # 限制频率范围，使故障频率更清晰
            fig.colorbar(mesh, ax=ax, label='Log Amplitude')

        except Exception as e:
            print(f"Error plotting for {label}: {e}")

    # 2.3 调整总图布局
    plt.show()

# --- 主执行区 ---
if __name__ == "__main__":
    plot_all_comparisons()