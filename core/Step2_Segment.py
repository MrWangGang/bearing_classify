import scipy.io
import numpy as np
import pandas as pd
import os

# 根据 12kHz 采样频率和 0.04秒 的时间窗口来定义切分大小
# 12,000 Hz * 0.04 秒 = 480 个点
WINDOW_SIZE = 480

# --- 1. 动态获取文件路径和标签 ---
def get_files_and_labels(base_dir):
    """
    遍历指定目录，获取所有 .mat 文件路径并以文件夹名作为标签。
    返回一个包含 (文件路径, 标签) 的列表。
    """
    file_info = []
    # 遍历主目录下的所有子目录
    for label in os.listdir(base_dir):
        label_dir = os.path.join(base_dir, label)
        # 确保是目录
        if os.path.isdir(label_dir):
            # 遍历子目录下的所有文件
            for filename in os.listdir(label_dir):
                if filename.endswith('.mat'):
                    file_path = os.path.join(label_dir, filename)
                    file_info.append((file_path, label))
    return file_info

# --- 2. 从Matlab文件中获取数据 ---
def get_tensors_from_matlab(file_info):
    """
    从给定的文件路径列表中加载并提取时域信号。
    返回一个包含 (信号数据, 文件名, 标签) 的列表。
    """
    signals_with_labels = []
    for file_path, label in file_info:
        try:
            matlab_file = scipy.io.loadmat(file_path)
            # 假设时域信号变量以 '_DE_time' 结尾
            for position in ['DE']:
                keys = [k for k in matlab_file if k.endswith(position + "_time")]
                if len(keys) > 0:
                    array_key = keys[0]
                    # 将信号数据、文件名和标签一起存储
                    signal = matlab_file[array_key].reshape(1, -1)[0]
                    file_name = os.path.basename(file_path).replace('.mat', '')
                    signals_with_labels.append((signal, file_name, label))
        except FileNotFoundError:
            print(f"警告：文件 {file_path} 不存在，已跳过。")
        except Exception as e:
            print(f"处理文件 {file_path} 时发生错误：{e}")
    return signals_with_labels

# --- 3. 定义信号切分函数 ---
def segment_signal(signal, window_size):
    """
    将长信号切分成不重叠的短信号段。
    """
    num_segments = len(signal) // window_size
    segments = np.array_split(signal[:num_segments * window_size], num_segments)
    return segments

# --- 4. 定义特征提取函数 ---
def extract_features(signal_segment):
    """
    从时域信号中提取指定的统计学特征。
    max, min, mean, sd, rms, skewness, kurtosis, crest, form
    """
    features = {}
    features['max'] = np.max(signal_segment)       # 最大值：信号段中的最大振幅值
    features['min'] = np.min(signal_segment)       # 最小值：信号段中的最小振幅值
    features['mean'] = np.mean(signal_segment)     # 均值：信号段的平均值，反映信号的直流分量
    features['sd'] = np.std(signal_segment)        # 标准差 (Standard Deviation)：反映信号数据的离散程度
    features['rms'] = np.sqrt(np.mean(np.square(signal_segment))) # 均方根 (Root Mean Square)：反映信号的有效能量
    features['skewness'] = pd.Series(signal_segment).skew()  # 偏度 (Skewness)：衡量信号分布的对称性
    features['kurtosis'] = pd.Series(signal_segment).kurtosis() # 峭度 (Kurtosis)：衡量信号分布的尖峰程度，常用於检测冲击信号

    # 波峰因子 (Crest Factor) = 峰值 / 均方根
    if features['rms'] != 0:
        features['crest'] = features['max'] / features['rms']
    else:
        features['crest'] = 0

    # 形状因子 (Shape Factor) = 均方根 / 均值
    if features['mean'] != 0:
        features['form'] = features['rms'] / features['mean']
    else:
        features['form'] = 0

    return features

# --- 5. 创建CSV文件 ---
def create_csv_with_features(base_dir = None):
    # 动态获取文件路径和标签
    file_info = get_files_and_labels(base_dir)

    # 加载数据
    signals_with_labels = get_tensors_from_matlab(file_info)

    # 准备存储特征、文件索引和标签的列表
    features_list = []
    file_indices_list = []
    labels_list = []

    # 遍历每个完整信号，并将其切分、提取特征
    for signal, file_name, label in signals_with_labels:
        # 将信号切分成多个 0.04秒（480点）的信号段
        segments = segment_signal(signal, WINDOW_SIZE)

        # 遍历每个信号段，提取特征并添加到列表中
        for i, segment in enumerate(segments):
            features = extract_features(segment)
            features_list.append(features)
            # 将文件名和段索引合并为一个字符串
            file_indices_list.append(f"{file_name}_{i}")
            labels_list.append(label)

    # 创建DataFrame
    df = pd.DataFrame(features_list)
    df['file_index'] = file_indices_list
    df['label'] = labels_list

    # 调整列的顺序，将新增的列放在前面
    cols = ['file_index'] + [col for col in df.columns if col not in ['file_index', 'label']] + ['label']
    df = df[cols]

    # 保存为CSV文件
    df.to_csv('./datasets/features.csv', index=False)
    print("特征提取完成并已保存为 features.csv 文件。")
    print(f"总共提取了 {len(df)} 条数据。")
    print("\nCSV 文件内容预览：")
    print(df.head())

# 运行主函数
if __name__ == "__main__":
    create_csv_with_features('./data')