import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os
import numpy as np

def main():
    """
    主函数，用于加载数据、按文件划分数据集、训练随机森林模型并评估性能。
    """
    # 文件路径
    file_path = 'datasets/features.csv'

    # --- 1. 加载数据 ---
    if not os.path.exists(file_path):
        print(f"错误：文件 '{file_path}' 不存在。请检查路径是否正确。")
        return

    df = pd.read_csv(file_path)

    print("数据加载成功，预览：")
    print(df.head())
    print("-" * 40)

    # --- 2. 准备特征和标签，并提取唯一文件ID ---
    # file_index 格式为 "文件名_序号"，我们需要提取文件名作为唯一标识符
    df['file_id'] = df['file_index'].apply(lambda x: x.split('_')[0])

    # 编码标签
    labels = df['label']
    labels_encoded, label_map = pd.factorize(labels)
    label_dict = dict(enumerate(label_map))
    print("标签编码映射：", label_dict)
    print("-" * 40)

    # --- 3. 按文件ID划分数据集 ---
    # 获取所有唯一的 file_id
    unique_files = df['file_id'].unique()

    # 划分训练集和验证集的文件ID
    # stratify 参数根据文件的标签分布进行分层抽样，以保持训练集和验证集的标签比例一致
    # 这里我们使用 file_id 对应的第一个标签作为分层依据
    file_labels = df.drop_duplicates('file_id').set_index('file_id')['label']
    file_labels_encoded, _ = pd.factorize(file_labels)

    train_files, val_files = train_test_split(
        unique_files,
        test_size=0.2,
        random_state=42,
        stratify=file_labels_encoded
    )

    # 根据文件ID筛选出训练集和验证集的数据
    train_df = df[df['file_id'].isin(train_files)]
    val_df = df[df['file_id'].isin(val_files)]

    # 从分割后的DataFrame中准备特征和标签
    # 过滤掉 'label', 'file_index', 'file_id' 列，只保留特征列
    features_cols = [col for col in df.columns if col not in ['label', 'file_index', 'file_id']]
    X_train = train_df[features_cols]
    y_train = pd.factorize(train_df['label'])[0]  # 重新对训练集标签编码以确保正确性

    X_val = val_df[features_cols]
    y_val = pd.factorize(val_df['label'])[0]      # 重新对验证集标签编码以确保正确性

    # 输出送入模型训练的特征列
    print("送入模型训练的特征列为：", features_cols)
    print("-" * 40)

    print(f"训练集包含 {len(train_files)} 个文件，共 {X_train.shape[0]} 条数据")
    print(f"验证集包含 {len(val_files)} 个文件，共 {X_val.shape[0]} 条数据")
    print("-" * 40)

    # --- 4. 训练随机森林模型 ---
    print("开始训练随机森林模型...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("模型训练完成！")
    print("-" * 40)

    # --- 5. 评估模型性能并生成报告 ---
    print("开始评估模型...")
    y_pred = model.predict(X_val)

    # 评估需要原始标签名称
    accuracy = accuracy_score(y_val, y_pred)
    print(f"模型在验证集上的准确率为: {accuracy:.4f}")
    print("-" * 40)
    print("分类报告：")
    report = classification_report(y_val, y_pred, target_names=label_map)
    print(report)
    print("-" * 40)

    # --- 6. 输出特征重要性排序 ---
    print("特征对分类的贡献排序：")
    # 获取特征名称
    feature_names = X_train.columns
    # 获取特征重要性分数
    importances = model.feature_importances_
    # 将重要性分数与特征名称配对
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    # 按重要性降序排序
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

    # 打印排序结果
    print(feature_importance_df)

if __name__ == "__main__":
    main()

