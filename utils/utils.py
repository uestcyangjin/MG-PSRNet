# utils.py
import torch
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np

def save_checkpoint(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"✅ Model saved to {path}")



def calculate_metrics_multilabel(outputs, targets, thresholds=None):
    """
    计算多标签AUC和F1，F1使用验证集阈值
    :param outputs: 模型输出的预测值（sigmoid后，形状为 [batch_size, num_labels]）
    :param targets: 真实标签（形状为 [batch_size, num_labels]）
    :param thresholds: (可选) 用于每个标签的最佳阈值数组（形状为 [num_labels]）。若为 None，则会根据验证集计算阈值。
    :return: AUC, F1
    """

    # 如果没有传入阈值，则基于输出和目标计算最佳阈值
    if thresholds is None:
        thresholds = []
        for i in range(outputs.shape[1]):  # 针对每个标签（列）
            best_f1 = 0
            best_threshold = 0.5
            for threshold in np.arange(0.01, 1.0, 0.01):
                # 计算当前阈值下的 F1
                f1 = f1_score(targets[:, i] > 0, outputs[:, i] > threshold, average='binary', zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            thresholds.append(best_threshold)

    thresholds = np.array(thresholds)
    # print(thresholds)
    # 计算 AUC（仍然使用原始输出作为概率）
    auc = 0
    try:
        auc = roc_auc_score(targets, outputs, average='macro')
    except ValueError:
        auc = 0

    # 计算 F1（每个标签基于最佳阈值计算）
    f1 = 0
    for i in range(outputs.shape[1]):  # 针对每个标签（列）
        f1 += f1_score(targets[:, i] > 0, outputs[:, i] > thresholds[i], average='binary', zero_division=0)
    f1 /= outputs.shape[1]  # 求所有标签的平均 F1

    return auc, f1


def calculate_metrics_singlelabel(logits, targets, num_classes):
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)  # shape (N, C)
    targets_onehot = np.eye(num_classes)[targets]
    try:
        auc = roc_auc_score(
            targets_onehot,
            probs,
            multi_class='ovr',
            average='macro'
        )
    except ValueError:
        auc = 0

    preds = np.argmax(probs, axis=1)
    f1 = f1_score(targets, preds, average='macro')
    return auc, f1


def plot_curves(train_losses, val_aucs, val_f1s, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(12, 4))  # 增大图尺寸以容纳三个子图

    # 子图1：训练损失
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # 子图2：验证AUC
    plt.subplot(1, 3, 2)
    plt.plot(val_aucs, label='Val AUC', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()

    # 子图3：验证F1
    plt.subplot(1, 3, 3)
    plt.plot(val_f1s, label='Val F1', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('F1')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"))
    plt.close()
    print(f"✅ Loss/AUC/F1 curves saved to {output_dir}\\training_curves.png")

import random

def load_and_split_txt(txt_path, ratio=0.8, seed=42):
    with open(txt_path, 'r') as f:
        lines = [line.strip() for line in f]

    random.seed(seed)
    random.shuffle(lines)

    split_idx = int(len(lines) * ratio)
    list1 = lines[:split_idx]
    list2 = lines[split_idx:]

    return list1, list2
