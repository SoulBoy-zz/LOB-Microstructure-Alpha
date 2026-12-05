import sys
import os

from train import train
params = {
    "data_dir":    "./data/2026train_set",          # parquet 数据根目录
    "config_path": "config.json",       # 特征 / 标签列定义
    "ckpt_dir":    "checkpoints",   # checkpoint 存放目录
    "ckpt_path":   "checkpoints/best_model.pt",  # 最优模型文件
    "out_dir":     "backtest_results",           # 回测输出目录
    "sym_ids":     list(range(5)),           # sym0 ~ sym4
    "train_dates": list(range(0,  96)),      # date0  ~ date95   (80%)
    "test_dates":  list(range(96, 120)),     # date96 ~ date119  (20%)
    "seq_len":     100,                      # 滑动窗口长度（与 DeepLOB seq_len 对齐）
    "num_classes": 3,                        # 每个标签头的分类数（down/hold/up）
    "epochs":      100,                       # 训练轮数
    "batch_size":  1024,                     # 训练批大小
    "lr":          1e-4,                     # 初始学习率（CosineAnnealing 衰减）
    "weight_decay": 1e-4,                    # AdamW 权重衰减
    "num_workers": 0,                        # DataLoader workers（Windows 须为 0）
    "signal_head": 1,                        # 信号来源：label_cols[1] = 'label_10'
    "infer_batch": 1024,                     # 回测推理批大小
    "device" : "cuda:0",
    "early_stop": 5
}

if __name__ == "__main__":
    # train(params)
    backtest(params)
