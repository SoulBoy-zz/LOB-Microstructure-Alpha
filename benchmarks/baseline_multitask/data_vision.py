"""
数据集模块：数据读取、预处理、LOBDataset、DataLoader 构建

对外接口:
    load_day_df(sym, date, data_dir)          -> pd.DataFrame | None
    preprocess(df, feature_cols, label_cols)  -> (feat: float32 ndarray, labels: int64 ndarray)
    LOBDataset                                -> torch Dataset，__getitem__ 返回 (x, y)
    build_loaders(params, feature_cols, label_cols) -> (train_loader, test_loader)
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# 数据读取

def load_day_df(sym, date, data_dir, sessions=("am", "pm")):
    """
    加载单日 am + pm parquet 文件并拼接。

    Returns:
        pd.DataFrame  拼接后的当日数据，ignore_index=True
        None          若两个文件均不存在
    """
    parts = []
    for session in sessions:
        path = os.path.join(data_dir, f"snapshot_sym{sym}_date{date}_{session}.parquet")
        if os.path.exists(path):
            parts.append(pd.read_parquet(path))
    return pd.concat(parts, ignore_index=True) if parts else None

def preprocess(df, feature_cols, label_cols):
    """
    从 DataFrame 中提取特征矩阵和标签矩阵。

    处理逻辑:
        - 特征列转为 float32 ndarray
        - 标签列转为 int64 ndarray，NaN 值标记为 -1（供 Dataset 过滤）

    Returns:
        feat   : np.ndarray  shape (N, D)  dtype float32
        labels : np.ndarray  shape (N, K)  dtype int64，NaN → -1
    """
    feat_df  = df[feature_cols].ffill().fillna(0)             # 前向填充，剩余补0
    feat_arr = feat_df.to_numpy(dtype="float32")
    mean     = feat_arr.mean(axis=0)
    std      = feat_arr.std(axis=0)
    std[std == 0] = 1.0                                        # 防止除零
    feat     = ((feat_arr - mean) / std).astype("float32")     # z-score 归一化
    lab_f   = df[label_cols].to_numpy(dtype="float64")
    labels  = np.where(np.isnan(lab_f), -1, lab_f).astype("int64") #空值填充为-1 
    return feat, labels

class LOBDataset(Dataset):
    """
    滑动窗口 LOB Dataset。

    数据组织策略:
        - 按 (sym, date) 分组，加载 am+pm 拼接后的一整天数据
        - 各天数据以 numpy 数组形式存储于内存（segments）
        - index_map 记录每个有效窗口的 (segment_idx, window_start_offset)
        - __getitem__ 按需切片，不预先展开所有窗口
    标签过滤:
        - 跳过窗口最后一行含 NaN（即 -1）的样本
    __getitem__ 返回:
        x : torch.Tensor  shape (1, seq_len, num_features)  float32
        y : torch.Tensor  shape (K,)                         int64
    """

    def __init__(self, sym_ids, date_ids, feature_cols, label_cols,
                 data_dir, seq_len=100, verbose=True):
        self.seq_len      = seq_len# 滑动窗口数
        self.feature_cols = feature_cols
        self.label_cols   = label_cols
        self.segments     = []   # list of (feat ndarray, labels ndarray)
        self.index_map    = []   # list of (seg_idx, window_offset)

        date_list = list(date_ids)
        if verbose:
            print(f"  LOBDataset | syms={list(sym_ids)} "
                  f"dates=[{date_list[0]}, {date_list[-1]}]")

        for sym in sym_ids: # 遍历股票
            for date in date_ids: # 遍历日期
                df = load_day_df(sym, date, data_dir)# 加载当天的所有ticks
                if df is None:
                    continue

                feat, labels = preprocess(df, feature_cols, label_cols)# 当天所有的feat_ticks和labels_ticks
                n_windows = len(feat) - seq_len # 实际处理的数据（减去滑窗）
                if n_windows <= 0:
                    continue

                seg_idx = len(self.segments) # 索引映射当天数据
                self.segments.append((feat, labels))

                for i in range(n_windows):
                    label_at_end = labels[i + seq_len - 1]   # 取最后一个标签作为label, shape (K,)
                    if np.all(label_at_end >= 0):             # 过滤含 NaN 的窗口
                        self.index_map.append((seg_idx, i))# i记录窗口在seg中的起始位置

        if verbose:
            print(f"  Segments={len(self.segments):,}  "
                  f"Valid windows={len(self.index_map):,}")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        seg_idx, offset = self.index_map[idx]
        feat, labels = self.segments[seg_idx]

        x = feat[offset : offset + self.seq_len]     # (T, D)  float32
        y = labels[offset + self.seq_len - 1]         # (K,)    int64

        return (
            torch.from_numpy(x.copy()).unsqueeze(0),  # (1, T, D)
            torch.from_numpy(y.copy()),               # (K,)
        )

def build_loaders(params, feature_cols, label_cols):
    """
    根据 params 字典构建训练集和测试集的 DataLoader。

    所需 params 键:
        sym_ids, train_dates, test_dates  — 数据划分
        data_dir, seq_len                 — 数据路径与窗口长度
        batch_size, num_workers           — DataLoader 参数

    Returns:
        (train_loader, test_loader)
    """
    import sys

    print("\n[Train set]")
    train_ds = LOBDataset(
        sym_ids      = params["sym_ids"],
        date_ids     = params["train_dates"],
        feature_cols = feature_cols,
        label_cols   = label_cols,
        data_dir     = params["data_dir"],
        seq_len      = params["seq_len"],
    )

    print("\n[Test  set]")
    test_ds = LOBDataset(
        sym_ids      = params["sym_ids"],
        date_ids     = params["test_dates"],
        feature_cols = feature_cols,
        label_cols   = label_cols,
        data_dir     = params["data_dir"],
        seq_len      = params["seq_len"],
    )

    nw  = params.get("num_workers", 0)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size  = params["batch_size"],
        shuffle     = True,
        num_workers = nw,
        pin_memory  = pin,
        drop_last   = True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = params["batch_size"],
        shuffle     = False,
        num_workers = nw,
        pin_memory  = pin,
    )
    print()
    return train_loader, test_loader
