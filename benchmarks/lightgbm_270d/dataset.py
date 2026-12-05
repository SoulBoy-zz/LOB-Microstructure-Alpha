from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd


def build_custom_features(df):
    eps = 1e-8
    df = df.copy()
    df["net_order_flow"] = (
        (df["lb_intst"] + df["mb_intst"] - df["cb_intst"])
        - (df["la_intst"] + df["ma_intst"] - df["ca_intst"]))
    df["net_acc"] = (
        (df["lb_acc"] + df["mb_acc"] - df["cb_acc"])
        - (df["la_acc"] + df["ma_acc"] - df["ca_acc"]))
    df["wap_diff"] = (
        (df["bid1"] * df["asize1"] + df["ask1"] * df["bsize1"])
        / (df["asize1"] + df["bsize1"] + eps)
        - df["midprice"])
    return df


def load_session_df(sym, date, session, data_dir):
    path = os.path.join(data_dir, f"snapshot_sym{sym}_date{date}_{session}.parquet")
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


def load_day_df(sym, date, data_dir):
    parts = []
    for session in ("am", "pm"):
        df = load_session_df(sym, date, session, data_dir)
        if df is not None:
            parts.append(df)
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)

# LightGBM只能传入压缩后的100ticks特征，压缩成向量
def window_to_features(window):
    last = window[-1]
    mean = window.mean(axis=0)
    std = window.std(axis=0)
    min_ = window.min(axis=0)
    max_ = window.max(axis=0)
    return np.concatenate([last, mean, std, min_, max_], axis=0).astype(np.float32)


def build_dataset_for_dates(data_dir,sym_ids,date_ids,feature_cols,label_col,seq_len):
    xs = []
    ys = []
    for sym in sym_ids:
        for date in date_ids:
            df = load_day_df(sym, date, data_dir)
            if df is None:
                continue
            df = build_custom_features(df)
            feat = df[feature_cols].ffill().fillna(0).to_numpy(dtype=np.float32)
            labels = df[label_col].to_numpy(dtype=np.float32)

            if len(feat) < seq_len:
                continue

            for end_idx in range(seq_len - 1, len(feat)):
                label = labels[end_idx]
                if np.isnan(label):
                    continue
                window = feat[end_idx - seq_len + 1:end_idx + 1]
                xs.append(window_to_features(window))
                ys.append(np.int64(label))

    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64)
