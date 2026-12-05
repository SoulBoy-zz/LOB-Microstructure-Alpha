"""Reference feature engineering shared by training and deployment."""

import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct 10-level order-book microstructure and net order-flow features."""
    df = df.copy()
    eps = 1e-8

    for i in range(1, 11):
        bid, ask = f"bid{i}", f"ask{i}"
        bsize, asize = f"bsize{i}", f"asize{i}"

        if bid in df.columns and ask in df.columns:
            df[f"spread{i}"] = df[ask] - df[bid]
            df[f"level_mid{i}"] = 0.5 * (df[ask] + df[bid])
            if "midprice" in df.columns:
                df[f"bid_diff{i}"] = df[bid] - df["midprice"]
                df[f"ask_diff{i}"] = df[ask] - df["midprice"]

        if all(c in df.columns for c in (bid, ask, bsize, asize)):
            df[f"wap{i}"] = (df[bid] * df[asize] + df[ask] * df[bsize]) / (df[asize] + df[bsize] + eps)
            df[f"imbalance{i}"] = (df[bsize] - df[asize]) / (df[bsize] + df[asize] + eps)

    bsize_cols_5 = [f"bsize{i}" for i in range(1, 6) if f"bsize{i}" in df.columns]
    asize_cols_5 = [f"asize{i}" for i in range(1, 6) if f"asize{i}" in df.columns]
    bsize_cols_10 = [f"bsize{i}" for i in range(1, 11) if f"bsize{i}" in df.columns]
    asize_cols_10 = [f"asize{i}" for i in range(1, 11) if f"asize{i}" in df.columns]

    if bsize_cols_5 and asize_cols_5:
        bid_sum = df[bsize_cols_5].sum(axis=1)
        ask_sum = df[asize_cols_5].sum(axis=1)
        df["total_bsize5"] = bid_sum
        df["total_asize5"] = ask_sum
        df["imbalance5_all"] = (bid_sum - ask_sum) / (bid_sum + ask_sum + eps)

    if bsize_cols_10 and asize_cols_10:
        bid_sum = df[bsize_cols_10].sum(axis=1)
        ask_sum = df[asize_cols_10].sum(axis=1)
        df["total_bsize10"] = bid_sum
        df["total_asize10"] = ask_sum
        df["imbalance10_all"] = (bid_sum - ask_sum) / (bid_sum + ask_sum + eps)

    # Net order-flow intensity & cumulative imbalance: (limit_buy + market_buy - cancel_buy) - sell_side
    if all(c in df.columns for c in ("lb_intst", "mb_intst", "cb_intst", "la_intst", "ma_intst", "ca_intst")):
        df["net_order_flow_intst"] = (
            df["lb_intst"] + df["mb_intst"] - df["cb_intst"]
            - df["la_intst"] - df["ma_intst"] + df["ca_intst"]
        )

    if all(c in df.columns for c in ("lb_acc", "mb_acc", "cb_acc", "la_acc", "ma_acc", "ca_acc")):
        df["net_order_flow_acc"] = (
            df["lb_acc"] + df["mb_acc"] - df["cb_acc"]
            - df["la_acc"] - df["ma_acc"] + df["ca_acc"]
        )

    if "amount_delta" in df.columns:
        df["log_amount_delta"] = np.log1p(np.maximum(df["amount_delta"].astype(float), 0.0))

    if "volume_delta" in df.columns:
        df["log_volume_delta"] = np.log1p(np.maximum(df["volume_delta"].astype(float), 0.0))

    return df


def clean_feature_array(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Causal missing-value imputation: forward-fill past ticks only, then zero-fill leading NaNs."""
    return (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
        .to_numpy(np.float32)
    )
