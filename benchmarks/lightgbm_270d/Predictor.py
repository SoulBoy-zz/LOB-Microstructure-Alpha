from __future__ import annotations

import os
import numpy as np
import pandas as pd

try:
    from model import LightGBMModel
except ImportError:
    from .model import LightGBMModel


class Predictor:
    def __init__(self) -> None:
        pt_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')
        self.model = LightGBMModel.load(pt_path)

    def build_custom_features(self, df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-8
        df = df.copy()
        df["net_order_flow"] = (
            (df["lb_intst"] + df["mb_intst"] - df["cb_intst"])
            - (df["la_intst"] + df["ma_intst"] - df["ca_intst"])
        )
        df["net_acc"] = (
            (df["lb_acc"] + df["mb_acc"] - df["cb_acc"])
            - (df["la_acc"] + df["ma_acc"] - df["ca_acc"])
        )
        df["wap_diff"] = (
            (df["bid1"] * df["asize1"] + df["ask1"] * df["bsize1"])
            / (df["asize1"] + df["bsize1"] + eps)
            - df["midprice"]
        )
        return df
    
    def window_to_features(self, window):
        last = window[-1]
        mean = window.mean(axis=0)
        std = window.std(axis=0)
        min_ = window.min(axis=0)
        max_ = window.max(axis=0)
        
        return np.concatenate([last, mean, std, min_, max_], axis=0).astype(np.float32)

    def predict(self, batches: list[pd.DataFrame]) -> list[list[int]]:
        """
        返回: [[y_label], ...]，与 batches 等长；三分类时 y_label ∈ {0, 1, 2}。
        batches 中每个 DataFrame 需至少包含最近 100 ticks 的原始列。
        """
        feature_vectors = []
        for df in batches:
            df = self.build_custom_features(df)
            feat = df[self.model.features].ffill().fillna(0).to_numpy(dtype=np.float32)
            window = feat[-self.model.seq_len:]
            feature_vectors.append(self.window_to_features(window))

        x = np.stack(feature_vectors).astype(np.float32)
        preds = self.model.predict_array(x)
        return [[int(p)] * 5 for p in preds]