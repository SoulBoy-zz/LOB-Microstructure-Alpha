from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

try:
    from model import ViTClassification
except ImportError:
    from .model import ViTClassification


class Predictor:
    def __init__(self) -> None:
        pkl_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            ckpt = torch.load(pkl_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(pkl_path, map_location=self.device)

        p = ckpt['params']
        self.features = p['features']

        self.model = ViTClassification(**ckpt['model_params']).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'], strict=True)
        self.model.eval()

    def build_custom_features(self, df):
        """构建我们自研的高阶特征"""
        eps = 1e-8
        df['net_order_flow'] = (df['lb_intst'] + df['mb_intst'] - df['cb_intst']) - \
                            (df['la_intst'] + df['ma_intst'] - df['ca_intst'])
        df['net_acc'] = (df['lb_acc'] + df['mb_acc'] - df['cb_acc']) - \
                        (df['la_acc'] + df['ma_acc'] - df['ca_acc'])
        df['wap_diff'] = ((df['bid1'] * df['asize1'] + df['ask1'] * df['bsize1']) / 
                        (df['asize1'] + df['bsize1'] + eps)) - df['midprice']
        return df

    def window_to_matrix(self, data: np.ndarray) -> np.ndarray:
        """Pure numpy: (seq_len, n_features) -> (seq_len, n_features)."""

        matrix = data.astype(np.float32).copy()
        mean = np.nanmean(matrix, axis=0, keepdims=True)
        std = np.nanstd(matrix, axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        matrix = (matrix - mean) / std
        matrix = np.clip(matrix, -10.0, 10.0)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        return matrix.astype(np.float32)

    def _to_matrix(self, df: pd.DataFrame) -> np.ndarray:
        df = self.build_custom_features(df)
        cols = self.features
        data = df[cols].fillna(0).to_numpy(dtype=np.float32)
        return self.window_to_matrix(data)

    def predict(self, batches: list[pd.DataFrame]) -> list[list[int]]:
        """
        返回: [[y_label], ...]，与 batches 等长；三分类时 y_label ∈ {0, 1, 2}。
        batches 中每个 DataFrame 需含 config.json['feature'] 所列的所有列。
        """
        matrices = np.stack([self._to_matrix(df) for df in batches])  # (B, T, F)
        x = torch.from_numpy(matrices).unsqueeze(1).to(self.device, dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(x)                   # (B, num_classes)

        proba = torch.softmax(logits, dim=1)
        p_down = proba[:, 0].cpu().numpy()
        p_up = proba[:, 2].cpu().numpy()
        score = p_up - p_down
        preds = np.ones(len(score), dtype=int)
        preds[score > 0.15] = 2
        preds[score < -0.15] = 0
        # 方案B: 5个label暂用同一预测值填充 [label_5, label_10, label_20, label_40, label_60]
        return [[int(p)] for p in preds]