from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
import torch

try:
    from model import LSTMClassification
except ImportError:
    from .model import LSTMClassification


class Predictor:
    def __init__(self) -> None:
        base_dir = os.path.dirname(__file__)
        pkl_path = os.path.join(base_dir, 'best_model.pt')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        try:
            ckpt = torch.load(pkl_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(pkl_path, map_location=self.device)

        params = ckpt.get('params', {})
        self.features = params['features']
        self.margin_threshold = 0.10
        self.use_margin = True
        xgb_cfg = ckpt.get('xgb', {})
        xgb_model_bytes = xgb_cfg.get('xgb_model_bytes', None)
        if xgb_model_bytes is None:
            raise FileNotFoundError('未找到 LSTM-XGBoost 分类模型，请先完成训练。')
        self.xgb_model = pickle.loads(xgb_model_bytes)

        model_params = ckpt['model_params']
        self.model = LSTMClassification(**model_params).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'], strict=True)
        self.model.eval()

    def build_custom_features(self, df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-8
        df = df.copy()
        df['net_order_flow'] = (df['lb_intst'] + df['mb_intst'] - df['cb_intst']) - (df['la_intst'] + df['ma_intst'] - df['ca_intst'])
        df['net_acc'] = (df['lb_acc'] + df['mb_acc'] - df['cb_acc']) - (df['la_acc'] + df['ma_acc'] - df['ca_acc'])
        df['wap_diff'] = ((df['bid1'] * df['asize1'] + df['ask1'] * df['bsize1']) / (df['asize1'] + df['bsize1'] + eps)) - df['midprice']
        return df

    def window_to_matrix(self, data: np.ndarray) -> np.ndarray:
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
        data = df[self.features].fillna(0).to_numpy(dtype=np.float32)
        return self.window_to_matrix(data)

    def predict(self, batches: list[pd.DataFrame]) -> list[list[int]]:
        matrices = np.stack([self._to_matrix(df) for df in batches])
        x = torch.from_numpy(matrices).to(self.device, dtype=torch.float32)

        with torch.no_grad():
            xgb_features = self.model.extract_features(x).cpu().numpy().astype(np.float32, copy=False)

        proba = self.xgb_model.predict_proba(xgb_features)
        if self.use_margin:
            p_down = proba[:, 0]
            p_hold = proba[:, 1]
            p_up = proba[:, 2]
            score = p_up - p_down
            preds = np.ones(len(score), dtype=int)
            up_mask = (p_up > p_hold) & (score > self.margin_threshold)
            down_mask = (p_down > p_hold) & (score < -self.margin_threshold)
            preds[up_mask] = 2
            preds[down_mask] = 0
        else:
            preds = proba.argmax(axis=1)
        return [[int(p)] * 5 for p in preds]
