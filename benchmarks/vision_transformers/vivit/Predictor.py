from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

try:
    from model import VivitClassification
except ImportError:
    from .model import VivitClassification


class Predictor:
    def __init__(self) -> None:
        pkl_path = os.path.join(os.path.dirname(__file__), 'best_model.pt')

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        try:
            ckpt = torch.load(pkl_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(pkl_path, map_location=self.device)

        p = ckpt['params']
        self.features     = p['features']
        self.price_col    = p['price_col']
        self.n_bins       = p['n_bins']
        self.frame_len    = p['frame_len']
        self.frame_stride = p['frame_stride']

        self.model = VivitClassification(**ckpt['model_params']).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'], strict=True)
        self.model.eval()

    def _frame_to_image(self, win: np.ndarray) -> np.ndarray:
        """
        win: (frame_len, C+1) numpy array, last column is price
        returns: (C, n_bins, n_bins) numpy array
        """
        n_bins = self.n_bins
        n_feat = win.shape[1] - 1
        img = np.zeros((n_feat, n_bins, n_bins), dtype=np.float32)

        col_min = win.min(axis=0)
        col_max = win.max(axis=0)
        diff = col_max - col_min
        diff[diff == 0] = 1.0
        norm = (win - col_min) / diff

        price_value = norm[:, -1]
        pbins = np.clip((price_value * n_bins).astype(np.int32), 0, n_bins - 1)

        inv_n = 1.0 / len(price_value)
        for i in range(n_feat):
            feature_value = norm[:, i]
            fbins = np.clip((feature_value * n_bins).astype(np.int32), 0, n_bins - 1)
            flat = fbins * n_bins + pbins
            img[i] = (np.bincount(flat, minlength=n_bins * n_bins) * inv_n).reshape(n_bins, n_bins).astype(np.float32)

        ch_max = img.max(axis=(1, 2), keepdims=True)
        ch_max[ch_max == 0] = 1.0
        img /= ch_max
        return img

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
        
    def _to_video(self, df: pd.DataFrame) -> np.ndarray:
        """100-tick DataFrame → (C, frames, n_bins, n_bins) video tensor."""
        df = self.build_custom_features(df)
        cols = self.features + [self.price_col]   # price_col 天然在最后一列
        data = df[cols].fillna(0).to_numpy(dtype=np.float64)  # (seq_len, C+1)

        seq_len = len(data)
        frames = (seq_len - self.frame_len) // self.frame_stride + 1 # 从100中取出的窗口数
        n_feat = len(self.features)
        video = np.zeros((n_feat, frames, self.n_bins, self.n_bins), dtype=np.float32) # (C, frames, n_bins, n_bins)

        # 把特征聚成n_bins*n_bins的图像
        for f in range(frames):
            s = f * self.frame_stride
            video[:, f] = self._frame_to_image(data[s: s + self.frame_len]) # 在对应帧数上返回三维数组（C, n_bins, n_bins）

        return video

    def predict(self, batches: list[pd.DataFrame]) -> list[list[int]]:
        """
        返回: [[y_label]*5, ...]，与 batches 等长；三分类 y_label ∈ {0, 1, 2}。
        batches 中每个 DataFrame 需含 config.json['feature'] 所列的所有列。
        """
        videos = np.stack([self._to_video(df) for df in batches])  # (B, C, frames, H, W)   
        x = torch.from_numpy(videos).to(self.device, dtype=torch.float32)

        with torch.inference_mode():
            logits = self.model(x)                    # (B, num_classes)

        preds = logits.argmax(dim=1).cpu().numpy()    # (B,)
        # 5个label暂用同一预测值填充 [label_5, label_10, label_20, label_40, label_60]
        return [[int(p)] * 5 for p in preds]