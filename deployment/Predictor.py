"""
High-throughput competition Predictor using compiled Feature Plans.

Key engineering optimizations over naive DataFrame feature engineering:
    1. Tail-slice truncation: slices only the trailing `seq_len` (100) ticks per snapshot DataFrame
       instead of computing rolling/engineered columns across all ~50,000 rows (eliminates 99.8% wasted ops).
    2. Feature Plan compilation: compiles checkpoint feature names once in `__init__` into a flat
       sequence of lightweight tuple opcodes, eliminating pandas column copies and Python string dispatch.
    3. Vectorized 3D NumPy execution: evaluates all 130 microstructure features directly over stacked
       `(B, T, R)` float32 arrays + batched per-window z-score normalization + `torch.inference_mode()`.
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

try:
    from .feature_engineering import add_engineered_features, clean_feature_array
    from .models import build_model
except ImportError:
    from feature_engineering import add_engineered_features, clean_feature_array
    from models import build_model


class Predictor:
    """Official platform-compatible Predictor entrypoint (`predict(List[pd.DataFrame]) -> List[List[int]]`)."""

    def __init__(
        self,
        ckpt_path: str | None = None,
        margin_threshold: float = 0.09,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        if ckpt_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            default_ckpt = os.path.join(base_dir, "checkpoints", "best_deeplob_gru_label20.pt")
            fallback_ckpt = os.path.join(base_dir, "best_model.pt")
            ckpt_path = default_ckpt if os.path.exists(default_ckpt) else fallback_ckpt

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.feature_cols = list(ckpt["feature_cols"])
        self.seq_len = int(ckpt["seq_len"])
        self.normalize = str(ckpt["normalize"])
        self.model_name = str(ckpt["model_name"])
        self.model_kwargs = dict(ckpt.get("model_kwargs", {}))
        self.num_classes = int(ckpt.get("num_classes", 3))
        self.margin_threshold = float(margin_threshold)

        self.model = build_model(
            self.model_name,
            input_dim=len(self.feature_cols),
            num_classes=self.num_classes,
            **self.model_kwargs,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()

        self.feature_specs, self.raw_cols = self._compile_feature_specs(self.feature_cols)
        self.raw_col_to_idx = {c: i for i, c in enumerate(self.raw_cols)}

    def _compile_feature_specs(self, feature_cols: List[str]) -> Tuple[List[Tuple], List[str]]:
        raw_needed = set()
        specs: List[Tuple] = []

        direct_raw = set(
            ["amount_delta", "volume_delta", "midprice", "open", "high", "low", "close", "time", "date", "sym"]
            + [f"bid{i}" for i in range(1, 11)]
            + [f"ask{i}" for i in range(1, 11)]
            + [f"bsize{i}" for i in range(1, 11)]
            + [f"asize{i}" for i in range(1, 11)]
            + ["lb_intst", "la_intst", "mb_intst", "ma_intst", "cb_intst", "ca_intst"]
            + ["lb_ind", "la_ind", "mb_ind", "ma_ind", "cb_ind", "ca_ind"]
            + ["lb_acc", "la_acc", "mb_acc", "ma_acc", "cb_acc", "ca_acc"]
        )

        def need(*cols: str) -> None:
            for c in cols:
                raw_needed.add(c)

        for name in feature_cols:
            if name in direct_raw:
                specs.append(("raw", name))
                need(name)
            elif name.startswith("spread"):
                i = int(name.replace("spread", ""))
                specs.append(("spread", i))
                need(f"ask{i}", f"bid{i}")
            elif name.startswith("level_mid"):
                i = int(name.replace("level_mid", ""))
                specs.append(("level_mid", i))
                need(f"ask{i}", f"bid{i}")
            elif name.startswith("bid_diff"):
                i = int(name.replace("bid_diff", ""))
                specs.append(("bid_diff", i))
                need(f"bid{i}", "midprice")
            elif name.startswith("ask_diff"):
                i = int(name.replace("ask_diff", ""))
                specs.append(("ask_diff", i))
                need(f"ask{i}", "midprice")
            elif name.startswith("wap"):
                i = int(name.replace("wap", ""))
                specs.append(("wap", i))
                need(f"bid{i}", f"ask{i}", f"bsize{i}", f"asize{i}")
            elif name.startswith("imbalance") and name not in ("imbalance5_all", "imbalance10_all"):
                i = int(name.replace("imbalance", ""))
                specs.append(("imbalance", i))
                need(f"bsize{i}", f"asize{i}")
            elif name == "total_bsize5":
                specs.append(("total_bsize", 5))
                need(*[f"bsize{i}" for i in range(1, 6)])
            elif name == "total_asize5":
                specs.append(("total_asize", 5))
                need(*[f"asize{i}" for i in range(1, 6)])
            elif name == "imbalance5_all":
                specs.append(("imbalance_all", 5))
                need(*[f"bsize{i}" for i in range(1, 6)], *[f"asize{i}" for i in range(1, 6)])
            elif name == "total_bsize10":
                specs.append(("total_bsize", 10))
                need(*[f"bsize{i}" for i in range(1, 11)])
            elif name == "total_asize10":
                specs.append(("total_asize", 10))
                need(*[f"asize{i}" for i in range(1, 11)])
            elif name == "imbalance10_all":
                specs.append(("imbalance_all", 10))
                need(*[f"bsize{i}" for i in range(1, 11)], *[f"asize{i}" for i in range(1, 11)])
            elif name == "net_order_flow_intst":
                specs.append(("net_order_flow_intst",))
                need("lb_intst", "mb_intst", "cb_intst", "la_intst", "ma_intst", "ca_intst")
            elif name == "net_order_flow_acc":
                specs.append(("net_order_flow_acc",))
                need("lb_acc", "mb_acc", "cb_acc", "la_acc", "ma_acc", "ca_acc")
            elif name == "log_amount_delta":
                specs.append(("log_amount_delta",))
                need("amount_delta")
            elif name == "log_volume_delta":
                specs.append(("log_volume_delta",))
                need("volume_delta")
            else:
                raise ValueError(f"Unsupported feature in checkpoint: {name!r}")

        return specs, sorted(raw_needed)

    def _stack_raw_batch(self, x: List[pd.DataFrame]) -> np.ndarray:
        batch_size = len(x)
        raw = np.zeros((batch_size, self.seq_len, len(self.raw_cols)), dtype=np.float32)

        for b, df in enumerate(x):
            missing = [c for c in self.raw_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Input DataFrame is missing required raw columns: {missing[:20]}")

            # Slice trailing `seq_len` rows BEFORE extracting numpy buffer (avoids copying 50k rows)
            tail_df = df.iloc[-self.seq_len :] if len(df) >= self.seq_len else df
            arr = tail_df[self.raw_cols].to_numpy(dtype=np.float32, copy=False)
            if len(arr):
                raw[b, -len(arr) :, :] = arr

        return raw

    def _r(self, raw: np.ndarray, name: str) -> np.ndarray:
        return raw[:, :, self.raw_col_to_idx[name]]

    def _build_model_features(self, raw: np.ndarray) -> np.ndarray:
        eps = 1e-8
        bsz, seq_len, _ = raw.shape
        out = np.empty((bsz, seq_len, len(self.feature_specs)), dtype=np.float32)

        for j, spec in enumerate(self.feature_specs):
            kind = spec[0]
            if kind == "raw":
                out[:, :, j] = self._r(raw, spec[1])
            elif kind == "spread":
                i = spec[1]
                out[:, :, j] = self._r(raw, f"ask{i}") - self._r(raw, f"bid{i}")
            elif kind == "level_mid":
                i = spec[1]
                out[:, :, j] = 0.5 * (self._r(raw, f"ask{i}") + self._r(raw, f"bid{i}"))
            elif kind == "bid_diff":
                i = spec[1]
                out[:, :, j] = self._r(raw, f"bid{i}") - self._r(raw, "midprice")
            elif kind == "ask_diff":
                i = spec[1]
                out[:, :, j] = self._r(raw, f"ask{i}") - self._r(raw, "midprice")
            elif kind == "wap":
                i = spec[1]
                bid, ask = self._r(raw, f"bid{i}"), self._r(raw, f"ask{i}")
                bsize, asize = self._r(raw, f"bsize{i}"), self._r(raw, f"asize{i}")
                out[:, :, j] = (bid * asize + ask * bsize) / (asize + bsize + eps)
            elif kind == "imbalance":
                i = spec[1]
                bsize, asize = self._r(raw, f"bsize{i}"), self._r(raw, f"asize{i}")
                out[:, :, j] = (bsize - asize) / (bsize + asize + eps)
            elif kind == "total_bsize":
                n = spec[1]
                s = np.zeros((bsz, seq_len), dtype=np.float32)
                for i in range(1, n + 1):
                    s += self._r(raw, f"bsize{i}")
                out[:, :, j] = s
            elif kind == "total_asize":
                n = spec[1]
                s = np.zeros((bsz, seq_len), dtype=np.float32)
                for i in range(1, n + 1):
                    s += self._r(raw, f"asize{i}")
                out[:, :, j] = s
            elif kind == "imbalance_all":
                n = spec[1]
                bsum = np.zeros((bsz, seq_len), dtype=np.float32)
                asum = np.zeros((bsz, seq_len), dtype=np.float32)
                for i in range(1, n + 1):
                    bsum += self._r(raw, f"bsize{i}")
                    asum += self._r(raw, f"asize{i}")
                out[:, :, j] = (bsum - asum) / (bsum + asum + eps)
            elif kind == "net_order_flow_intst":
                out[:, :, j] = (
                    self._r(raw, "lb_intst") + self._r(raw, "mb_intst") - self._r(raw, "cb_intst")
                    - self._r(raw, "la_intst") - self._r(raw, "ma_intst") + self._r(raw, "ca_intst")
                )
            elif kind == "net_order_flow_acc":
                out[:, :, j] = (
                    self._r(raw, "lb_acc") + self._r(raw, "mb_acc") - self._r(raw, "cb_acc")
                    - self._r(raw, "la_acc") - self._r(raw, "ma_acc") + self._r(raw, "ca_acc")
                )
            elif kind == "log_amount_delta":
                out[:, :, j] = np.log1p(np.maximum(self._r(raw, "amount_delta"), 0.0))
            elif kind == "log_volume_delta":
                out[:, :, j] = np.log1p(np.maximum(self._r(raw, "volume_delta"), 0.0))
            else:
                raise ValueError(f"Unknown feature operation: {kind!r}")

        return out

    def _normalize_batch(self, arr: np.ndarray) -> np.ndarray:
        arr = arr.astype(np.float32, copy=False)
        if self.normalize == "none":
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return arr

        if self.normalize == "window_zscore":
            mean = arr.mean(axis=1, keepdims=True)
            std = arr.std(axis=1, keepdims=True)
            std[std < 1e-6] = 1.0
            arr = np.clip((arr - mean) / std, -10.0, 10.0)
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return arr.astype(np.float32, copy=False)

        if self.normalize == "window_minmax":
            mn = arr.min(axis=1, keepdims=True)
            mx = arr.max(axis=1, keepdims=True)
            diff = mx - mn
            diff[diff < 1e-6] = 1.0
            arr = (arr - mn) / diff
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return arr.astype(np.float32, copy=False)

        raise ValueError(f"Unknown normalize mode: {self.normalize!r}")

    def _prepare_batch(self, windows: List[pd.DataFrame]) -> np.ndarray:
        raw = self._stack_raw_batch(windows)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            features = self._build_model_features(raw)
        valid = np.isfinite(raw).all(axis=(1, 2)) & np.isfinite(features).all(axis=(1, 2))
        for i in np.flatnonzero(~valid):
            # Earlier rows may supply the last valid value before the trailing window.
            reference = add_engineered_features(windows[i])
            tail = clean_feature_array(reference, self.feature_cols)[-self.seq_len :]
            features[i].fill(0.0)
            features[i, -len(tail) :] = tail
        return self._normalize_batch(features)

    def predict_proba(self, x: List[pd.DataFrame]) -> np.ndarray:
        """Return `(B, 3)` class probabilities `[p_down, p_hold, p_up]` for local backtest evaluation."""
        if len(x) == 0:
            return np.empty((0, 3), dtype=np.float32)

        feats = self._prepare_batch(x)
        xb = torch.from_numpy(feats).to(self.device, non_blocking=False)

        with torch.inference_mode():
            logits = self.model(xb)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        return probs

    def predict(self, x: List[pd.DataFrame]) -> List[List[int]]:
        """Official platform evaluation interface returning `[[action], ...]` with `action in {0, 1, 2}`."""
        if len(x) == 0:
            return []

        probs = self.predict_proba(x)
        score = probs[:, 2] - probs[:, 0]  # p_up - p_down

        actions = np.ones(len(score), dtype=np.int64)
        actions[score > self.margin_threshold] = 2
        actions[score < -self.margin_threshold] = 0
        return [[int(a)] for a in actions]
