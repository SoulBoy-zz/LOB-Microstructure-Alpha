from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch

class LightGBMModel:
    def __init__(self, model, features, seq_len, label_col):
        self.model = model
        self.features = features
        self.seq_len = seq_len
        self.label_col = label_col

    @classmethod
    def load(cls, model_path: str):
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        return cls(
            model=payload["model"],
            features=payload["features"],
            seq_len=payload["seq_len"],
            label_col=payload["label_col"],
        )

    def predict_array(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)
