from __future__ import annotations

import os
import pickle
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from xgboost import XGBClassifier



def build_xgb_window_features(model, matrices: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    x = torch.from_numpy(matrices.astype(np.float32, copy=False)).unsqueeze(1)
    features = []
    total_batches = (len(x) + batch_size - 1) // batch_size if batch_size > 0 else 0

    model.eval()
    with torch.no_grad():
        for start in tqdm(range(0, len(x), batch_size), total=total_batches, desc='提取 XGB 窗口表征', leave=False):
            batch = x[start:start + batch_size].to(device=device, dtype=torch.float32)
            feat = model.extract_features(batch).cpu().numpy()
            features.append(feat)

    if not features:
        return np.empty((0, model.classifier.in_features), dtype=np.float32)
    return np.concatenate(features, axis=0).astype(np.float32, copy=False)


def build_xgb_loader_features(model, dataset, device: torch.device, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_features = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), desc='提取 XGB 训练表征', leave=False):
            x = batch['features'].to(device=device, dtype=torch.float32)
            feat = model.extract_features(x).cpu().numpy()
            y = batch['label'].numpy()
            all_features.append(feat)
            all_labels.append(y)

    if not all_features:
        feature_dim = int(model.classifier.in_features)
        return np.empty((0, feature_dim), dtype=np.float32), np.empty((0,), dtype=np.int64)

    x_out = np.concatenate(all_features, axis=0).astype(np.float32, copy=False)
    y_out = np.concatenate(all_labels, axis=0).astype(np.int64, copy=False)
    return x_out, y_out


def train_xgb_fusion(model, train_dataset, val_dataset, params: dict, device: torch.device) -> dict:

    xgb_params = dict(params.get("xgb_params", {}))
    model_path = params["xgb_model_path"]

    print("\n开始提取 TCN 最后一层向量供 XGBoost 训练...")
    x_train, y_train = build_xgb_loader_features(model, train_dataset, device=device, batch_size=int(params.get('batch_size', 1024)))
    print("开始提取验证集 TCN 最后一层向量供 XGBoost 验证...")
    x_val, y_val = build_xgb_loader_features(model, val_dataset, device=device, batch_size=int(params.get('batch_size', 1024)))

    default_params = {
        "objective": "multi:softprob",
        "num_class": int(params.get("num_classes", 3)),
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": int(params.get("random_seed", 42)),
        "tree_method": "hist",
        "eval_metric": "mlogloss",
    }
    default_params.update(xgb_params)

    xgb_model = XGBClassifier(**default_params)
    xgb_model.fit(x_train, y_train)

    train_prob = xgb_model.predict_proba(x_train)
    val_prob = xgb_model.predict_proba(x_val)
    train_pred = train_prob.argmax(axis=1)
    val_pred = val_prob.argmax(axis=1)

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": xgb_model,
                "feature_dim": int(x_train.shape[1]),
                "builder": "tcn_extract_features",
            },
            f,
        )

    train_acc = float((train_pred == y_train).mean()) if len(y_train) else 0.0
    val_acc = float((val_pred == y_val).mean()) if len(y_val) else 0.0

    print("\nXGBoost 融合底模训练完成")
    print(f"  模型路径: {model_path}")
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Val Accuracy: {val_acc:.4f}")
    print(f"  Val 预测分布: {dict(Counter(val_pred.tolist()))}")

    return {
        "train_accuracy": train_acc,
        "val_accuracy": val_acc,
        "model_path": model_path,
    }


def load_xgb_fusion_model(model_path: str):
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        payload = pickle.load(f)
    return payload["model"]


def fuse_probabilities(tcn_prob: np.ndarray, xgb_prob: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(alpha)
    alpha = min(max(alpha, 0.0), 1.0)
    fused = alpha * tcn_prob + (1.0 - alpha) * xgb_prob
    denom = np.clip(fused.sum(axis=1, keepdims=True), 1e-12, None)
    return fused / denom
