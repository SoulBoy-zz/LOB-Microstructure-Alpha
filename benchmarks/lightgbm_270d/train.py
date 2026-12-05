from __future__ import annotations

import json
import os

import lightgbm as lgb
import torch
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from dataset import build_dataset_for_dates


def train(params: dict) -> None:
    os.makedirs(params["checkpoint_dir"], exist_ok=True)

    print("正在构建训练集...")
    x_train, y_train = build_dataset_for_dates(
        data_dir=params["data_dir"],
        sym_ids=params["sym_ids"],
        date_ids=params["train_dates"],
        feature_cols=params["features"],
        label_col=params["label_col"],
        seq_len=params["seq_len"],
    )

    print("正在构建验证集...")
    x_val, y_val = build_dataset_for_dates(
        data_dir=params["data_dir"],
        sym_ids=params["sym_ids"],
        date_ids=params["val_dates"],
        feature_cols=params["features"],
        label_col=params["label_col"],
        seq_len=params["seq_len"],
    )

    print(f"训练集: {x_train.shape}, 验证集: {x_val.shape}")

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        boosting_type="gbdt",
        n_estimators=params["n_estimators"],
        learning_rate=params["learning_rate"],
        num_leaves=params["num_leaves"],
        max_depth=params["max_depth"],
        min_child_samples=params["min_child_samples"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        random_state=params["random_seed"],
        n_jobs=params["n_jobs"],
    )

    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(params["early_stopping_rounds"]), lgb.log_evaluation(50)],
    )

    val_pred = model.predict(x_val)
    val_acc = accuracy_score(y_val, val_pred)
    report = classification_report(y_val, val_pred, digits=4)

    print(f"验证集 Accuracy: {val_acc:.4f}")
    print(report)

    payload = {
        "model": model,
        "features": params["features"],
        "seq_len": params["seq_len"],
        "label_col": params["label_col"],
    }

    torch.save(payload, params["model_path"])

    metrics = {
        "val_accuracy": float(val_acc),
        "best_iteration": int(model.best_iteration_ or params["n_estimators"]),
        "train_shape": list(x_train.shape),
        "val_shape": list(x_val.shape),
    }
    with open(params["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"模型已保存到: {params['model_path']}")
    print(f"指标已保存到: {params['metrics_path']}")

