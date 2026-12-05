from __future__ import annotations

from train import train
features = [
    "ask_diff1", "ask_diff10", "bid_diff1", "bid_diff10", "cumspread", "imbalance", "spread1", "midprice",
    "ask1", "ask2", "ask3", "ask4", "ask5",
    "bid1", "bid2", "bid3", "bid4", "bid5",
    "asize1", "asize2", "asize3", "asize4", "asize5",
    "bsize1", "bsize2", "bsize3", "bsize4", "bsize5",
    "ca_intst", "cb_intst", "la_intst", "lb_intst", "ma_intst", "mb_intst",
    "ca_acc", "cb_acc", "la_acc", "lb_acc", "ma_acc", "mb_acc",
    "ca_ind", "cb_ind", "la_ind", "lb_ind", "ma_ind", "mb_ind",
    "asize_rate1", "bsize_rate1", "close", "totalasize", "totalbsize",
    "net_acc", "net_order_flow", "wap_diff",
]

params = {
    "data_dir": "./data/2026train_set",
    "checkpoint_dir": "checkpoints",
    "model_path": "checkpoints/best_model.pt",
    "metrics_path": "checkpoints/train_metrics.json",
    "sym_ids": list(range(5)),
    "train_dates": list(range(0, 96)),
    "val_dates": list(range(96, 120)),
    "features": features,
    "label_col": "label_20",
    "seq_len": 100,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_seed": 42,
    "n_jobs": -1,
    "early_stopping_rounds": 50,
}

if __name__ == "__main__":
    train(params)
