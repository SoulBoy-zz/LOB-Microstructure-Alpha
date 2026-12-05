"""Unified training & ablation CLI for DeepLOB-GRU and TCN-LOB."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import (
    add_engineered_features,
    build_windows_memmap,
    get_feature_columns,
    infer_horizon,
    list_parquet_files,
    split_files_by_date,
)
from src.models import build_model


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (per-sample unreduced vector) for hard-example mining."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return ((1.0 - pt) ** self.gamma) * ce


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_range(s: str) -> tuple[int, int]:
    a, b = s.split(":")
    return int(a), int(b)


def compute_class_weights(y: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def make_return_weights(meta: pd.DataFrame, scale: float = 50.0) -> np.ndarray:
    """Return-magnitude sample weighting: `w = 1 + scale * |ret|`."""
    y_t = 1.0 + meta["mid_t"].to_numpy(np.float64)
    y_tn = 1.0 + meta["mid_tn"].to_numpy(np.float64)
    ret_abs = np.abs((y_tn - y_t) / y_t)
    return (1.0 + scale * ret_abs).astype(np.float32)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> dict:
    model.eval()
    losses, preds, trues = [], [], []

    with torch.inference_mode():
        for xb, yb, wb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)

            logits = model(xb)
            loss_vec = criterion(logits, yb)
            loss = (loss_vec * wb).mean()

            losses.append(loss.item())
            preds.append(logits.argmax(dim=1).cpu().numpy())
            trues.append(yb.cpu().numpy())

    preds_arr = np.concatenate(preds)
    trues_arr = np.concatenate(trues)

    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(trues_arr, preds_arr)),
        "macro_f1": float(f1_score(trues_arr, preds_arr, average="macro", zero_division=0)),
        "report": classification_report(trues_arr, preds_arr, zero_division=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepLOB-GRU or TCN-LOB on Level-2 LOB snapshots.")
    parser.add_argument("--data-dir", required=True, help="Directory containing snapshot_sym*_date*_{am,pm}.parquet")
    parser.add_argument("--output-dir", default="outputs_lob", help="Directory to save checkpoints and history")
    parser.add_argument("--model", choices=["deeplob_gru", "tcn_lob"], required=True)

    parser.add_argument("--label-col", default="label_20", choices=["label_5", "label_10", "label_20", "label_40", "label_60"])
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=100)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--val-stride", type=int, default=1)

    parser.add_argument("--train-range", type=str, default="0:96", help="Chronological train dates start:end")
    parser.add_argument("--val-range", type=str, default="96:120", help="Chronological val dates start:end")
    parser.add_argument("--feature-set", choices=["official5", "core", "all_numeric"], default="core")
    parser.add_argument("--feature-cols-json", default=None)
    parser.add_argument("--normalize", choices=["window_zscore", "window_minmax", "none"], default="window_zscore")

    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument("--class-weight", action="store_true", help="Enable inverse-frequency class balancing")
    parser.add_argument("--return-weight", action="store_true", help="Weight samples by future price move magnitude")
    parser.add_argument("--return-weight-scale", type=float, default=50.0)
    parser.add_argument("--focal-loss", action="store_true", help="Use Focal Loss (gamma=2) instead of CE")
    parser.add_argument("--focal-gamma", type=float, default=2.0)

    # DeepLOB-GRU hyperparameters
    parser.add_argument("--conv-channels", type=int, default=32)
    parser.add_argument("--gru-hidden", type=int, default=64)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action="store_true")

    # TCN-LOB hyperparameters
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--no-attention-pool", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)

    horizon = args.horizon if args.horizon is not None else infer_horizon(args.label_col)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_files = list_parquet_files(args.data_dir)
    train_files, val_files = split_files_by_date(
        all_files, parse_range(args.train_range), parse_range(args.val_range)
    )

    print(f"Total files: {len(all_files)} | Train: {len(train_files)} | Val: {len(val_files)}")
    if not train_files or not val_files:
        raise RuntimeError("Empty train or validation file list; check --data-dir and date ranges.")

    if args.feature_cols_json:
        feature_cols = json.loads(Path(args.feature_cols_json).read_text(encoding="utf-8"))
    else:
        sample_df = add_engineered_features(pd.read_parquet(train_files[0]))
        feature_cols = get_feature_columns(sample_df, feature_set=args.feature_set)

    print(f"Selected {len(feature_cols)} features.")

    X_train, y_train, meta_train = build_windows_memmap(
        train_files,
        feature_cols=feature_cols,
        label_col=args.label_col,
        horizon=horizon,
        seq_len=args.seq_len,
        stride=args.train_stride,
        normalize=args.normalize,
        max_samples=args.max_train_samples,
    )
    X_val, y_val, meta_val = build_windows_memmap(
        val_files,
        feature_cols=feature_cols,
        label_col=args.label_col,
        horizon=horizon,
        seq_len=args.seq_len,
        stride=args.val_stride,
        normalize=args.normalize,
        max_samples=args.max_val_samples,
    )

    w_train = make_return_weights(meta_train, args.return_weight_scale) if args.return_weight else np.ones(len(y_train), dtype=np.float32)
    w_val = make_return_weights(meta_val, args.return_weight_scale) if args.return_weight else np.ones(len(y_val), dtype=np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long(), torch.from_numpy(w_train).float())
    val_ds = TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long(), torch.from_numpy(w_val).float())

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_mem)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {
        "dropout": args.dropout,
        "conv_channels": args.conv_channels,
        "gru_hidden": args.gru_hidden,
        "gru_layers": args.gru_layers,
        "bidirectional": args.bidirectional,
        "hidden_dim": args.hidden_dim,
        "levels": args.levels,
        "kernel_size": args.kernel_size,
        "use_attention_pool": not args.no_attention_pool,
    }
    model = build_model(args.model, input_dim=len(feature_cols), num_classes=3, **model_kwargs).to(device)

    class_weights = compute_class_weights(y_train, num_classes=3).to(device) if args.class_weight else None
    if args.focal_loss:
        criterion: nn.Module = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    history = []

    sanitized_args = dict(vars(args))
    sanitized_args["data_dir"] = os.path.basename(os.path.normpath(args.data_dir))

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]")
        for xb, yb, wb in pbar:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = (criterion(logits, yb) * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, criterion)
        train_loss = float(np.mean(train_losses))

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": scheduler.get_last_lr()[0],
        })
        print(
            f"Epoch {epoch}: train_loss={train_loss:.5f} | val_loss={val_metrics['loss']:.5f} "
            f"| val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            ckpt = {
                "model_name": args.model,
                "model_kwargs": model_kwargs,
                "state_dict": model.state_dict(),
                "feature_cols": feature_cols,
                "label_col": args.label_col,
                "horizon": horizon,
                "seq_len": args.seq_len,
                "normalize": args.normalize,
                "feature_set": args.feature_set,
                "num_classes": 3,
                "best_val_loss": best_val_loss,
                "args": sanitized_args,
            }
            ckpt_path = output_dir / f"best_{args.model}_{args.label_col}.pt"
            torch.save(ckpt, ckpt_path)
            print(f"  -> Saved best checkpoint: {ckpt_path}")

    hist_path = output_dir / f"history_{args.model}_{args.label_col}.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"Saved training history: {hist_path}\n\nFinal Validation Report:\n{val_metrics['report']}")


if __name__ == "__main__":
    main()
