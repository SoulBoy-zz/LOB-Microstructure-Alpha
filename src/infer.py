"""Export out-of-sample class probabilities and mid-prices to CSV for fee-aware backtesting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import build_windows_from_files, list_parquet_files, split_files_by_date
from src.models import build_model


def parse_range(s: str) -> tuple[int, int]:
    a, b = s.split(":")
    return int(a), int(b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run out-of-sample inference and export probabilities.")
    parser.add_argument("--data-dir", required=True, help="Directory of snapshot parquet files")
    parser.add_argument("--checkpoint", required=True, help="Path to trained .pt checkpoint")
    parser.add_argument("--out-csv", required=True, help="Output CSV path for backtest engine")
    parser.add_argument("--eval-range", default="96:120", help="Evaluation trading date range start:end")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    feature_cols = ckpt["feature_cols"]
    label_col = ckpt["label_col"]
    horizon = ckpt["horizon"]
    seq_len = ckpt["seq_len"]
    normalize = ckpt["normalize"]
    model_name = ckpt["model_name"]
    model_kwargs = ckpt["model_kwargs"]

    all_files = list_parquet_files(args.data_dir)
    _, eval_files = split_files_by_date(
        all_files, train_range=(-999999, -999998), val_range=parse_range(args.eval_range)
    )
    if not eval_files:
        raise RuntimeError("No parquet files matched --eval-range; verify --data-dir and --eval-range.")

    X, y, meta = build_windows_from_files(
        eval_files,
        feature_cols=feature_cols,
        label_col=label_col,
        horizon=horizon,
        seq_len=seq_len,
        stride=args.stride,
        normalize=normalize,
        max_samples=args.max_samples,
    )

    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, input_dim=len(feature_cols), num_classes=3, **model_kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    probs, preds = [], []
    with torch.inference_mode():
        for xb, _ in tqdm(loader, desc="infer"):
            logits = model(xb.to(device))
            p = torch.softmax(logits, dim=1).cpu().numpy()
            probs.append(p)
            preds.append(p.argmax(axis=1))

    probs_arr = np.concatenate(probs, axis=0)
    preds_arr = np.concatenate(preds, axis=0)

    out = meta.copy()
    out.insert(0, "sample_id", np.arange(len(out)))
    out.insert(1, "model_name", model_name)
    out.insert(2, "horizon", label_col)
    out["true_label"] = y
    out["pred_label"] = preds_arr
    out["p_down"] = probs_arr[:, 0]
    out["p_hold"] = probs_arr[:, 1]
    out["p_up"] = probs_arr[:, 2]

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = out.sort_values(["sym", "date", "time", "row_index"]).reset_index(drop=True)
    out.to_csv(out_path, index=False)
    print(f"Saved inference CSV ({len(out):,} samples): {out_path}")


if __name__ == "__main__":
    main()
