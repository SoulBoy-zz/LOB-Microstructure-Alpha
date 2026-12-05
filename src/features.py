"""Microstructure feature engineering, strict time-series splitting, and leak-free windowing."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd

LABEL_COLS = ["label_5", "label_10", "label_20", "label_40", "label_60"]
FUTURE_PRICE_COLS = ["future_midprice", "midprice_5", "midprice_10", "midprice_20", "midprice_40", "midprice_60"]


def infer_horizon(label_col: str) -> int:
    """Parse prediction horizon from label column name (e.g. 'label_20' -> 20)."""
    try:
        return int(str(label_col).split("_")[1])
    except Exception as exc:
        raise ValueError(
            f"Cannot infer horizon from label_col={label_col!r}; expected label_5/10/20/40/60."
        ) from exc


def parse_filename(filepath: str | os.PathLike) -> tuple[int, int, str] | None:
    """Parse `snapshot_sym0_date12_am.parquet` into `(sym=0, date=12, session='am')`."""
    basename = os.path.basename(str(filepath))
    match = re.match(r"snapshot_sym(\d+)_date(\d+)_(am|pm)\.parquet", basename)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), match.group(3)


def list_parquet_files(data_dir: str | Path) -> list[Path]:
    """Return snapshot parquet files sorted deterministically by (sym, date, session)."""
    files = list(Path(data_dir).glob("snapshot_sym*_date*_*m.parquet"))

    def sort_key(f: Path) -> tuple[int, int, int]:
        info = parse_filename(f)
        if info is None:
            return (9999, 9999, 0)
        sym, date, session = info
        return (sym, date, 0 if session == "am" else 1)

    return sorted(files, key=sort_key)


def split_files_by_date(
    files: Iterable[str | Path],
    train_range: tuple[int, int],
    val_range: tuple[int, int],
) -> tuple[list[Path], list[Path]]:
    """Chronological split by trading date `[start, end)` to prevent temporal leakage."""
    train_files, val_files = [], []
    for f in files:
        info = parse_filename(f)
        if info is None:
            continue
        _, date, _ = info
        if train_range[0] <= date < train_range[1]:
            train_files.append(Path(f))
        elif val_range[0] <= date < val_range[1]:
            val_files.append(Path(f))
    return train_files, val_files


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct 10-level order-book microstructure and net order-flow features."""
    df = df.copy()
    eps = 1e-8

    for i in range(1, 11):
        bid, ask = f"bid{i}", f"ask{i}"
        bsize, asize = f"bsize{i}", f"asize{i}"

        if bid in df.columns and ask in df.columns:
            df[f"spread{i}"] = df[ask] - df[bid]
            df[f"level_mid{i}"] = 0.5 * (df[ask] + df[bid])
            if "midprice" in df.columns:
                df[f"bid_diff{i}"] = df[bid] - df["midprice"]
                df[f"ask_diff{i}"] = df[ask] - df["midprice"]

        if all(c in df.columns for c in (bid, ask, bsize, asize)):
            df[f"wap{i}"] = (df[bid] * df[asize] + df[ask] * df[bsize]) / (df[asize] + df[bsize] + eps)
            df[f"imbalance{i}"] = (df[bsize] - df[asize]) / (df[bsize] + df[asize] + eps)

    bsize_cols_5 = [f"bsize{i}" for i in range(1, 6) if f"bsize{i}" in df.columns]
    asize_cols_5 = [f"asize{i}" for i in range(1, 6) if f"asize{i}" in df.columns]
    bsize_cols_10 = [f"bsize{i}" for i in range(1, 11) if f"bsize{i}" in df.columns]
    asize_cols_10 = [f"asize{i}" for i in range(1, 11) if f"asize{i}" in df.columns]

    if bsize_cols_5 and asize_cols_5:
        bid_sum = df[bsize_cols_5].sum(axis=1)
        ask_sum = df[asize_cols_5].sum(axis=1)
        df["total_bsize5"] = bid_sum
        df["total_asize5"] = ask_sum
        df["imbalance5_all"] = (bid_sum - ask_sum) / (bid_sum + ask_sum + eps)

    if bsize_cols_10 and asize_cols_10:
        bid_sum = df[bsize_cols_10].sum(axis=1)
        ask_sum = df[asize_cols_10].sum(axis=1)
        df["total_bsize10"] = bid_sum
        df["total_asize10"] = ask_sum
        df["imbalance10_all"] = (bid_sum - ask_sum) / (bid_sum + ask_sum + eps)

    # Net order-flow intensity & cumulative imbalance: (limit_buy + market_buy - cancel_buy) - sell_side
    if all(c in df.columns for c in ("lb_intst", "mb_intst", "cb_intst", "la_intst", "ma_intst", "ca_intst")):
        df["net_order_flow_intst"] = (
            df["lb_intst"] + df["mb_intst"] - df["cb_intst"]
            - df["la_intst"] - df["ma_intst"] + df["ca_intst"]
        )

    if all(c in df.columns for c in ("lb_acc", "mb_acc", "cb_acc", "la_acc", "ma_acc", "ca_acc")):
        df["net_order_flow_acc"] = (
            df["lb_acc"] + df["mb_acc"] - df["cb_acc"]
            - df["la_acc"] - df["ma_acc"] + df["ca_acc"]
        )

    if "amount_delta" in df.columns:
        df["log_amount_delta"] = np.log1p(np.maximum(df["amount_delta"].astype(float), 0.0))

    if "volume_delta" in df.columns:
        df["log_volume_delta"] = np.log1p(np.maximum(df["volume_delta"].astype(float), 0.0))

    return df


def get_feature_columns(
    df: pd.DataFrame,
    feature_set: Literal["official5", "core", "all_numeric"] = "core",
    explicit_cols: list[str] | None = None,
) -> list[str]:
    """Select ordered model input features while strictly excluding targets and future prices."""
    if explicit_cols:
        return [c for c in explicit_cols if c in df.columns]

    exclude = set(["sym", "date", "time", "midprice"] + LABEL_COLS + FUTURE_PRICE_COLS)

    if feature_set == "official5":
        cols = ["amount_delta"]
        for prefix in ("bid", "bsize", "ask", "asize"):
            cols += [f"{prefix}{i}" for i in range(1, 6)]
        return [c for c in cols if c in df.columns]

    if feature_set == "core":
        cols: list[str] = []
        base = ["amount_delta", "volume_delta", "log_amount_delta", "log_volume_delta"]
        cols.extend([c for c in base if c in df.columns])

        for prefix in ("bid", "bsize", "ask", "asize"):
            cols += [f"{prefix}{i}" for i in range(1, 11) if f"{prefix}{i}" in df.columns]

        for prefix in ("spread", "level_mid", "bid_diff", "ask_diff", "wap", "imbalance"):
            cols += [c for c in df.columns if re.match(rf"^{prefix}\d+$", c)]

        extra = [
            "total_bsize5", "total_asize5", "imbalance5_all",
            "total_bsize10", "total_asize10", "imbalance10_all",
            "net_order_flow_intst", "net_order_flow_acc",
        ]
        cols += [c for c in extra if c in df.columns]

        order_flow_keywords = ("lb_", "mb_", "cb_", "la_", "ma_", "ca_", "net_")
        for c in df.columns:
            if c not in exclude and any(c.startswith(k) for k in order_flow_keywords):
                cols.append(c)

        seen, out = set(), []
        for c in cols:
            if c not in seen and c not in exclude:
                seen.add(c)
                out.append(c)
        return out

    if feature_set == "all_numeric":
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c not in exclude]

    raise ValueError(f"Unknown feature_set: {feature_set!r}")


def normalize_window(x: np.ndarray, mode: str = "window_zscore") -> np.ndarray:
    """Causal per-window normalization using only statistics inside the 100-tick history window."""
    x = x.astype(np.float32, copy=False)

    if mode == "none":
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "window_zscore":
        mean = np.nanmean(x, axis=0, keepdims=True)
        std = np.nanstd(x, axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        out = np.clip((x - mean) / std, -10.0, 10.0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if mode == "window_minmax":
        mn = np.nanmin(x, axis=0, keepdims=True)
        mx = np.nanmax(x, axis=0, keepdims=True)
        diff = mx - mn
        diff[diff < 1e-6] = 1.0
        out = (x - mn) / diff
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    raise ValueError(f"Unknown normalize mode: {mode!r}")


def _clean_feature_array(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Causal missing-value imputation: forward-fill past ticks only, then zero-fill leading NaNs."""
    return (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
        .to_numpy(np.float32)
    )


def build_windows_from_files(
    files: Iterable[str | Path],
    feature_cols: list[str],
    label_col: str,
    horizon: int,
    seq_len: int = 100,
    stride: int = 1,
    normalize: str = "window_zscore",
    max_samples: int | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build in-memory sliding windows `(N, seq_len, F)` strictly bounded within each session file."""
    file_list = list(files)
    xs, ys, metas = [], [], []
    total = 0

    for k, path in enumerate(file_list):
        if verbose:
            print(f"[{k + 1}/{len(file_list)}] loading {os.path.basename(str(path))}")

        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            print(f"  skipped (read error): {exc}")
            continue

        df = add_engineered_features(df)
        required = set(feature_cols + [label_col, "midprice"])
        missing = [c for c in required if c not in df.columns]
        if missing:
            print(f"  skipped (missing columns): {missing[:10]}")
            continue

        arr = _clean_feature_array(df, feature_cols)
        labels = df[label_col].to_numpy()
        mid = df["midprice"].to_numpy(np.float64)

        n = len(df)
        max_start = n - seq_len - horizon + 1
        if max_start <= 0:
            continue

        sym_vals = df["sym"].to_numpy() if "sym" in df.columns else np.full(n, -1)
        date_vals = df["date"].to_numpy() if "date" in df.columns else np.full(n, -1)
        time_vals = df["time"].to_numpy() if "time" in df.columns else np.arange(n)

        for start in range(0, max_start, stride):
            cur = start + seq_len - 1
            fut = cur + horizon
            y = labels[cur]
            if pd.isna(y) or not np.isfinite(mid[cur]) or not np.isfinite(mid[fut]):
                continue

            xs.append(normalize_window(arr[start : cur + 1], mode=normalize))
            ys.append(int(y))
            metas.append({
                "source_file": os.path.basename(str(path)),
                "sym": int(sym_vals[cur]) if pd.notna(sym_vals[cur]) else -1,
                "date": int(date_vals[cur]) if pd.notna(date_vals[cur]) else -1,
                "time": str(time_vals[cur]),
                "row_index": int(cur),
                "mid_t": float(mid[cur]),
                "mid_tn": float(mid[fut]),
            })
            total += 1

            if max_samples is not None and total >= max_samples:
                return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64), pd.DataFrame(metas)

    if not xs:
        raise RuntimeError("No valid windows constructed; verify data_dir, date ranges, and columns.")

    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype=np.int64), pd.DataFrame(metas)


def build_windows_memmap(
    files: Iterable[str | Path],
    feature_cols: list[str],
    label_col: str,
    horizon: int,
    seq_len: int = 100,
    stride: int = 1,
    normalize: str = "window_zscore",
    max_samples: int | None = None,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Two-pass disk-backed `np.memmap` window builder to avoid multi-dozen GB RAM spikes."""
    file_list = list(files)
    n_features = len(feature_cols)
    total = 0

    for k, path in enumerate(file_list):
        if verbose:
            print(f"[count {k + 1}/{len(file_list)}] {os.path.basename(str(path))}")

        try:
            df = pd.read_parquet(path)
        except Exception as exc:
            print(f"  skipped (read error): {exc}")
            continue

        df = add_engineered_features(df)
        required = set(feature_cols + [label_col, "midprice"])
        if any(c not in df.columns for c in required):
            continue

        labels = df[label_col].to_numpy()
        mid = df["midprice"].to_numpy(np.float64)
        n = len(df)
        max_start = n - seq_len - horizon + 1
        if max_start <= 0:
            continue

        for start in range(0, max_start, stride):
            cur = start + seq_len - 1
            fut = cur + horizon
            y = labels[cur]
            if pd.isna(y) or not np.isfinite(mid[cur]) or not np.isfinite(mid[fut]):
                continue
            total += 1
            if max_samples is not None and total >= max_samples:
                break
        if max_samples is not None and total >= max_samples:
            break

    if total == 0:
        raise RuntimeError("No valid windows constructed; verify data_dir, date ranges, and columns.")

    cache_dir = Path(os.environ.get("LOB_WINDOW_CACHE_DIR", "window_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"X_{uuid.uuid4().hex}.npy"
    print(
        f"Writing memmap cache: {cache_path} | shape=({total}, {seq_len}, {n_features}) "
        f"({total * seq_len * n_features * 4 / 1024**3:.2f} GiB)"
    )

    X = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.float32, shape=(total, seq_len, n_features)
    )
    y_arr = np.empty(total, dtype=np.int64)
    metas = []
    idx = 0

    for k, path in enumerate(file_list):
        if verbose:
            print(f"[write {k + 1}/{len(file_list)}] {os.path.basename(str(path))}")

        try:
            df = pd.read_parquet(path)
        except Exception:
            continue

        df = add_engineered_features(df)
        required = set(feature_cols + [label_col, "midprice"])
        if any(c not in df.columns for c in required):
            continue

        arr = _clean_feature_array(df, feature_cols)
        labels = df[label_col].to_numpy()
        mid = df["midprice"].to_numpy(np.float64)
        n = len(df)
        max_start = n - seq_len - horizon + 1
        if max_start <= 0:
            continue

        sym_vals = df["sym"].to_numpy() if "sym" in df.columns else np.full(n, -1)
        date_vals = df["date"].to_numpy() if "date" in df.columns else np.full(n, -1)
        time_vals = df["time"].to_numpy() if "time" in df.columns else np.arange(n)

        for start in range(0, max_start, stride):
            if idx >= total:
                break
            cur = start + seq_len - 1
            fut = cur + horizon
            y = labels[cur]
            if pd.isna(y) or not np.isfinite(mid[cur]) or not np.isfinite(mid[fut]):
                continue

            X[idx] = normalize_window(arr[start : cur + 1], mode=normalize)
            y_arr[idx] = int(y)
            metas.append({
                "source_file": os.path.basename(str(path)),
                "sym": int(sym_vals[cur]) if pd.notna(sym_vals[cur]) else -1,
                "date": int(date_vals[cur]) if pd.notna(date_vals[cur]) else -1,
                "time": str(time_vals[cur]),
                "row_index": int(cur),
                "mid_t": float(mid[cur]),
                "mid_tn": float(mid[fut]),
            })
            idx += 1

        X.flush()
        if idx >= total:
            break

    X.flush()
    return X, y_arr, pd.DataFrame(metas)


# Backward-compatible alias
build_windows_from_files1 = build_windows_memmap
