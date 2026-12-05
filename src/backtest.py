"""Fee-aware LOB backtesting engine with margin policy search and Oracle ceiling diagnostics."""

from __future__ import annotations

import argparse
import json
from typing import Iterable

import numpy as np
import pandas as pd


def to_price(midprice: np.ndarray | pd.Series, price_is_relative: bool = True) -> np.ndarray:
    """Convert normalized relative mid-price to effective execution price `y = 1 + midprice`."""
    mid = np.asarray(midprice, dtype=np.float64)
    return 1.0 + mid if price_is_relative else mid


def macro_f1_score_manual(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[int, ...] = (0, 1, 2)) -> float:
    """Zero-dependency multi-class macro-F1 calculation."""
    f1s = []
    for c in labels:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def confusion_matrix_manual(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[int, ...] = (0, 1, 2)) -> np.ndarray:
    mat = np.zeros((len(labels), len(labels)), dtype=int)
    idx = {label: i for i, label in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            mat[idx[t], idx[p]] += 1
    return mat


def proba_to_action(
    proba: np.ndarray,
    policy: str = "margin",
    prob_threshold: float = 0.0,
    margin_threshold: float = 0.0,
) -> np.ndarray:
    """
    Map 3-class probabilities `[p_down, p_hold, p_up]` into trading actions:
        0 = Short, 1 = Hold, 2 = Long.
    """
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or proba.shape[1] != 3:
        raise ValueError("`proba` must have shape (N, 3) ordered as [p_down, p_hold, p_up].")

    if policy == "argmax_raw":
        return np.argmax(proba, axis=1).astype(int)

    if policy == "argmax_conf":
        action = np.argmax(proba, axis=1)
        max_prob = np.max(proba, axis=1)
        return np.where(max_prob >= prob_threshold, action, 1).astype(int)

    if policy == "margin":
        score = proba[:, 2] - proba[:, 0]  # p_up - p_down
        action = np.ones(len(proba), dtype=int)
        action[score > margin_threshold] = 2
        action[score < -margin_threshold] = 0
        return action.astype(int)

    raise ValueError(f"Unknown decision policy: {policy!r}")


def official_pnl(
    action: np.ndarray,
    mid_t: np.ndarray,
    mid_tn: np.ndarray,
    fee_rate: float = 0.0001,
    price_is_relative: bool = True,
) -> np.ndarray:
    """
    Official competition per-sample return with two-sided transaction cost (default 1 bp per leg):
        pnl = [signal * (y_tn - y_t) - fee * |signal| * (y_t + y_tn)] / y_t
    """
    action = np.asarray(action, dtype=int)
    y_t = to_price(mid_t, price_is_relative=price_is_relative)
    y_tn = to_price(mid_tn, price_is_relative=price_is_relative)

    signal = action - 1  # -1 (short), 0 (hold), +1 (long)
    numerator = signal * (y_tn - y_t) - fee_rate * np.abs(signal) * (y_t + y_tn)
    pnl = numerator / y_t
    return np.where(np.isfinite(pnl), pnl, 0.0)


def oracle_best_action(
    mid_t: np.ndarray,
    mid_tn: np.ndarray,
    fee_rate: float = 0.0001,
    price_is_relative: bool = True,
) -> np.ndarray:
    """Ex-post optimal action under transaction costs (diagnostic upper bound only)."""
    y_t = to_price(mid_t, price_is_relative=price_is_relative)
    y_tn = to_price(mid_tn, price_is_relative=price_is_relative)

    reward_short = -(y_tn - y_t) - fee_rate * (y_t + y_tn)
    reward_hold = np.zeros_like(y_t)
    reward_long = (y_tn - y_t) - fee_rate * (y_t + y_tn)

    rewards = np.stack([reward_short, reward_hold, reward_long], axis=1)
    return np.argmax(rewards, axis=1).astype(int)


def run_backtest_from_df(
    df: pd.DataFrame,
    prob_cols: tuple[str, str, str] = ("p_down", "p_hold", "p_up"),
    label_col: str = "true_label",
    mid_t_col: str = "mid_t",
    mid_tn_col: str = "mid_tn",
    timestamp_col: str | None = None,
    fee_rate: float = 0.0001,
    policy: str = "margin",
    prob_threshold: float = 0.0,
    margin_threshold: float = 0.0,
    price_is_relative: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate trading policy on probability predictions and compute PnL + Oracle diagnostics."""
    required_cols = list(prob_cols) + [label_col, mid_t_col, mid_tn_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    proba = df[list(prob_cols)].to_numpy(dtype=np.float64)
    true_label = df[label_col].to_numpy(dtype=int)
    mid_t = df[mid_t_col].to_numpy(dtype=np.float64)
    mid_tn = df[mid_tn_col].to_numpy(dtype=np.float64)

    action = proba_to_action(
        proba=proba,
        policy=policy,
        prob_threshold=prob_threshold,
        margin_threshold=margin_threshold,
    )
    pnl = official_pnl(
        action=action,
        mid_t=mid_t,
        mid_tn=mid_tn,
        fee_rate=fee_rate,
        price_is_relative=price_is_relative,
    )

    trade_mask = action != 1
    n_samples = len(df)
    n_trade = int(trade_mask.sum())

    official_cum_return = float(pnl.sum())
    avg_return_per_trade = float(pnl[trade_mask].mean()) if n_trade > 0 else 0.0
    win_rate = float((pnl[trade_mask] > 0).mean()) if n_trade > 0 else 0.0

    accuracy = float((action == true_label).mean())
    macro_f1 = macro_f1_score_manual(true_label, action)
    cm = confusion_matrix_manual(true_label, action)

    best_action = oracle_best_action(mid_t=mid_t, mid_tn=mid_tn, fee_rate=fee_rate, price_is_relative=price_is_relative)
    oracle_pnl = official_pnl(action=best_action, mid_t=mid_t, mid_tn=mid_tn, fee_rate=fee_rate, price_is_relative=price_is_relative)
    oracle_cum_return = float(oracle_pnl.sum())
    capture_ratio = official_cum_return / oracle_cum_return if abs(oracle_cum_return) > 1e-12 else float("nan")

    pnl_ordered = pnl[np.argsort(df[timestamp_col].to_numpy())] if (timestamp_col and timestamp_col in df.columns) else pnl
    nav = np.cumprod(1.0 + pnl_ordered)
    if len(nav) > 0:
        peak = np.maximum.accumulate(nav)
        drawdown = (nav - peak) / peak
        final_nav_geom = float(nav[-1])
        max_drawdown_geom = float(drawdown.min())
    else:
        final_nav_geom, max_drawdown_geom = 1.0, 0.0

    summary = {
        "policy": policy,
        "fee_rate": fee_rate,
        "prob_threshold": prob_threshold,
        "margin_threshold": margin_threshold,
        "price_is_relative": price_is_relative,
        "n_samples": n_samples,
        "n_trade": n_trade,
        "trade_ratio": n_trade / n_samples if n_samples > 0 else 0.0,
        "official_cum_return": official_cum_return,
        "avg_return_per_trade": avg_return_per_trade,
        "win_rate": win_rate,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "pred_down": int((action == 0).sum()),
        "pred_hold": int((action == 1).sum()),
        "pred_up": int((action == 2).sum()),
        "true_down": int((true_label == 0).sum()),
        "true_hold": int((true_label == 1).sum()),
        "true_up": int((true_label == 2).sum()),
        "oracle_cum_return": oracle_cum_return,
        "capture_ratio_vs_oracle": capture_ratio,
        "final_nav_geom": final_nav_geom,
        "max_drawdown_geom": max_drawdown_geom,
        "confusion_matrix": cm.tolist(),
    }

    detail = df.copy()
    detail["pred_action"] = action
    detail["pnl"] = pnl
    detail["oracle_action"] = best_action
    detail["oracle_pnl"] = oracle_pnl
    return summary, detail


def grid_search_thresholds(
    df: pd.DataFrame,
    policy: str = "margin",
    thresholds: Iterable[float] | None = None,
    fee_rate: float = 0.0001,
    price_is_relative: bool = True,
    prob_cols: tuple[str, str, str] = ("p_down", "p_hold", "p_up"),
    label_col: str = "true_label",
    mid_t_col: str = "mid_t",
    mid_tn_col: str = "mid_tn",
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.0, 0.50, 21) if policy == "margin" else np.linspace(0.35, 0.95, 13)

    rows = []
    for th in thresholds:
        summary, _ = run_backtest_from_df(
            df=df,
            prob_cols=prob_cols,
            label_col=label_col,
            mid_t_col=mid_t_col,
            mid_tn_col=mid_tn_col,
            fee_rate=fee_rate,
            policy=policy,
            prob_threshold=float(th) if policy == "argmax_conf" else 0.0,
            margin_threshold=float(th) if policy == "margin" else 0.0,
            price_is_relative=price_is_relative,
        )
        rows.append(summary)
        if policy == "argmax_raw":
            break

    return pd.DataFrame(rows).sort_values("official_cum_return", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fee-adjusted LOB backtest & threshold grid search.")
    parser.add_argument("--csv", type=str, required=True, help="Inference probability CSV")
    parser.add_argument("--p-down-col", type=str, default="p_down")
    parser.add_argument("--p-hold-col", type=str, default="p_hold")
    parser.add_argument("--p-up-col", type=str, default="p_up")
    parser.add_argument("--label-col", type=str, default="true_label")
    parser.add_argument("--mid-t-col", type=str, default="mid_t")
    parser.add_argument("--mid-tn-col", type=str, default="mid_tn")
    parser.add_argument("--timestamp-col", type=str, default=None)
    parser.add_argument("--fee-rate", type=float, default=0.0001)
    parser.add_argument("--policy", type=str, default="margin", choices=["argmax_raw", "argmax_conf", "margin"])
    parser.add_argument("--prob-threshold", type=float, default=0.0)
    parser.add_argument("--margin-threshold", type=float, default=0.23)
    parser.add_argument("--price-is-relative", action="store_true", default=True)
    parser.add_argument("--price-is-absolute", action="store_false", dest="price_is_relative")
    parser.add_argument("--save-detail", type=str, default=None)
    parser.add_argument("--save-summary", type=str, default=None)
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--thresholds", type=str, default=None)
    parser.add_argument("--save-grid", type=str, default=None)

    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    prob_cols = (args.p_down_col, args.p_hold_col, args.p_up_col)

    if args.grid:
        thresholds = [float(x) for x in args.thresholds.split(",")] if args.thresholds else None
        grid_df = grid_search_thresholds(
            df=df,
            policy=args.policy,
            thresholds=thresholds,
            fee_rate=args.fee_rate,
            price_is_relative=args.price_is_relative,
            prob_cols=prob_cols,
            label_col=args.label_col,
            mid_t_col=args.mid_t_col,
            mid_tn_col=args.mid_tn_col,
        )
        show_cols = [
            c for c in (
                "policy", "prob_threshold", "margin_threshold", "official_cum_return",
                "trade_ratio", "win_rate", "avg_return_per_trade", "accuracy", "macro_f1",
                "capture_ratio_vs_oracle",
            )
            if c in grid_df.columns
        ]
        print("\n========== GRID SEARCH RESULT ==========")
        print(grid_df[show_cols].head(20).to_string(index=False))
        if args.save_grid:
            grid_df.to_csv(args.save_grid, index=False)
            print(f"\nSaved grid table: {args.save_grid}")
        return

    summary, detail = run_backtest_from_df(
        df=df,
        prob_cols=prob_cols,
        label_col=args.label_col,
        mid_t_col=args.mid_t_col,
        mid_tn_col=args.mid_tn_col,
        timestamp_col=args.timestamp_col,
        fee_rate=args.fee_rate,
        policy=args.policy,
        prob_threshold=args.prob_threshold,
        margin_threshold=args.margin_threshold,
        price_is_relative=args.price_is_relative,
    )

    print("\n========== BACKTEST SUMMARY ==========")
    for k, v in summary.items():
        if k != "confusion_matrix":
            print(f"{k}: {v}")
    print("\nConfusion Matrix (rows=true, cols=pred):\n", np.array(summary["confusion_matrix"]))

    if args.save_detail:
        detail.to_csv(args.save_detail, index=False)
    if args.save_summary:
        with open(args.save_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
