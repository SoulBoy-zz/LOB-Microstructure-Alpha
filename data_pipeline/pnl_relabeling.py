"""
Fee-adjusted PnL target relabeling pipeline.

Reframes 3-class mid-price direction labels into fee-adjusted optimal trading actions
(`0 = Short`, `1 = Hold`, `2 = Long`) subject to a configurable dead-band `epsilon`,
strictly isolated within each `(symbol, date, session)` file to prevent cross-session leakage.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = {
    "label_5": 5,
    "label_10": 10,
    "label_20": 20,
    "label_40": 40,
    "label_60": 60,
}


def calc_action_pnl(
    action: int,
    midprice_t: pd.Series,
    midprice_tn: pd.Series,
    fee_rate: float = 0.0001,
) -> pd.Series:
    """Compute fee-adjusted net return for action `0` (short) or `2` (long) on relative price `1 + mid`."""
    direction = float(action - 1)
    gross_pnl = direction * (midprice_tn - midprice_t)
    cost = fee_rate * abs(direction) * ((midprice_tn + 1.0) + (midprice_t + 1.0))
    pnl = (gross_pnl - cost) / (midprice_t + 1.0)
    return pnl.where(midprice_tn.notna(), np.nan).astype(np.float32)


def relabel_by_best_action(
    midprice_t: pd.Series,
    midprice_tn: pd.Series,
    fee_rate: float = 0.0001,
    epsilon: float = 0.0005,
) -> pd.Series:
    """Assign optimal action `{0, 1, 2}` only when net fee-adjusted PnL exceeds noise threshold `epsilon`."""
    pnl_short = calc_action_pnl(0, midprice_t, midprice_tn, fee_rate)
    pnl_long = calc_action_pnl(2, midprice_t, midprice_tn, fee_rate)

    best_action = pd.Series(1, index=midprice_t.index, dtype=np.float32)
    best_action.loc[(pnl_long > epsilon) & (pnl_long > pnl_short)] = 2
    best_action.loc[(pnl_short > epsilon) & (pnl_short > pnl_long)] = 0
    best_action = best_action.where(midprice_tn.notna(), np.nan)
    return best_action


def relabel_dataset(
    data_dir: str | Path,
    output_dir: str | Path,
    sym_ids: list[int],
    date_range: tuple[int, int],
    fee_rate: float = 0.0001,
    epsilon: float = 0.0005,
) -> None:
    """Relabel all snapshot parquet files strictly within each session (no cross-day shift leakage)."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    for sym in sym_ids:
        for date in range(*date_range):
            for session in ("am", "pm"):
                src_path = data_dir / f"snapshot_sym{sym}_date{date}_{session}.parquet"
                if not src_path.exists():
                    continue

                df = pd.read_parquet(src_path)
                midprice_t = df["midprice"].astype(np.float32)

                for label_col, horizon in HORIZONS.items():
                    midprice_tn = midprice_t.shift(-horizon)
                    df[f"midprice_{horizon}"] = midprice_tn
                    df[label_col] = relabel_by_best_action(
                        midprice_t, midprice_tn, fee_rate=fee_rate, epsilon=epsilon
                    )

                valid_mask = df[list(HORIZONS.keys())].notna().all(axis=1)
                out_df = df.loc[valid_mask].copy()
                out_path = output_dir / src_path.name
                out_df.to_parquet(out_path, index=False)
                total_files += 1

    print(f"Relabeled {total_files} session files -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Relabel LOB snapshots with fee-adjusted optimal actions.")
    parser.add_argument("--data-dir", default="./data/2026train_set", help="Raw snapshot parquet directory")
    parser.add_argument("--output-dir", default="./data/2026train_set_pnl", help="Output directory for PnL-relabeled data")
    parser.add_argument("--fee-rate", type=float, default=0.0001, help="Per-side transaction fee (default 1 bp)")
    parser.add_argument("--epsilon", type=float, default=0.0005, help="Minimum net return dead-band to trigger trade label")
    parser.add_argument("--num-symbols", type=int, default=5)
    parser.add_argument("--num-dates", type=int, default=120)
    args = parser.parse_args()

    relabel_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        sym_ids=list(range(args.num_symbols)),
        date_range=(0, args.num_dates),
        fee_rate=args.fee_rate,
        epsilon=args.epsilon,
    )


if __name__ == "__main__":
    main()
