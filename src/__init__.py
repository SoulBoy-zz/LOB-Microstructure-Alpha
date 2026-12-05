"""Core quantitative research, modeling, and fee-aware backtesting package for LOB prediction."""

from .features import (
    LABEL_COLS,
    add_engineered_features,
    build_windows_from_files,
    build_windows_memmap,
    get_feature_columns,
    infer_horizon,
    list_parquet_files,
    normalize_window,
    split_files_by_date,
)
from .models import DeepLOBGRU, TCNLOB, build_model
from .backtest import (
    grid_search_thresholds,
    official_pnl,
    oracle_best_action,
    proba_to_action,
    run_backtest_from_df,
)

__all__ = [
    "LABEL_COLS",
    "add_engineered_features",
    "build_windows_from_files",
    "build_windows_memmap",
    "get_feature_columns",
    "infer_horizon",
    "list_parquet_files",
    "normalize_window",
    "split_files_by_date",
    "DeepLOBGRU",
    "TCNLOB",
    "build_model",
    "grid_search_thresholds",
    "official_pnl",
    "oracle_best_action",
    "proba_to_action",
    "run_backtest_from_df",
]
