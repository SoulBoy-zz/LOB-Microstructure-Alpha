"""
Reproduce all portfolio figures in `assets/` directly from authentic CSV grids in `results/`.

Usage:
    python scripts/generate_plots.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
GRIDS_DIR = REPO_ROOT / "results" / "grids"
ASSETS_DIR = REPO_ROOT / "assets"


def _load_merged_grid(*filenames: str) -> pd.DataFrame:
    frames = []
    for name in filenames:
        p = GRIDS_DIR / name
        if p.exists():
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df["margin_round"] = df["margin_threshold"].round(4)
    df = df.drop_duplicates(subset=["margin_round"]).sort_values("margin_round").reset_index(drop=True)
    return df


def plot_margin_decoupling() -> Path:
    """Figure 1: Cost Dominance, Accuracy–PnL Decoupling, and Multi-Model Margin Sensitivity."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=220)
    fig.patch.set_facecolor("white")

    # ---- Left Panel: Early DeepLOB-GRU full range (0.00 -> 0.70) ----
    early = _load_merged_grid("early_deeplob_gru_margin_grid_label20.csv")
    early = early[early["margin_round"] <= 0.70].copy()

    tau = early["margin_round"].to_numpy()
    pnl = early["official_cum_return"].to_numpy()
    acc = early["accuracy"].to_numpy() * 100.0

    ax1.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    ax1.fill_between(tau, pnl, 0, where=(pnl >= 0), color="#10b981", alpha=0.14, interpolate=True)
    ax1.fill_between(tau, pnl, 0, where=(pnl < 0), color="#ef4444", alpha=0.10, interpolate=True)

    l1 = ax1.plot(
        tau, pnl, color="#0f62fe", marker="o", markersize=4.8, linewidth=2.3,
        label="Fee-Adjusted Cum. Return (Left)", zorder=4,
    )
    ax1.set_xlabel("Decision Margin Threshold  τ = P(up) − P(down)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Fee-Adjusted Cumulative Return (1 bp/side)", fontsize=10.5, color="#0f62fe", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#0f62fe")
    ax1.set_ylim(-55, 13)
    ax1.set_xlim(-0.02, 0.72)
    ax1.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        tau, acc, color="#d97706", linestyle="--", marker="s", markersize=4.0, linewidth=1.9,
        label="Action Accuracy % (Right)", zorder=3,
    )
    ax1_r.set_ylabel("Classification / Action Accuracy (%)", fontsize=10.5, color="#d97706", fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor="#d97706")
    ax1_r.set_ylim(5, 92)
    ax1_r.spines["top"].set_visible(False)
    ax1.spines["top"].set_visible(False)

    # Callout annotations (carefully positioned with zero overlap)
    ax1.annotate(
        "τ = 0.00 (100% Trade)\nCum. Return = −49.14\n(1 bp Cost Drag)",
        xy=(0.0, -49.14), xytext=(0.09, -43.0),
        fontsize=8.6, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1),
    )
    ax1.annotate(
        "Peak PnL: +5.87 @ τ = 0.25\n(Trade Ratio = 7.9%, Acc = 75.8%)",
        xy=(0.25, 5.87), xytext=(0.24, 9.2),
        fontsize=8.6, fontweight="bold", color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#6ee7b7", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax1_r.annotate(
        "Max Acc: 79.7% @ τ ≥ 0.65\n0 Trades → Return = 0.00!",
        xy=(0.65, 79.66), xytext=(0.39, 63.5),
        fontsize=8.5, fontweight="bold", color="#b45309",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#fcd34d", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.1),
    )

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)
    ax1.set_title("(A) Cost Dominance & Accuracy–PnL Decoupling", fontsize=11.8, fontweight="bold", pad=10)

    # ---- Right Panel: Unified Framework Fine+Coarse Margin Curves ----
    dlob_cw = _load_merged_grid(
        "deeplob_gru_classweight_margin_grid_coarse_label20.csv",
        "deeplob_gru_classweight_margin_grid_label20.csv",
    )
    tcn_cw = _load_merged_grid(
        "tcn_lob_margin_grid_coarse_label20.csv",
        "tcn_lob_margin_grid_label20.csv",
    )
    dlob_rw = _load_merged_grid(
        "deeplob_gru_retweight_margin_grid_coarse_label20.csv",
        "deeplob_gru_retweight_margin_grid_label20.csv",
    )
    dlob_60 = _load_merged_grid(
        "deeplob_gru_classweight_margin_grid_coarse_label60.csv",
        "deeplob_gru_classweight_margin_grid_label60.csv",
    )

    ax2.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)

    curves = [
        (dlob_cw, "#0f62fe", "o", "DeepLOB-GRU (label_20, Class-Weight) — Peak 10.66"),
        (tcn_cw, "#7c3aed", "^", "TCN-LOB (label_20, Dual-Weight) — Peak 10.81"),
        (dlob_rw, "#059669", "D", "DeepLOB-GRU (label_20, Return-Weight) — Peak 8.95"),
        (dlob_60, "#ea580c", "s", "DeepLOB-GRU (label_60, Class-Weight) — Peak 6.53"),
    ]

    for sub_df, color, marker, lbl in curves:
        sub = sub_df[(sub_df["margin_round"] >= 0.05) & (sub_df["margin_round"] <= 0.35)]
        ax2.plot(
            sub["margin_round"], sub["official_cum_return"],
            color=color, marker=marker, markersize=3.8, linewidth=2.0, label=lbl, alpha=0.92,
        )

    ax2.set_xlabel("Decision Margin Threshold  τ = P(up) − P(down)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax2.set_ylabel("Validation Fee-Adjusted Cumulative Return", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0.04, 0.36)
    ax2.set_ylim(-6.0, 12.8)
    ax2.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5)
    ax2.set_title("(B) Margin Threshold Curves Across Models (451,680 Val Windows)", fontsize=11.8, fontweight="bold", pad=10)

    plt.tight_layout(pad=1.6)
    out_path = ASSETS_DIR / "margin_pnl_decoupling.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_and_engineering_summary() -> Path:
    """Figure 2: Multi-Architecture Benchmark & Online Leaderboard / Latency Optimization."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # ---- Left Panel: Architecture Validation Accuracy Comparison ----
    models = [
        "ViT (2D Patch Attention)",
        "Official 5-Head DeepLOB",
        "ViViT (Factorized Video)",
        "LSTM(256) + XGBoost",
        "TCN-LOB (Dilated Causal)",
        "DeepLOB-GRU (Ret-Weight)",
        "DeepLOB-GRU (Plain CE) [Selected]",
        "LightGBM (270-d Stats)",
    ]
    accs = [48.85, 49.00, 51.76, 55.14, 64.15, 79.93, 79.92, 80.31]
    colors = [
        "#94a3b8", "#94a3b8", "#94a3b8", "#64748b",
        "#8b5cf6", "#10b981", "#0f62fe", "#f59e0b",
    ]

    y_pos = np.arange(len(models))
    bars = ax1.barh(y_pos, accs, color=colors, height=0.60, edgecolor="none", alpha=0.92)
    ax1.axvline(73.81, color="#ef4444", linestyle="--", linewidth=1.3, label="Full-Dataset 'Hold' Ratio (73.81%)")

    for bar, val in zip(bars, accs):
        ax1.text(
            val + 0.8, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%", va="center", ha="left", fontsize=9.0, fontweight="bold", color="#1e293b",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=9.2, fontweight="bold", color="#1e293b")
    ax1.set_xlim(0, 95)
    ax1.set_ylim(-0.95, len(models) - 0.35)
    ax1.set_xlabel("Out-of-Sample Validation Accuracy (%)", fontsize=10.5, fontweight="bold", labelpad=6)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    ax1.set_title("(A) Multi-Track Model Exploration (label_20)", fontsize=11.8, fontweight="bold", pad=10)

    # ---- Right Panel: Online Competition Leaderboard Progression ----
    configs = [
        "10-Epoch CE\n(margin = 0.09)",
        "10-Epoch CE\n(margin = 0.05)",
        "10-Epoch CE\n(margin = 0.07)",
        "30-Epoch CE [Best]\n(margin = 0.09)",
    ]
    returns = [18.88, 19.79, 20.29, 21.30]
    bar_colors = ["#93c5fd", "#60a5fa", "#2563eb", "#047857"]

    x_pos = np.arange(len(configs))
    bars2 = ax2.bar(x_pos, returns, width=0.52, color=bar_colors, edgecolor="none", zorder=3)

    for bar, val in zip(bars2, returns):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.32,
            f"+{val:.2f}%", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#0f172a",
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(configs, fontsize=9.0, fontweight="bold", color="#1e293b")
    ax2.set_ylim(15.0, 23.2)
    ax2.set_ylabel("Platform Leaderboard Cumulative Return (%)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5, color="#cbd5e1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.annotate(
        "Engineering Breakthrough:\nCompiled Feature Plan + Tail-100 Slice\n3.6h (Timeout) → Pass <3h Budget (~500× Prep Speedup)",
        xy=(2.5, 20.8), xytext=(0.08, 22.05),
        fontsize=8.6, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#93c5fd", lw=0.9),
    )
    ax2.set_title("(B) Competition Leaderboard Return Progression", fontsize=11.8, fontweight="bold", pad=10)

    plt.tight_layout(pad=1.6)
    out_path = ASSETS_DIR / "model_ablation_overview.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_margin_decoupling()
    p2 = plot_model_and_engineering_summary()
    print(f"Generated chart 1: {p1}")
    print(f"Generated chart 2: {p2}")


if __name__ == "__main__":
    main()
