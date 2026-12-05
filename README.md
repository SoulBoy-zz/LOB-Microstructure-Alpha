# High-Frequency Limit Order Book (LOB) Mid-Price Prediction & Cost-Aware Execution

**English** | **[简体中文](README_zh.md)**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Task: High-Frequency LOB Alpha](https://img.shields.io/badge/Domain-Market%20Microstructure%20%26%20LOB-0F62FE)
![License: MIT](https://img.shields.io/badge/License-MIT-0B7A4B)

End-to-end quantitative research, deep spatio-temporal modeling, fee-aware backtesting, and compiled high-throughput inference pipeline developed for the **Liangwen Cup High-Frequency Limit Order Book Prediction Competition**.

Built on **2.40M tick-level Level-2 order-book snapshots** (`1,200` Parquet sessions = `5` equities × `120` trading days × AM/PM, `163` raw fields, 10-level bid/ask depth + order-flow streams), this project predicts 3-class mid-price movements over `5–60` tick horizons and optimizes directly for **fee-adjusted cumulative return (`1 bp` per-side cost)** under a strict **3-hour platform inference budget**.

---

## Key Highlights & Empirical Findings

| Dimension | Core Design / Finding | Verified Evidence |
|---|---|---|
| **Dataset & Task** | `100`-tick lookback × `130` engineered microstructure features predicting `{Short, Hold, Long}` (`label_20` primary) | `2,401,200` snapshots (`3s` interval); `73.81%` neutral class |
| **Production Model** | **DeepLOB-GRU** (2D Spatial CNN + Multi-Scale Inception + GRU + Margin Policy) | **+21.30%** platform leaderboard return (`30` epochs, `τ = 0.09`) |
| **Cost Dominance** | Raising decision margin $\tau = P(\text{up}) - P(\text{down})$ from `0.00` to `0.25` flips return from **−49.14** to **+5.87** (`10.66` on unified model) | Highest-accuracy threshold (`79.66%`) never trades and earns `0.00` — **accuracy and PnL decouple** |
| **Counter-Intuitive Ablation** | Plain Cross-Entropy **outperforms** inverse-frequency class weighting on live leaderboard evaluation | Preserving the natural `~74%` neutral prior prevents overfitting sparse, noisy directional ticks |
| **Alpha Ceiling Diagnostics** | Ex-post fee-adjusted Oracle upper bound (`219.60` across `451,680` validation windows) | Best offline models capture **~4.85%–4.92%** of theoretical Oracle alpha |
| **Inference Engineering** | **Compiled Feature Plan** + tail-100 slicing + vectorized `(B, T, R)` 3D NumPy execution | Eliminates `99.8%` redundant full-table ops (**~500× preprocessing speedup**), passing the 3h limit |

---

## Visual Evidence (Generated from Authentic Validation Grids)

### 1. Transaction Cost Dominance & Accuracy–PnL Decoupling
![Transaction Cost Dominance and Margin Curves](assets/margin_pnl_decoupling.png)

- **Panel (A)**: Trading every tick ($\tau = 0.00$, `100%` trade ratio) suffers catastrophic **`1 bp` per-side fee drag (`−49.14`)**. Filtering weak signals via $\tau = 0.25$ reduces trade frequency to `7.85%` and turns net cumulative return positive (**`+5.87`**). Conversely, maximizing classification accuracy (`79.66%` at $\tau \ge 0.65$) results in zero trades and zero PnL.
- **Panel (B)**: Across `451,680` chronological validation windows (`dates 96–119`), **DeepLOB-GRU** (`10.66` at $\tau = 0.23$, `15.6%` trade ratio) achieves comparable peak return to **TCN-LOB** (`10.81` at $\tau = 0.25$, `23.2%` trade ratio) with substantially cleaner signal selectivity and higher directional calibration.

### 2. Multi-Track Architecture Exploration & Leaderboard Progression
![Model Exploration and Leaderboard Progression](assets/model_ablation_overview.png)

---

## System Architecture

```mermaid
flowchart LR
    subgraph Data["1. Microstructure & Anti-Leakage"]
        A["Level-2 Snapshots (10-Level Depth + Order Flow)"] --> B["130-Dim Core Features (Spread, WAP, Imbalance, OFI)"]
        B --> C["Strict Date Split (0-95 / 96-119) & Per-Window Z-Score"]
    end

    subgraph Modeling["2. Multi-Track Modeling"]
        C --> D["DeepLOB-GRU (CNN + Inception + GRU)"]
        C --> E["Comparative Tracks (TCN, LightGBM-270d, LSTM-XGB, ViT/ViViT)"]
    end

    subgraph Strategy["3. Cost-Aware Execution"]
        D --> F["Margin Policy: P(up) - P(down) > tau"]
        F --> G["1bp Fee Backtest & Oracle Capture Diagnostics"]
    end

    subgraph Deploy["4. High-Throughput Serving"]
        D --> H["Feature Plan Opcode Compiler + Tail-100 3D NumPy (~500x Prep Speedup)"]
    end
```

---

## 5-Second Quickstart (No Proprietary Dataset Needed)

Because the raw competition Parquet dataset (`934 MB`) is proprietary, this repository includes a **pretrained 182 KB `DeepLOB-GRU` checkpoint** (`deployment/checkpoints/best_deeplob_gru_label20.pt`) and a **synthetic Level-2 LOB stream generator** matching the exact 163-column schema.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run end-to-end demo: Feature Plan micro-benchmark + GPU/CPU inference + 1bp fee backtest
python scripts/quickstart_demo.py

# 3. Reproduce the figures in assets/ from the authentic CSV grids in results/
python scripts/generate_plots.py
```

---

## Full Research & Backtesting Workflow

If you have local access to the competition snapshot files (`snapshot_sym{0..4}_date{0..119}_{am,pm}.parquet`):

### 1. (Optional) Fee-Adjusted Optimal Action Relabeling
```bash
python data_pipeline/pnl_relabeling.py \
  --data-dir ./data/2026train_set \
  --output-dir ./data/2026train_set_pnl \
  --fee-rate 0.0001 \
  --epsilon 0.0005
```

### 2. Train `DeepLOB-GRU` or `TCN-LOB` (7-Cell Ablation Support)
```bash
# Production configuration: Plain Cross-Entropy + 30 Epochs Cosine Annealing
python src/train.py \
  --data-dir ./data/2026train_set \
  --model deeplob_gru \
  --label-col label_20 \
  --feature-set core \
  --train-range 0:96 \
  --val-range 96:120 \
  --seq-len 100 \
  --train-stride 5 \
  --val-stride 1 \
  --epochs 30 \
  --output-dir outputs_deeplob_gru_ep30
```
Optional ablation flags: `--class-weight`, `--return-weight --return-weight-scale 50`, `--focal-loss --focal-gamma 2.0`.

### 3. Export Out-of-Sample Validation Probabilities & Run Margin Grid Search
```bash
python src/infer.py \
  --data-dir ./data/2026train_set \
  --checkpoint outputs_deeplob_gru_ep30/best_deeplob_gru_label_20.pt \
  --eval-range 96:120 \
  --out-csv results/deeplob_gru_label20_val.csv

python src/backtest.py \
  --csv results/deeplob_gru_label20_val.csv \
  --policy margin \
  --grid \
  --thresholds 0.00,0.05,0.10,0.15,0.20,0.22,0.23,0.24,0.25,0.30,0.35 \
  --save-grid results/grids/custom_margin_grid.csv
```

---

## Repository Structure

```text
├── README.md                        # English project documentation
├── README_zh.md                     # Chinese project documentation (简体中文)
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
│
├── assets/                          # Figures generated directly from results/grids/*.csv
│   ├── margin_pnl_decoupling.png    # Cost dominance & Accuracy-PnL decoupling curves
│   └── model_ablation_overview.png  # Multi-model accuracy & leaderboard progression
│
├── src/                             # Unified deep LOB research & backtesting framework
│   ├── features.py                  # 130-dim microstructure features, date splits, memmap builder
│   ├── models.py                    # DeepLOB-GRU & TCN-LOB PyTorch architectures
│   ├── train.py                     # Unified training CLI (CE / class-weight / return-weight / Focal)
│   ├── infer.py                     # Out-of-sample probability exporter
│   └── backtest.py                  # 1bp fee-adjusted backtester, grid search & Oracle diagnostics
│
├── deployment/                      # Competition submission package (<3h latency budget)
│   ├── Predictor.py                 # Compiled Feature Plan + batched 3D NumPy fast inference
│   ├── models.py                    # Standalone model definitions for container packaging
│   ├── config.json                  # Official evaluation schema & batch size config
│   └── checkpoints/                 # Pretrained 182 KB DeepLOB-GRU checkpoint (label_20)
│
├── data_pipeline/                   # Exploratory analysis & fee-aware target engineering
│   ├── data_check.ipynb             # Dataset integrity, missingness & horizon label distribution
│   └── pnl_relabeling.py            # Session-isolated fee-adjusted optimal action relabeling
│
├── benchmarks/                      # Secondary modeling tracks & falsified baselines
│   ├── README.md                    # Summary comparison across all 8 explored variants
│   ├── baseline_multitask/          # Official 5-head multi-horizon DeepLOB baseline
│   ├── lightgbm_270d/               # 270-dim windowed statistics GBDT
│   ├── lstm_xgboost/                # 2-layer LSTM(256) encoder + XGBoost stacking head
│   ├── tcn_xgb_fusion/              # Dilated TCN + XGBoost probability blending
│   └── vision_transformers/         # ViT (2D patch) & ViViT (factorized spatio-temporal)
│
├── results/                         # Authentic lightweight experimental artifacts
│   ├── grids/                       # Margin & confidence threshold backtest sweep CSVs
│   ├── histories/                   # Training convergence curves (CSV / JSON)
│   └── classification_report_label20.txt
│
├── scripts/                         # Reproducibility & live demonstration utilities
│   ├── quickstart_demo.py           # Synthetic 163-col LOB demo (zero external data required)
│   └── generate_plots.py            # Rebuilds all figures in assets/
│
└── docs/
    └── technical_retrospective.md   # Deep-dive engineering & methodology retrospective
```

---

## Methodological Rigor & Look-Ahead Bias Controls

1. **Zero Backward-Fill Leakage**: Replaced legacy `.bfill()` imputations (which leak post-event ticks across NaN gaps and caused severe offline-to-online performance collapse during early GBDT experiments) with strictly causal `.ffill().fillna(0.0)`.
2. **Causal Per-Window Normalization**: Replaced full-day z-scoring (`benchmarks/baseline_multitask/`) with strictly local `100`-tick window z-scoring (`clip [-10, 10]`), guaranteeing zero future distribution leakage and exact train–serving parity.
3. **Session-Isolated Target Shifting**: `data_pipeline/pnl_relabeling.py` computes forward mid-price shifts strictly inside each `(symbol, date, session)` file rather than across concatenated multi-day frames.
4. **Metric Parity Awareness**: Offline `official_cum_return` (`10.66` / `10.81`) sums per-window returns across `451,680` overlapping validation windows (`stride=1`), whereas platform leaderboard scores (`20.29%` → `21.30%`) are evaluated on the hidden test set; model selection comparisons are always conducted strictly within the same evaluation protocol.

---

## References

- Zhang, Z., Zohren, S., & Roberts, S. (2019). *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*. IEEE Transactions on Signal Processing, 67(11), 3001–3012.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics, 12(1), 47–88.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
