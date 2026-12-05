# Comparative Model Benchmarks (`benchmarks/`)

This directory archives the secondary modeling tracks explored before converging on **DeepLOB-GRU** (`src/`) as the production architecture. Retaining these baselines documents *why* specific inductive biases succeed or fail on high-noise, tick-level Limit Order Book (LOB) streams.

---

## Archived validation runs (target horizon: 20 ticks)

These runs used different training pipelines and validation sample counts. Each row describes its own experiment.

| Directory | Architecture | Input Representation | Best Val Accuracy | Key Empirical Takeaway |
|---|---|---|---:|---|
| `../src/` (`deeplob_gru`) | **DeepLOB-GRU** (2D CNN + Inception + GRU) | `100 × 130` causal window z-score | **79.92%** | 10-epoch plain CE validation accuracy. The competition notes attribute the 21.30% public score to a separate 30-epoch run. |
| `../src/` (`tcn_lob`) | **TCN-LOB** (5-level Dilated Causal Conv + Attn Pool) | `100 × 130` causal window z-score | 64.15% | Competitive offline backtest return (`10.81` at `margin=0.25`), but over-predicts directional trades (`23.2%` trade ratio vs `15.6%`). |
| `lightgbm_270d/` | **LightGBM** (Multiclass GBDT) | `270`-dim compressed stats (`54` features × `last/mean/std/min/max`) | **80.31%** | Fast tabular baseline (~0.55 pp above majority-class hold baseline), but flattens intra-window temporal order and hits an online PnL ceiling. |
| `lstm_xgboost/` | **LSTM(256, 2-layer) + XGBoost Stacking** | `100`-tick sequence → `256`-dim embedding → GBDT head | 55.14% | Two-stage stacking without spatial cross-level convolutions underperforms end-to-end CNN+GRU feature extraction; demonstrates single-`.pt` embedded serialization. |
| `tcn_xgb_fusion/` | **Dilated TCN + XGBoost Probability Blend** | `0.7 * P_TCN + 0.3 * P_XGB` | 47.13% | Early HDF5 pipeline exploring probability ensembling between temporal convolutions and boosted trees. |
| `baseline_multitask/` | **Official 5-Head Multi-Task DeepLOB** | Shared CNN backbone predicting `label_5..60` jointly | ~49.0% | Shared backbone for five classification heads. |
| `vision_transformers/vit/` | **Vision Transformer (ViT)** | `100 × 54` 2D matrix split into `20` patches (`5 × 54`) | 48.85% | **Ruled out.** Severe train-val overfitting (~9 pp gap); global patch self-attention lacks local causal inductive bias under low SNR. |
| `vision_transformers/vivit/` | **Video Vision Transformer (ViViT)** | Factorized spatio-temporal encoder over `8 × 8 × 8` frames | 51.76% | **Ruled out.** Quantizing LOB depth into uint8 video tensors loses fine price-spread precision while incurring massive storage overhead (5.8 GB HDF5). |
