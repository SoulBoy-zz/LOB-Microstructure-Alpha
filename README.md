# Liangwen Cup | Limit order book signals after trading costs

[简体中文](README_zh.md) · [Technical notes (Chinese)](docs/technical_retrospective.md) · [Model comparisons](benchmarks/README.md)

## Competition task

The financial data track of the second Liangwen Cup asks participants to use A-share order books and order flow to predict **the direction of the future mid-price relative to the current mid-price**. The mid-price is the mean of the best bid and best ask. The data cover five anonymized stocks over 120 trading days, with snapshots of ten levels of bid and ask prices and sizes, plus order-flow statistics, every three seconds.

Each prediction may use up to 100 ticks, including the current tick. The five forecast horizons are 5, 10, 20, 40 and 60 ticks. The highest horizon score counts toward the ranking. Labels use the future minus current normalized mid-price. A difference within ±α, including the endpoints, is stable (1). A difference below the band is down (0), and one above is up (2). The band half-width α is 0.05% at 5 and 10 ticks and 0.10% at 20, 40 and 60 ticks.

**The platform scores cumulative return after fees.** An up prediction buys now and sells at the horizon. A down prediction sells existing inventory and buys it back at the horizon. A stable prediction generates no trade. Each purchase and sale incurs a 0.01% commission (1 bp). The horizon score is the sum of net trade returns.

The organizers describe the task in the task briefing (March 27, 2026), pp. 7, 12–14 and 17–18, and the platform submission and model training lecture (April 1, 2026), pp. 7–8.

## Research question

**For a 20-tick forecast (about one minute), how strong must the directional signal be to justify a trade?** This project uses 2,401,200 snapshots. DeepLOB-GRU estimates three class probabilities from a 100-tick window with 130 features. The policy buys when the up-minus-down probability exceeds a positive threshold, sells below its negative, and holds otherwise. The sweep below varies this decision threshold while keeping the official label band α fixed.

## One model across three decision thresholds

The final 24 dates form the validation period. The early DeepLOB-GRU threshold sweep covers 451,680 windows and charges 1 bp on entry and on exit.

| Threshold | Windows traded | Mean net return per trade | Competition score |
|---:|---:|---:|---:|
| 0.00 | 100.00% | −1.09 bp | −49.14 |
| 0.25 | 7.85% | +1.65 bp | +5.87 |
| 0.65 | 0.00% | — | 0.00 |

At 0.65 the model always holds and still achieves 79.66% action accuracy. The score at 0.25 is the peak of this validation sweep. The competition score sums net returns across overlapping holding periods. Portfolio NAV and drawdown would require a capital allocation rule. [Threshold grid](results/grids/early_deeplob_gru_margin_grid_label20.csv)

![Validation scores and action accuracy across decision thresholds](assets/margin_pnl_decoupling.png)

## Model versions and evidence

| Experiment | Result and source |
|---|---|
| Published inference weights | 10 epochs of plain cross-entropy, best validation loss 0.575921. The demo loads [this checkpoint](deployment/checkpoints/best_deeplob_gru_label20.pt). |
| Class-weighted DeepLOB-GRU | Validation competition score of 10.66 at a threshold of 0.23, trading 15.57% of windows. [Threshold grid](results/grids/deeplob_gru_classweight_margin_grid_label20.csv) |
| 30 epochs of plain cross-entropy | The competition retrospective records a public leaderboard return of 21.30% at a threshold of 0.09. The distributed checkpoint belongs to the 10-epoch run above. |

## Run the inference and scoring demo

```bash
pip install -r requirements.txt
python scripts/quickstart_demo.py
```

The synthetic book contains the 61 raw inputs required for deployment. The demo loads the published weights, predicts actions and sweeps decision thresholds. It also times full-frame feature engineering and batched trailing-window preprocessing on your machine. For a complete 50,000-row input, the usual path reads the last 100 rows, reducing the row count by 99.8%.

## Reproduce with competition data

[Download the training archive (2026train_set.zip, 279.5 MiB)](https://github.com/SoulBoy-zz/LOB-Microstructure-Alpha/releases/download/training-data-2026/2026train_set.zip). Its 1,200 Parquet files each contain one morning or afternoon session for one stock on one trading day.

Place the ZIP in the repository root and extract it with the following command. The first session file will be at `data/2026train_set/snapshot_sym0_date0_am.parquet`.

```bash
python -m zipfile -e 2026train_set.zip data
```

The archive's SHA-256 is `5026de86e7bc79285852e0fa73f6f576cac820bc44d130d939129d10a9945df5`.

Dates 0–95 are used for training and dates 96–119 for model selection and threshold sweeps.

### 1. (Optional) Fee-Adjusted Optimal Action Relabeling
```bash
python data_pipeline/pnl_relabeling.py \
  --data-dir ./data/2026train_set \
  --output-dir ./data/2026train_set_pnl \
  --fee-rate 0.0001 \
  --epsilon 0.0005
```

### 2. Train `DeepLOB-GRU` or `TCN-LOB`
```bash
# 30-epoch experiment: Plain Cross-Entropy + 30 Epochs Cosine Annealing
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

## References

- Zhang, Z., Zohren, S., & Roberts, S. (2019). *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*. IEEE Transactions on Signal Processing, 67(11), 3001–3012.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics, 12(1), 47–88.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
