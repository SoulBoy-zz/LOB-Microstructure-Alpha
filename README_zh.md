# 良文杯｜限价订单簿方向预测与交易成本

[English](README.md) · [技术复盘](docs/technical_retrospective.md) · [模型对照](benchmarks/README.md)

**预测未来 20 个 tick 的涨跌后，信号强到什么程度才值得支付手续费？** 本项目使用 5 只股票、120 个交易日的 2,401,200 条盘口快照。DeepLOB-GRU 从过去 100 个 tick 的 130 维盘口特征估计涨、平、跌概率。当上涨与下跌概率之差超过正阈值时做多，低于负阈值时做空，其余窗口观望。

## 同一模型，不同交易阈值

空出最后 24 个交易日用于验证。下表取自同一个早期模型在 451,680 个验证窗口上的阈值扫描，每次交易在开仓和平仓时各计 1 bp 手续费。

| 阈值 | 交易窗口占比 | 单笔平均净收益 | 竞赛得分 |
|---:|---:|---:|---:|
| 0.00 | 100.00% | −1.09 bp | −49.14 |
| 0.25 | 7.85% | +1.65 bp | +5.87 |
| 0.65 | 0.00% | — | 0.00 |

阈值 0.65 时，全程观望仍有 79.66% 的动作准确率。阈值 0.25 的得分是这次扫描的峰值。得分按窗口净收益求和。相邻窗口持有期重叠，组合净值和回撤还取决于资金如何分配。[逐阈值原始结果](results/grids/early_deeplob_gru_margin_grid_label20.csv)

![左图为早期模型的竞赛得分与动作准确率，右图为不同模型配置的阈值扫描](assets/margin_pnl_decoupling.png)

## 模型版本与成绩来源

| 实验 | 结果与依据 |
|---|---|
| 公开推理权重 | 10 轮普通交叉熵，最佳验证损失 0.575921。下方演示加载[这份权重](deployment/checkpoints/best_deeplob_gru_label20.pt)。 |
| 类别加权 DeepLOB-GRU | 验证集阈值 0.23 时竞赛得分 10.66，交易占比 15.57%。[阈值网格](results/grids/deeplob_gru_classweight_margin_grid_label20.csv) |
| 30 轮普通交叉熵 | 赛后复盘记录公榜累计收益率 21.30%，阈值 0.09。仓库提供的模型文件对应上面的 10 轮版本。 |

## 运行推理与回测演示

```bash
pip install -r requirements.txt
python scripts/quickstart_demo.py
```

演示生成覆盖推理所需 61 个原始字段的合成盘口，加载公开权重，输出动作并扫描阈值。计时部分对比整表特征构建和尾部窗口批处理。对 50,000 行的完整输入，常规路径只读取最后 100 行，处理行数减少 99.8%。耗时由脚本在运行机器上测量。

## 使用竞赛数据复现

以下命令需要自行准备原始 Parquet 数据。训练按日期划分，0–95 日训练，96–119 日选模型并扫描阈值。

### 1.（可选）面向手续费后净收益的 PnL 最优动作重标注
```bash
python data_pipeline/pnl_relabeling.py \
  --data-dir ./data/2026train_set \
  --output-dir ./data/2026train_set_pnl \
  --fee-rate 0.0001 \
  --epsilon 0.0005
```

### 2. 训练 `DeepLOB-GRU` 或 `TCN-LOB`（支持多策略消融参数）
```bash
# 30 轮实验：无类别权重纯交叉熵 + 30 Epochs 余弦退火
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
可选消融开关：`--class-weight`（类别均衡加权）、`--return-weight --return-weight-scale 50`（未来波动幅度加权）、`--focal-loss --focal-gamma 2.0`（难样本聚焦）。

### 3. 导出样本外验证集概率并执行含费阈值网格扫描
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

## 参考文献

- Zhang, Z., Zohren, S., & Roberts, S. (2019). *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*. IEEE Transactions on Signal Processing, 67(11), 3001–3012.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics, 12(1), 47–88.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
