# 良文杯｜限价订单簿方向预测与交易成本

[English](README.md) · [技术复盘](docs/technical_retrospective.md) · [模型对照](benchmarks/README.md)

## 官方赛题

第二届“良文杯”统计建模与 AI 预测挑战赛（金融大数据主题）要求根据 A 股的订单簿和订单流，预测**未来中间价相对当前中间价的移动方向**。中间价是买一价与卖一价的均值。数据覆盖 5 只匿名股票、120 个交易日，每 3 秒采样一次，包含十档买卖价量和订单流统计。

每次预测最多使用含当前时点在内的 100 个 tick。比赛设置 5、10、20、40、60 tick 五个预测周期，取其中最高得分参与排名。官方用未来与当前的规范化中间价之差生成标签。变化落在 ±α 内（含边界）记为稳定（1），低于下界记为下跌（0），高于上界记为上涨（2）。5、10 tick 使用 α = 0.05%，20、40、60 tick 使用 α = 0.10%。

**平台按扣费后的累计收益率评分。** 预测上涨对应当前买入、期末卖出。预测下跌对应在已有底仓的假设下先卖出、期末买回。预测稳定则不交易。买卖各计 0.01%（1 bp）佣金，所有交易的净收益率相加得到该周期的得分。

资料依据为 2026 年 3 月 27 日《赛题说明会》第 7、12–14、17–18 页，以及 4 月 1 日《平台提交说明及模型训练讲座》第 7–8 页。

## 本项目的研究问题

**对于 20 tick（约 1 分钟）的预测，涨跌信号强到什么程度才值得交易？** 本项目以 2,401,200 条盘口快照为基础，用 DeepLOB-GRU 从 100 tick 的 130 维特征估计三类概率，再以“上涨概率减下跌概率”决定动作。概率差高于正阈值时买入，低于负阈值时卖出，其余观望。下面扫描的是模型的交易阈值，官方生成方向标签的 α 始终固定。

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

[下载训练集 2026train_set.zip（279.5 MiB）](https://github.com/SoulBoy-zz/LOB-Microstructure-Alpha/releases/download/training-data-2026/2026train_set.zip)。压缩包包含 1,200 个 Parquet 文件，每个文件对应一只股票在一个交易日上午或下午的盘口快照。

将下载的压缩包放在仓库根目录，运行以下命令解压。解压后应能找到 `data/2026train_set/snapshot_sym0_date0_am.parquet`。

```bash
python -m zipfile -e 2026train_set.zip data
```

压缩包 SHA-256 为 `5026de86e7bc79285852e0fa73f6f576cac820bc44d130d939129d10a9945df5`。

训练按日期划分，0–95 日训练，96–119 日选模型并扫描阈值。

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
