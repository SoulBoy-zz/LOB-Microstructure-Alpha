# 高频限价订单簿（LOB）中间价方向预测与成本敏感交易系统

**[English](README.md)** | **简体中文**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![领域: 市场微观结构与高频预测](https://img.shields.io/badge/Domain-Market%20Microstructure%20%26%20LOB-0F62FE)
![协议: MIT](https://img.shields.io/badge/License-MIT-0B7A4B)

本项目整理自**「良文杯」高频限价订单簿（Limit Order Book, LOB）方向预测竞赛**，涵盖从微观结构特征工程、防未来函数验证、多架构深度学习与树模型消融、含手续费策略回测到**编译式高吞吐推理部署**的完整端到端量化研发闭环。

项目基于 **5 只股票 × 120 个交易日 × 上/下午双时段 = 1,200 个快照文件、共计 240.12 万条 tick 级 Level-2 盘口切片**（163 个原始字段，含 10 档买卖价量与多维订单流序列），利用过去 `100` 个 tick 预测未来 `5–60` 个 tick 的中间价涨跌三分类方向，直接以**扣除双边各 `1 bp` 手续费后的模拟累计收益率**为核心优化目标，并在平台 **3 小时硬性推理时限**下完成工程落地。

---

## 核心成果与量化洞察

| 维度 | 核心设计与实证发现 | 可核验实验指标 |
|---|---|---|
| **数据规模与任务** | `100 tick × 130 维` 微观结构特征 → 预测 `{做空, 观望, 做多}`（主攻 `label_20`） | `2,401,200` 条 3 秒级快照；横盘类占 `73.81%` |
| **最终主力架构** | **DeepLOB-GRU**（2D 局部空间卷积 + Inception 多尺度时序卷积 + GRU + Margin 决策层） | 平台公榜累计收益率 **+21.30%**（30 epoch，`margin=0.09`；10 epoch 基线为 `20.29%`） |
| **交易成本主导规律** | 决策阈值 $\tau = P(\text{up}) - P(\text{down})$ 从 `0.00` 提至 `0.25`，累计收益由 **−49.14 扭亏为 +5.87**（统一主框架达 `10.66`） | 准确率最高点（`79.66%`）全程观望、收益为 `0` —— **分类准确率与策略盈亏高度脱钩** |
| **反直觉消融发现** | **不加类别权重**的纯交叉熵（Plain CE）在平台实测中显著优于类别均衡加权 | `~74%` 横盘先验本身即真实市场状态，强行拉平权重会放大稀疏高噪涨跌样本的过拟合 |
| **Alpha 天花板度量** | 构建含手续费的事后上帝视角基准（Oracle 累计收益 `219.60`，451,680 个验证窗口） | 离线最优模型捕获约 **4.85%–4.92%** 的理论上限收益 |
| **推理编译加速** | **Feature Plan 算子编译** + 尾部 100 行截断 + `(B, T, R)` 三维 NumPy 批量构建 | 消除 `99.8%` 全表冗余特征计算，实现 **~500× 预处理加速**，突破 3h 超时瓶颈 |

---

## 核心实验可视化（均由 `results/` 真实回测网格绘制）

### 1. 交易成本主导效应与「准确率–收益脱钩」曲线
![成本主导与阈值敏感性曲线](assets/margin_pnl_decoupling.png)

- **左图（成本主导与指标脱钩）**：在单边 `1 bp` 手续费下，若全样本无门槛交易（$\tau = 0.00$，交易率 `100%`），策略因双边成本磨损严重亏损 **`−49.14`**；当引入概率差门槛 $\tau = 0.25$ 仅在强信号出手（交易率降至 `7.85%`），净累计收益逆转为 **`+5.87`**。而在 $\tau \ge 0.65$ 时分类准确率达到峰值 `79.66%`，但交易次数为 `0`、收益为 `0`。
- **右图（多模型精细网格对比）**：在严格时间序切分的 `451,680` 个验证窗口（`date 96–119`）上，**DeepLOB-GRU**（$\tau=0.23$ 峰值收益 `10.66`，交易占比 `15.6%`）与 **TCN-LOB**（$\tau=0.25$ 峰值收益 `10.81`，交易占比 `23.2%`）同属第一梯队，但 DeepLOB-GRU 信号校准度与分类质量（`79.9%` vs `64.1%`）显著更优，因此选作线上主力模型。

### 2. 多模型横向对比与线上迭代演进
![多模型对比与公榜演进](assets/model_ablation_overview.png)

---

## 系统架构流水线

```mermaid
flowchart LR
    subgraph Data["1. 微观结构与防泄露体系"]
        A["Level-2 盘口快照 (10档价量 + 订单流)"] --> B["130维 Core 特征 (价差 / WAP / 深度失衡 / OFI)"]
        B --> C["按日期严格切分 (0-95 / 96-119) + 逐窗口 Z-Score"]
    end

    subgraph Modeling["2. 多路线时序建模"]
        C --> D["DeepLOB-GRU (CNN + Inception + GRU)"]
        C --> E["横向对照线 (TCN / LightGBM-270d / LSTM-XGB / ViT / ViViT)"]
    end

    subgraph Strategy["3. 成本敏感执行层"]
        D --> F["Margin 概率差决策: P(up) - P(down) > tau"]
        F --> G["1bp 含费回测引擎 + Oracle 捕获率诊断"]
    end

    subgraph Deploy["4. 高吞吐竞赛部署"]
        D --> H["Feature Plan 指令编译 + 尾部100行三维 NumPy (~500x 预处理提速)"]
    end
```

---

## 5 秒一键体验（无需下载 934MB 私有竞赛数据集）

由于原始竞赛 Parquet 数据集体积较大且受赛题数据协议约束未随库分发，仓库内置了**真实训练产出的 182 KB `DeepLOB-GRU` 权重**（`deployment/checkpoints/best_deeplob_gru_label20.pt`）以及严格对齐赛题 163 列 Schema 的**合成盘口数据生成器**，克隆仓库后即可直接运行全链路演示：

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 一键运行：预处理编译加速对比测试 + 预训练模型批量推理 + 1bp 含费网格回测与 Oracle 诊断
python scripts/quickstart_demo.py

# 3. 从 results/ 真实 CSV 实验表一键重新生成 assets/ 中的全部图表
python scripts/generate_plots.py
```

---

## 完整训练与回测复现指南

若本机已放置赛题原始数据集（如 `./data/2026train_set/snapshot_sym{0..4}_date{0..119}_{am,pm}.parquet`）：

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
# 线上最佳路线：无类别权重纯交叉熵 + 30 Epochs 余弦退火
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

---

## 仓库目录结构

```text
├── README.md                        # 英文版项目主页 (English)
├── README_zh.md                     # 中文版项目主页 (简体中文)
├── requirements.txt                 # 依赖包声明
├── LICENSE                          # MIT 开源许可证
│
├── assets/                          # 基于真实回测网格 CSV 绘制的分析图表
│   ├── margin_pnl_decoupling.png    # 交易成本主导与准确率-收益脱钩双联图
│   └── model_ablation_overview.png  # 多架构横向对比与公榜迭代收益图
│
├── src/                             # 主力深度学习研发与回测统一框架
│   ├── features.py                  # 130维微观结构特征、严格日期切分、memmap 磁盘滑窗缓存
│   ├── models.py                    # DeepLOB-GRU 与 TCN-LOB 模型定义
│   ├── train.py                     # 统一训练与消融 CLI（CE / 类别加权 / 收益幅度加权 / Focal）
│   ├── infer.py                     # 验证集三分类概率与中间价导出脚本
│   └── backtest.py                  # 单边 1bp 官方公式回测引擎、阈值网格搜索与 Oracle 诊断
│
├── deployment/                      # 竞赛平台高性能推理提交包（突破 3h 硬限时）
│   ├── Predictor.py                 # Feature Plan 算子编译 + (B,T,R) 纯 NumPy 批量极速推理器
│   ├── models.py                    # 独立打包所需的模型结构定义
│   ├── config.json                  # 平台评测字段请求与批大小配置
│   └── checkpoints/                 # 预训练 DeepLOB-GRU 轻量模型权重（182 KB）
│
├── data_pipeline/                   # 数据质量探索与 PnL 标签重构流水线
│   ├── data_check.ipynb             # 240万条快照完整性、缺失率与多周期标签分布统计
│   └── pnl_relabeling.py            # 单时段隔离的含手续费最优交易动作重标注脚本
│
├── benchmarks/                      # 多路线横向探索与证伪基线归档
│   ├── README.md                    # 8 组模型架构与特征表征的横向对比结论表
│   ├── baseline_multitask/          # 官方 5 周期多任务 DeepLOB 基线
│   ├── lightgbm_270d/               # 270维窗口统计压缩特征 LightGBM
│   ├── lstm_xgboost/                # 双层 LSTM(256) 时序编码 + XGBoost Stacking
│   ├── tcn_xgb_fusion/              # 膨胀卷积 TCN + XGBoost 概率融合
│   └── vision_transformers/         # ViT（二维图像切块）与 ViViT（分解式时空注意力）
│
├── results/                         # 轻量级可核验真实实验证据
│   ├── grids/                       # 各模型与损失策略的阈值网格搜索结果表（CSV）
│   ├── histories/                   # 各实验线训练收敛曲线记录（CSV / JSON）
│   └── classification_report_label20.txt
│
├── scripts/                         # 一键演示与图表复现工具
│   ├── quickstart_demo.py           # 合成 163 列盘口流端到端推理与回测演示（免外部数据）
│   └── generate_plots.py            # 一键复现 assets/ 全部实验分析图
│
└── docs/
    └── technical_retrospective.md   # 深度技术复盘报告（防未来函数、消融分析与推理加速实录）
```

---

## 方法论严谨性与防未来函数清单

1. **杜绝后向填充（`.bfill()`）前视泄露**：早期树模型阶段曾发现滚动特征使用 `.bfill()` 填补缺失值会导致线下指标虚高、线上收益断崖下跌；现全链路统一采用严格的因果前向填充加零值兜底（`.ffill().fillna(0.0)`）。
2. **因果逐窗口归一化（Per-Window Z-Score）**：摒弃官方基线中用整日均值方差做全样本归一化的做法，仅使用当前 `100-tick` 历史窗口内部统计量做标准化并裁剪至 `[-10, 10]`，确保零未来分布泄露且线下训练与线上单批流式推理完全一致。
3. **单时段隔离标签平移**：`data_pipeline/pnl_relabeling.py` 在每个独立的 `(标的, 日期, 上/下午)` 文件内计算未来价格平移，消除跨交易日/跨午休边界拼接带来的边界污染。
4. **线下与线上评价口径区分**：离线回测中的 `official_cum_return`（如 `10.66` / `10.81`）为 `451,680` 个连续滑窗（`stride=1`）逐笔净收益累加值，而平台公榜收益率（`20.29%` → `21.30%`）运行于隐藏测试集；所有架构与超参对比均严格限制在同一评价口径内进行。

---

## 参考文献

- Zhang, Z., Zohren, S., & Roberts, S. (2019). *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*. IEEE Transactions on Signal Processing, 67(11), 3001–3012.
- Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics, 12(1), 47–88.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
