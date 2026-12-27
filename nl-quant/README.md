> **来源说明**：本目录是受 [HKUDS/Vibe-Trading](https://github.com/HKUDS/Vibe-Trading) 启发的精简重实现，
> 放在该项目的 fork 里。原项目需要自备 LLM API key 才能把自然语言变成策略；
> 这里不需要任何 LLM key——由 Cosmo（LLM 本人）把一句话策略描述写成 `strategies/` 下的 Python 文件，
> 本工具只负责抓真实美股日线数据并回测。先做美股单标的日线。

# nl-quant：一句话策略 → 回测（美股）

Leo 用一句话描述策略，Cosmo（LLM 本人）把描述写成 `strategies/` 下的 Python 策略文件，
本工具抓真实美股日线数据并回测，出收益/回撤/夏普等指标。
**不需要任何 LLM API key，不接券商，不做真实交易。**

## 怎么用（通过 Cosmo）

1. Leo 在聊天里说一句策略，例如：「SPY 跌破 200 日均线就空仓，站上就满仓，回测 2020 到 2025」
2. Cosmo 把策略写成 `strategies/<名字>.py`（文件头 docstring 记录原始描述，可审读、可复现）
3. Cosmo 运行回测命令，把指标表和净值图发回聊天

## CLI

```bash
cd ~/workspace/nl-quant

# 抓取/查看数据（自动缓存到 data/<SYMBOL>.csv，重复运行不重新下载）
python3 -m nlquant data --symbol SPY --start 2020-01-01 --end 2025-12-31

# 回测
python3 -m nlquant backtest --symbol SPY --strategy strategies/ma_cross.py \
    --start 2020-01-01 --end 2025-12-31
# 可选：--commission 0.0005 --slippage 0.0005 --initial 100000 --refresh（忽略缓存）
```

输出：终端指标表 + `runs/<SYMBOL>_<策略>_<start>_<end>_equity.csv`（逐日净值）
+ 同名 `_summary.json` + `.png`（净值 vs 买入持有 + 回撤图）。

## 策略接口

策略文件只需定义一个函数：

```python
import pandas as pd

def generate_positions(df: pd.DataFrame) -> pd.Series:
    """df: 日线 DataFrame，索引为日期，列 open/high/low/close/adj_close/volume。
    返回目标仓位权重 Series（与 df 同索引）：1.0=满仓做多，0=空仓，
    可用 0~1 分仓，也支持 -1 做空（引擎截断到 [-1, 1]）。"""
```

示例：`strategies/ma_cross.py`（20/50 日均线）、`strategies/rsi_reversion.py`（RSI 超卖反弹）。

## 回测假设（重要）

- **信号时点**：策略用 t 日收盘及之前的数据决定仓位，引擎将仓位后移一天，
  即 t 日收盘决定的仓位赚 **t+1 日**收益，无未来函数。回测区间前自动多抓 400 天数据预热指标。
- **价格**：收益用 `adj_close`（拆股+分红复权价）计算；OHLC 为原始价。
- **成本**：每次仓位变化按变化幅度收取 commission + slippage（默认各 0.05%）。
- **指标**：总收益、CAGR、最大回撤、年化夏普（日收益×√252，无风险利率按 0）、
  交易次数与胜率（一轮连续持仓算一笔）、期末净值（初始 100,000）、同期买入持有收益。
- 单标的、全仓权重模型：不模拟整股取整、保证金、借券费、税费和盘中成交。

## 数据源

- 主源：Yahoo Finance chart API（query1.finance.yahoo.com），含复权价，免 key。
  2026-12-27 在本机实测可用：SPY、AAPL 各抓到 1,783 行（2018-11-27 ~ 2025-12-31）。
- 备源：Stooq CSV——本机当前被其 JS 浏览器验证拦截，代码保留作其他网络环境兜底。
- Nasdaq API 本机超时，未接入。
- 缓存：`data/<SYMBOL>.csv` 累积保存抓过的所有行；区间被缓存覆盖时不联网。
- 注意：Yahoo 是非官方接口，可能限流（429）或变更；数据质量未经第三方审计，
  结论级决策请换可信数据源复核。幸存者偏差、退市股不在覆盖范围内。

## 限制

- 只做美股日线、单标的；多标的组合、分钟线、期权、A股/加密暂不支持（可扩展）。
- 策略由 Cosmo 按自然语言生成，务必人工审读信号时点、止损基准、费用假设，
  同一句话可能有多种实现；过拟合风险自担，回测好不等于实盘好。
