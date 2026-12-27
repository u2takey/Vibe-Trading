"""Connors RSI(2) 超卖反弹策略（Larry Connors & Cesar Alvarez）。

来源：Larry Connors 与 Cesar Alvarez 在《Short Term Trading Strategies
That Work》(2008) 中公开的 2 周期 RSI 均值回归规则；公开复述见
https://www.pastperformancelab.com/p/connors-rsi-2-backtest-vs-buy-and-hold
与 https://seanposition.com/blog/rsi2-mean-reversion-backtest-sp500/
（规则为公开内容，此处用自己的话复述，不转载原文）。

原作者/公开声称：只在长期上升趋势中买短期急跌，胜率约七成上下，
单笔平均收益为正；被宣传为高胜率的短线反弹系统。

精确规则（本实现）：
- 趋势过滤：复权收盘价 > 200 日简单均线（SMA200）才允许做多；
- 入场：空仓且 RSI(2)（Wilder 平滑）< 10 → 目标仓位 1（满仓）；
- 离场：持仓且复权收盘价 > 5 日简单均线（SMA5）→ 目标仓位 0；
- 无止损、无做空、无加仓；未触发时维持原仓位；指标预热不足时空仓。
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，信号只用 t 日及之前数据。
  注：t 日收盘定仓、赚 t+1 日收益，等价于信号日收盘价成交（与原版假设
  一致，并非延迟成交；审计 2026-12-27 更正旧措辞）。成本按全站分档
  （美股总 0.02%/换手），空仓现金按 2%/年计息。
"""
import numpy as np
import pandas as pd

RSI_PERIOD = 2
ENTRY_RSI = 10.0
TREND_SMA = 200
EXIT_SMA = 5


def _rsi(price: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = price.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, float("nan")))


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    rsi = _rsi(price)
    sma_trend = price.rolling(TREND_SMA).mean()
    sma_exit = price.rolling(EXIT_SMA).mean()

    pos = np.zeros(len(df))
    holding = 0.0
    p = price.to_numpy()
    r = rsi.to_numpy()
    trend = sma_trend.to_numpy()
    exit_ma = sma_exit.to_numpy()
    for i in range(len(df)):
        if np.isnan(r[i]) or np.isnan(trend[i]) or np.isnan(exit_ma[i]):
            pos[i] = holding
            continue
        if holding == 0.0 and p[i] > trend[i] and r[i] < ENTRY_RSI:
            holding = 1.0
        elif holding == 1.0 and p[i] > exit_ma[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
