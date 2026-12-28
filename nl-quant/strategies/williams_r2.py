"""Williams %R(2) 短线均值回归（QuantifiedStrategies 公开复测版）。

来源：QuantifiedStrategies 在 Substack 公开的复测
https://quantifiedstrategies.substack.com/p/we-tested-williams-r-on-all-nasdaq
（规则为公开内容，此处用自己的话复述，不转载原文）。指标本身由
Larry Williams 于 1973 年提出。

原作者/公开声称：把同一套 %R(2) 规则套到纳斯达克100 全部成分股
近 10 年日线，101 只中 95 只盈亏比 > 1、中位盈亏比 1.57、中位
胜率 66.5%；其中苹果（AAPL）居首，165 笔、胜率 72.1%、
盈亏比 3.08、单笔平均 +1.19%（信号日收盘成交口径）。

精确规则（本实现）：
- 指标：Williams %R(2) = (2 日最高价 - 收盘价) / (2 日最高价 -
  2 日最低价) * (-100)，取值 0 ~ -100；
- 入场：空仓且 %R(2) 收盘 < -90（收盘贴近 2 日区间底部）→ 满仓；
- 离场：持仓且（今日收盘 > 昨日最高价，或 %R(2) 收盘 > -30）
  → 空仓；无止损、无做空、无加仓、无趋势过滤；
- OHLC 按 adj_close/close 因子复权后再算指标，避免拆股日
  （AAPL 2014、2020 年拆股）2 日窗口被价格跳变污染；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，等价于信号日
  收盘成交，与原作者主口径一致；成本美股总 0.02%/换手，
  空仓现金 2%/年计息。
"""
import numpy as np
import pandas as pd

PERIOD = 2
ENTRY_LEVEL = -90.0
EXIT_LEVEL = -30.0


def generate_positions(df: pd.DataFrame) -> pd.Series:
    factor = (df["adj_close"] / df["close"]) if "adj_close" in df else 1.0
    high = df["high"] * factor
    low = df["low"] * factor
    close = df["adj_close"] if "adj_close" in df else df["close"]

    hh = high.rolling(PERIOD).max()
    ll = low.rolling(PERIOD).min()
    rng = (hh - ll).replace(0, np.nan)
    pct_r = (hh - close) / rng * -100.0
    prev_high = high.shift(1)

    pos = np.zeros(len(df))
    holding = 0.0
    r = pct_r.to_numpy()
    c = close.to_numpy()
    ph = prev_high.to_numpy()
    for i in range(len(df)):
        if np.isnan(r[i]):
            pos[i] = holding
            continue
        if holding == 0.0 and r[i] < ENTRY_LEVEL:
            holding = 1.0
        elif holding == 1.0 and (c[i] > ph[i] or r[i] > EXIT_LEVEL):
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
