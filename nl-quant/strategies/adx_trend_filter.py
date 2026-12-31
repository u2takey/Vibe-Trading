"""ADX 趋势过滤（ADX-01 公开版）。

来源：QuantArenas 公开策略页 ADX Trend Filter
https://quantarenas.com/strategy/adx-01-adx-trend-filter/
（规则为公开内容，此处用自己的话复述，不转载原文）。

原作者/公开声称：在 10 个市场自 2010 年以来的测试中，该规则近 5 年
年化收益在 5 个市场跑赢买入持有；按夏普最好的是 SLV（夏普 0.61、
年化 12.2%）。

精确规则（本实现）：
- 指标：14 周期 ADX / +DI / -DI。真实波幅 TR 与方向运动 +DM/-DM
  用指数加权平滑（alpha = 1/14，即 Wilder 平滑），DX 同样平滑
  得到 ADX；
- 仓位：每个收盘重算目标——ADX > 25 且 +DI > -DI 时满仓做多，
  否则空仓（原版 exit_threshold=20 因入场已要求 ADX>25 而无独立
  作用，原作者亦如此注明）；无做空（原版默认 allow_short=false）；
- OHLC 按 adj_close/close 因子复权后再算指标；
- 成本美股总 0.02%/换手，空仓现金 2%/年计息，信号次日生效。
"""
import numpy as np
import pandas as pd

PERIOD = 14
ADX_THRESHOLD = 25.0


def generate_positions(df: pd.DataFrame) -> pd.Series:
    factor = (df["adj_close"] / df["close"]) if "adj_close" in df else 1.0
    high = df["high"] * factor
    low = df["low"] * factor
    close = df["adj_close"] if "adj_close" in df else df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)

    alpha = 1.0 / PERIOD
    tr_s = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / tr_s
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / tr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    pos = ((adx > ADX_THRESHOLD) & (plus_di > minus_di)).astype(float)
    # Warm-up: need enough bars for Wilder smoothing to settle.
    pos.iloc[: PERIOD * 2] = 0.0
    return pos.fillna(0.0)
