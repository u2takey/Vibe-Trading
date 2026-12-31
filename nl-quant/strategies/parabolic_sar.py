"""抛物线 SAR 趋势翻转（Parabolic SAR flip，只做多版）。

来源：Candleback 公开回测页《Parabolic SAR strategy: backtest results》
https://candleback.com/backtesting/parabolic-sar-strategy
（规则为公开内容，此处用自己的话复述，不转载原文；指标为
J. Welles Wilder 1978 年提出的经典指标。）

原作者/公开声称：同一组参数（加速因子 0.02 起、步长 0.02、上限
0.2）在 5 个市场日线测试（成本前、固定仓位），4 个市场赚钱；
黄金（XAU/USD，2017-02 至 2026-10）124 笔、胜率 48%、盈利因子
1.81，为各市场中盈利因子最高，但收益仍低于同仓位买入持有。

精确规则（本实现）：
- 指标：Wilder 抛物线 SAR，加速因子 AF 初值 0.02、每创新高/新低
  增加 0.02、上限 0.20；上升段 SAR = 前值 + AF×(段内最高价 − 前值)，
  且不高于前两日低点，价格低点跌破 SAR 则翻转为下降段（SAR 跳到
  段内最高价、AF 重置），下降段镜像；
- 仓位：收盘价在 SAR 点上方时满仓做多，下方时空仓（原版只做多，
  不做空）；信号收盘决定、次日生效；
- OHLC 按 adj_close/close 因子复权后再算指标；
- 成本美股总 0.02%/换手，空仓现金 2%/年计息。
"""
import numpy as np
import pandas as pd

AF_START = 0.02
AF_STEP = 0.02
AF_MAX = 0.20


def _sar_series(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    n = len(high)
    sar = np.full(n, np.nan)
    if n == 0:
        return sar
    long_trend = True
    af = AF_START
    ep = high[0]          # extreme point of current segment
    sar[0] = low[0]
    for i in range(1, n):
        prev = sar[i - 1]
        cur = prev + af * (ep - prev)
        if long_trend:
            # SAR must not exceed the prior two lows.
            cur = min(cur, low[i - 1])
            if i >= 2:
                cur = min(cur, low[i - 2])
            if low[i] < cur:
                # Flip down: SAR jumps to the segment high.
                long_trend = False
                cur = ep
                ep = low[i]
                af = AF_START
            elif high[i] > ep:
                ep = high[i]
                af = min(af + AF_STEP, AF_MAX)
        else:
            cur = max(cur, high[i - 1])
            if i >= 2:
                cur = max(cur, high[i - 2])
            if high[i] > cur:
                long_trend = True
                cur = ep
                ep = high[i]
                af = AF_START
            elif low[i] < ep:
                ep = low[i]
                af = min(af + AF_STEP, AF_MAX)
        sar[i] = cur
    return sar


def generate_positions(df: pd.DataFrame) -> pd.Series:
    factor = (df["adj_close"] / df["close"]) if "adj_close" in df else 1.0
    high = (df["high"] * factor).to_numpy(dtype=float)
    low = (df["low"] * factor).to_numpy(dtype=float)
    close = (df["adj_close"] if "adj_close" in df else df["close"]).to_numpy(dtype=float)
    sar = _sar_series(high, low)
    pos = (close > sar).astype(float)
    return pd.Series(pos, index=df.index).fillna(0.0)
