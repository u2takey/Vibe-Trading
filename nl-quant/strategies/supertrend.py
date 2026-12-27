"""Supertrend 趋势策略（TradingView 公开脚本 SuperTrend STRATEGY）。

来源：KivancOzbilgic 在 TradingView 发布的公开脚本「SuperTrend STRATEGY」
（2020-09-10 发布），https://www.tradingview.com/script/P5Gu6F8k/
作者声称（转述）：该指标能较准确地读出正在进行的趋势，可用于股票、期货、
外汇与加密市场及日/周/小时图，但在横盘市场通常失效；页面未给出收益数字。

精确规则（按脚本默认参数与逻辑复刻）：
- 参数：ATR 周期 10、倍数 3、源价 hl2=(high+low)/2；
  ATR 用 Wilder RMA 平滑（脚本说明默认方法为 RMA，备选为 SMA）。
- 下轨 up = hl2 - 3*ATR，上轨 dn = hl2 + 3*ATR；
  轨道棘轮：若昨收 > 昨日下轨，下轨取 max(今日下轨, 昨日下轨)（只上移）；
  若昨收 < 昨日上轨，上轨取 min(今日上轨, 昨日上轨)（只下移）。
- 趋势状态初始为 +1；状态为 -1 且今日收盘 > 昨日上轨 → 翻为 +1（买入信号）；
  状态为 +1 且今日收盘 < 昨日下轨 → 翻为 -1（卖出信号）。
- 仓位：与原脚本一致做多空反手、始终在场——首个翻转信号出现前空仓，
  之后趋势 +1 满仓做多、-1 满仓做空，翻转即反手；无止损/止盈。
- 假设与差异：ATR 的 RMA 以前 10 日真实波幅均值播种（Pine ta.atr 口径）；
  信号用原始 OHLC 计算，收益用复权价（META 无拆股、仅少量分红，影响极小）；
  引擎约定 t 日收盘决定仓位、赚 t+1 日收益，原脚本为信号后次根 K 线成交，
  时点口径接近；做空借券费/保证金利息未模拟。
"""
import numpy as np
import pandas as pd

ATR_PERIOD = 10
MULTIPLIER = 3.0


def generate_positions(df: pd.DataFrame) -> pd.Series:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)

    # 真实波幅（首日无昨收，取 high-low）
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i],
                    abs(high[i] - close[i - 1]),
                    abs(low[i] - close[i - 1]))

    # Wilder RMA ATR：前 ATR_PERIOD 日均值播种，之后 alpha=1/period 递推
    atr = np.full(n, np.nan)
    if n >= ATR_PERIOD:
        atr[ATR_PERIOD - 1] = tr[:ATR_PERIOD].mean()
        alpha = 1.0 / ATR_PERIOD
        for i in range(ATR_PERIOD, n):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

    pos = np.zeros(n)
    trend = 1
    in_market = False
    up_prev = dn_prev = np.nan
    for i in range(n):
        if np.isnan(atr[i]):
            pos[i] = 0.0
            continue
        src = (high[i] + low[i]) / 2.0
        up = src - MULTIPLIER * atr[i]
        dn = src + MULTIPLIER * atr[i]
        if not np.isnan(up_prev):
            if close[i - 1] > up_prev:
                up = max(up, up_prev)
            if close[i - 1] < dn_prev:
                dn = min(dn, dn_prev)
            # 趋势翻转判定用昨日轨道（与原脚本一致）
            new_trend = trend
            if trend == -1 and close[i] > dn_prev:
                new_trend = 1
            elif trend == 1 and close[i] < up_prev:
                new_trend = -1
            if new_trend != trend:
                trend = new_trend
                in_market = True
        up_prev, dn_prev = up, dn
        pos[i] = float(trend) if in_market else 0.0
    return pd.Series(pos, index=df.index)
