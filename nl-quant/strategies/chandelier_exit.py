"""Chandelier Exit 吊灯止损趋势（Chuck LeBeau）——20日突破入场，ATR 跟踪止损出场。

来源（公开博客，2026-12-27 打开核对）：
- Finabase《Chandelier Exit: the ATR stop that hangs from the high》
  https://finabase.io/learn/technical-indicators/chandelier-exit
  （2026-12-24 发布；规则由期货交易员 Chuck LeBeau 提出，
  Alexander Elder《Come Into My Trading Room》2002 年推广）
- 作者声称/结论：多头吊灯止损 = 最高价 − 3×ATR(22)，像吊灯一样
  悬在高点下方、随新高上移，目的是让趋势跑、把单笔回吐封顶在
  约 3 个普通交易日的波幅；它只是出场工具、不给入场信号。
  其事件统计（15 只美股/ETF 两年日线）：收盘跌破多头吊灯线后
  10 日内上涨概率 59%、平均 +1.8%，反而高于任意一天的 56%/+0.8%，
  即没有证据表明跌破后会继续跌，出场常卖在短线低点附近；
  价值在于限制单笔损失，代价是经常出错。

精确规则：
- 入场（来源明确说吊灯只管出场、入场自备；本回测配标准趋势入场并披露）：
  空仓时，当日收盘价 > 此前 20 个交易日最高价（high 列，不含当日）
  → 目标仓位 1（满仓），并记录入场后最高价与止损线。
- 出场（来源的「手工版/棘轮版」）：止损线 = 入场以来最高价（high 列，
  含入场日）− 3×ATR(22)；ATR 用 Wilder 平滑（alpha=1/22）真实波幅；
  止损线只上移、不下移（取入场以来算得的最高止损值，棘轮）；
  持仓时当日收盘价 < 止损线 → 目标仓位 0（清仓）。
  注：图表版用最近 22 日最高价且止损线可下移，来源指出手工版
  用入场以来最高价并记住最高止损值，本文件用手工版。
- 其余时间保持原仓位；只做多、二元仓位；预热期空仓。
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，信号只用 t 日及
  之前数据，无未来函数。信号用原始 OHLC，收益用复权价（引擎约定）；
  SPY 分红使复权价低于原始价，止损距离按原始价波幅计，口径差异
  对信号时点影响很小，报告中披露。
"""
import numpy as np
import pandas as pd

ENTRY_DAYS = 20
ATR_DAYS = 22
MULT = 3.0


def generate_positions(df: pd.DataFrame) -> pd.Series:
    entry_channel = df["high"].rolling(ENTRY_DAYS).max().shift(1)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    # Wilder smoothing: alpha = 1/22
    atr = tr.ewm(alpha=1.0 / ATR_DAYS, adjust=False).mean()

    pos = np.zeros(len(df))
    holding = 0.0
    highest_since_entry = np.nan
    stop = np.nan  # ratcheted chandelier stop
    c = df["close"].to_numpy()
    h = df["high"].to_numpy()
    hi = entry_channel.to_numpy()
    a = atr.to_numpy()
    for i in range(len(df)):
        if holding == 0.0:
            if i >= ENTRY_DAYS and not np.isnan(hi[i]) and c[i] > hi[i]:
                holding = 1.0
                highest_since_entry = h[i]
                stop = highest_since_entry - MULT * a[i]
        else:
            highest_since_entry = max(highest_since_entry, h[i])
            candidate = highest_since_entry - MULT * a[i]
            stop = max(stop, candidate)  # ratchet: never moves down
            if c[i] < stop:
                holding = 0.0
                highest_since_entry = np.nan
                stop = np.nan
        pos[i] = holding
    return pd.Series(pos, index=df.index)
