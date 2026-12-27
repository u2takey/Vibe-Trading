"""海龟交易法则（Turtle Trading）简化版——唐奇安通道突破，单标的做多。

自然语言描述：收盘价突破此前 20 个交易日的最高价就满仓买入，
收盘价跌破此前 10 个交易日的最低价就清仓离场，其余时间保持原仓位。

精确规则：
- 入场通道 = 此前 20 日最高价（high 列，不含当日，shift(1) 防未来函数）；
  当日收盘价 > 入场通道且当前空仓 → 目标仓位 1（满仓）。
- 离场通道 = 此前 10 日最低价（low 列，不含当日）；
  当日收盘价 < 离场通道且当前持仓 → 目标仓位 0（空仓）。
- 未触发任一条件时维持上一日目标仓位；通道数据不足（预热期）时空仓。
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，信号本身只用 t 日及之前数据。

与原版海龟的差异（简化）：原版是 1983 年 Richard Dennis 的海龟实验，
用于多品种期货组合，含 ATR（N 值）仓位 sizing、最多 4 次金字塔加仓、
20/10 与 55/20 双系统、2N 止损等。本文件只保留通道突破入场/离场骨架，
单标的、二元仓位（满仓/空仓），无加仓、无 ATR 仓位管理。
"""
import numpy as np
import pandas as pd

ENTRY_DAYS = 20
EXIT_DAYS = 10


def generate_positions(df: pd.DataFrame) -> pd.Series:
    close = df["close"]
    entry_channel = df["high"].rolling(ENTRY_DAYS).max().shift(1)
    exit_channel = df["low"].rolling(EXIT_DAYS).min().shift(1)

    pos = np.zeros(len(df))
    holding = 0.0
    c = close.to_numpy()
    hi = entry_channel.to_numpy()
    lo = exit_channel.to_numpy()
    for i in range(len(df)):
        if holding == 0.0 and not np.isnan(hi[i]) and c[i] > hi[i]:
            holding = 1.0
        elif holding == 1.0 and not np.isnan(lo[i]) and c[i] < lo[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
