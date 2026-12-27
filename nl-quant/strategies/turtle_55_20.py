"""海龟交易法则参数变体：55 日突破入场 / 20 日跌破离场（原版系统二）。

自然语言描述：收盘价突破此前 55 个交易日的最高价就满仓买入，
收盘价跌破此前 20 个交易日的最低价就清仓离场，其余时间保持原仓位。

规则与 turtle.py 相同，仅通道周期不同，用于参数敏感性对比。
同样是单标的、二元仓位的简化版，无 ATR 仓位管理与金字塔加仓。
"""
import numpy as np
import pandas as pd

ENTRY_DAYS = 55
EXIT_DAYS = 20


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
