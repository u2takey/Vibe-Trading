"""肯特纳通道突破（Keltner Channel，Chester Keltner 1960 年提出，
Linda Raschke 改良为 EMA + ATR 版本）。

自然语言描述：收盘价突破肯特纳上轨（20 日 EMA + 2 倍 ATR）满仓买入，
跌破中轨（20 日 EMA）清仓离场。

精确规则：
- 中轨 = 复权收盘价 20 日 EMA；ATR = 14 日真实波幅均值
  （真实波幅用原始 OHLC 计算：max(高−低, |高−昨收|, |低−昨收|)）；
- 上轨 = 中轨 + 2×ATR（注：ATR 用原始价、EMA 用复权价，拆股/分红
  调整幅度大时两者口径略有偏差，本标的无拆股，影响可忽略）；
- 空仓时收盘价 > 上轨 → 目标仓位 1；持仓时收盘价 < 中轨 → 0；
  其余时间保持原仓位；只做多、二元仓位；预热期空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import numpy as np
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    mid = price.ewm(span=20, adjust=False).mean()
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    upper = mid + 2 * atr
    pos = np.zeros(len(df))
    holding = 0.0
    p, m, u = price.to_numpy(), mid.to_numpy(), upper.to_numpy()
    for i in range(len(df)):
        if i < 20 or np.isnan(u[i]):
            holding = 0.0
        elif holding == 0.0 and p[i] > u[i]:
            holding = 1.0
        elif holding == 1.0 and p[i] < m[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
