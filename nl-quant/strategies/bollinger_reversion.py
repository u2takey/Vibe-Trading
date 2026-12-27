"""布林带均值回归（Bollinger Bands，John Bollinger 1980 年代提出）。

自然语言描述：价格跌破布林带下轨（20 日均线 − 2 倍标准差）视为短期超卖，
满仓买入；价格回到 20 日均线（中轨）时卖出空仓。

精确规则：
- 中轨 = 复权收盘价 20 日简单移动平均；带宽 = 20 日滚动标准差（样本标准差）；
- 下轨 = 中轨 − 2×标准差；空仓时收盘价 < 下轨 → 目标仓位 1；
- 持仓时收盘价 ≥ 中轨 → 目标仓位 0；其余时间保持原仓位；
- 只做多、二元仓位；指标数据不足（预热期）时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import numpy as np
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    mid = price.rolling(20).mean()
    sd = price.rolling(20).std()
    lower = mid - 2 * sd
    pos = np.zeros(len(df))
    holding = 0.0
    p, m, lo = price.to_numpy(), mid.to_numpy(), lower.to_numpy()
    for i in range(len(df)):
        if np.isnan(m[i]) or np.isnan(lo[i]):
            holding = 0.0
        elif holding == 0.0 and p[i] < lo[i]:
            holding = 1.0
        elif holding == 1.0 and p[i] >= m[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
