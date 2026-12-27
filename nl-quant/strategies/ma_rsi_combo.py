"""均线 + RSI 组合过滤（趋势过滤 + 超卖入场）。

自然语言描述：只在价格位于 200 日均线上方（长期趋势向上）时才考虑买入，
且 RSI(14) 跌破 30 超卖时满仓买入；RSI 回升到 55 以上、或价格跌破
200 日均线时清仓。

精确规则：
- 趋势过滤：复权收盘价 > 200 日简单移动平均；
- 入场：空仓、趋势向上且 RSI(14) < 30 → 目标仓位 1；
- 出场：持仓且（RSI > 55 或收盘价 ≤ 200 日均线）→ 目标仓位 0；
- 其余时间保持原仓位；只做多、二元仓位；预热期空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import numpy as np
import pandas as pd


def _rsi(price: pd.Series, period: int = 14) -> pd.Series:
    delta = price.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, float("nan")))


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    ma = price.rolling(200).mean()
    rsi = _rsi(price)
    pos = np.zeros(len(df))
    holding = 0.0
    p, m, r = price.to_numpy(), ma.to_numpy(), rsi.to_numpy()
    for i in range(len(df)):
        if np.isnan(m[i]) or np.isnan(r[i]):
            holding = 0.0
        elif holding == 0.0 and p[i] > m[i] and r[i] < 30:
            holding = 1.0
        elif holding == 1.0 and (r[i] > 55 or p[i] <= m[i]):
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
