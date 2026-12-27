"""自然语言描述：RSI(14) 跌破 30 视为超卖买入满仓，RSI 回升到 55 以上卖出空仓。

信号用复权收盘价计算；引擎约定 t 日收盘决定的仓位赚 t+1 日收益。
"""
import pandas as pd


def _rsi(price: pd.Series, period: int = 14) -> pd.Series:
    delta = price.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, float("nan")))


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    rsi = _rsi(price)
    pos = pd.Series(0.0, index=df.index)
    holding = False
    for date, value in rsi.items():
        if not holding and value < 30:
            holding = True
        elif holding and value > 55:
            holding = False
        pos[date] = 1.0 if holding else 0.0
    return pos
