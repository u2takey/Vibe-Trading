"""自然语言描述：20 日均线在 50 日均线上方时满仓持有，下方时空仓。

信号用复权收盘价计算；引擎约定 t 日收盘决定的仓位赚 t+1 日收益。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    fast = price.rolling(20).mean()
    slow = price.rolling(50).mean()
    return (fast > slow).astype(float)
