"""12 个月动量择时（时间序列动量，Jegadeesh & Titman 1993 动量效应的单标的版）。

自然语言描述：过去 12 个月（252 个交易日）涨幅为正就满仓持有，为负就空仓。

精确规则：
- 动量 = 复权收盘价 / 252 个交易日前复权收盘价 − 1；
- 动量 > 0 → 目标仓位 1；动量 ≤ 0 → 0；只做多、二元仓位；
- 学术文献常用「跳过最近 1 个月」的 12-1 动量做横截面选股；
  本文件为不跳月的单标的时间序列动量简化版；
- 数据不足（预热期）时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    mom = price / price.shift(252) - 1
    return (mom > 0).astype(float).where(mom.notna(), 0.0)
