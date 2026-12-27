"""双均线黄金交叉（50/200）——最经典的趋势择时信号。

自然语言描述：50 日均线在 200 日均线上方时满仓持有，下方时空仓；
50 日均线上穿 200 日均线称「黄金交叉」，下穿称「死亡交叉」。

精确规则：
- 信号用复权收盘价计算 50 日与 200 日简单移动平均；
- 快线 > 慢线 → 目标仓位 1（满仓）；否则 0（空仓）；只做多、二元仓位；
- 均线数据不足（预热期）时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    fast = price.rolling(50).mean()
    slow = price.rolling(200).mean()
    return (fast > slow).astype(float).where(slow.notna(), 0.0)
