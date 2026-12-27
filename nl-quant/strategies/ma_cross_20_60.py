"""双均线 20/60（A股常用中线趋势参数）。

自然语言描述：20 日均线在 60 日均线上方时满仓持有，下方时空仓。

精确规则：
- 信号用复权收盘价计算 20 日与 60 日简单移动平均；
- 快线 > 慢线 → 目标仓位 1（满仓）；否则 0（空仓）；只做多、二元仓位；
- 均线数据不足（预热期）时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
  注意：A股 T+1、涨跌停、停牌、印花税均未模拟（见工具 README）。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    fast = price.rolling(20).mean()
    slow = price.rolling(60).mean()
    return (fast > slow).astype(float).where(slow.notna(), 0.0)
