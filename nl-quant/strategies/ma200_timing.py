"""200 日均线择时（Faber 趋势跟踪的单标的简化版）。

自然语言描述：价格在 200 日均线上方就满仓持有，跌破 200 日均线就空仓离场。

精确规则：
- 信号用复权收盘价与 200 日简单移动平均比较（Meb Faber 2007 年
  《A Quantitative Approach to Tactical Asset Allocation》的核心规则，
  原版为月线检查、多资产轮动；本文件为日线、单标的简化版）；
- 收盘价 > 200 日均线 → 目标仓位 1；否则 0；只做多、二元仓位；
- 均线数据不足（预热期）时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    ma = price.rolling(200).mean()
    return (price > ma).astype(float).where(ma.notna(), 0.0)
