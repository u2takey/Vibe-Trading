"""TQQQ 波动率目标仓位（目标年化波动 30%，只做多、不加杠杆）。

来源/思路：波动率目标（volatility targeting）通用仓位缩放
方法（按「目标波动 / 已实现波动」缩放仓位）。TQQQ 为每日
重置 3 倍杠杆 ETF，已实现波动常年在 50% 以上且含杠杆衰减
（volatility decay，震荡市中每日重置持续磨损净值，衰减已
内含于 TQQQ 价格）；目标波动取 30% 意味着多数时间只持有
部分仓位，以仓位缩放对冲杠杆波动，代价是牛市参与度下降。

精确规则（本实现）：
- 已实现波动 = TQQQ 复权价日收益最近 20 日标准差 × sqrt(252)
  （美股交易日年化）；
- 目标仓位 = min(1, 0.30 / 已实现波动)，下限 0，不加杠杆
  （仓位上限 1 即满仓 TQQQ 本身已含 3 倍日内杠杆）；
  其余为现金，引擎口径计 2%/年利息；
- 每日调仓，仓位变动按美股档总成本 0.02%/单位换手收费；
- 波动只用 t 日及之前收益；引擎约定 t 日收盘决定仓位、
  赚 t+1 日收益（防未来函数）；预热不足（<20 日）时空仓。
"""
import numpy as np
import pandas as pd

TARGET_VOL = 0.30
LOOKBACK = 20
TRADING_DAYS = 252


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    daily_ret = price.pct_change()
    realized_vol = daily_ret.rolling(LOOKBACK).std() * np.sqrt(TRADING_DAYS)
    weight = (TARGET_VOL / realized_vol).clip(lower=0.0, upper=1.0)
    return weight.fillna(0.0)
