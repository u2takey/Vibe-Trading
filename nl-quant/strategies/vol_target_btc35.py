"""BTC 波动率目标仓位（目标年化波动 35%，只做多、不加杠杆）。

来源/思路：波动率目标（volatility targeting）为风险平价与
CTA 文献中的通用仓位缩放方法（按「目标波动 / 已实现波动」
缩放仓位）；加密资产波动远高于股票，故目标取 35%（高于
QQQ 版 volatility_targeting.py 的 15%），仍显著低于 BTC
长期已实现波动，意在削减回撤而非增强收益。

精确规则（本实现）：
- 已实现波动 = BTC 复权价日收益最近 20 日标准差 × sqrt(365)
  （加密资产全年交易，年化用 365，与引擎夏普口径一致）；
- 目标仓位 = min(1, 0.35 / 已实现波动)，下限 0，不加杠杆；
  其余为现金，引擎口径计 2%/年利息；
- 每日调仓，仓位变动按加密档总成本 0.10%/单位换手收费；
- 波动只用 t 日及之前收益；引擎约定 t 日收盘决定仓位、
  赚 t+1 日收益（防未来函数）；预热不足（<20 日）时空仓。
"""
import numpy as np
import pandas as pd

TARGET_VOL = 0.35
LOOKBACK = 20
TRADING_DAYS = 365


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    daily_ret = price.pct_change()
    realized_vol = daily_ret.rolling(LOOKBACK).std() * np.sqrt(TRADING_DAYS)
    weight = (TARGET_VOL / realized_vol).clip(lower=0.0, upper=1.0)
    return weight.fillna(0.0)
