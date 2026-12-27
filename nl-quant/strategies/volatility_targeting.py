"""波动率目标仓位（Volatility Targeting，分仓位、只做多）。

来源（公开博客）：Abhinav Taduka《A Volatility Layer Improved
Every Rule I Put It On. On Shuffled Dates It Was Worse Than
Nothing.》（AlgoStrategyLab，2026-11-25），
https://algostrategylab.github.io/volatility-targeting/
作者声称：按「目标波动率 / 近期已实现波动率」缩放仓位（上限
满仓、不加杠杆），在标普500买入持有 45 年上把最大回撤从
-55.2% 砍到 -29.3%、夏普 0.69→0.74，代价是年化 11.25%→7.82%；
它是风险工具，不是收益增强器（规则为公开内容，此处用自己的话
复述，不转载原文）。

与来源的差异（披露）：来源用策略自身 60 日收益波动、目标 10%、
调仓日缩放；本实现按单标的日线口径简化为标的自身 20 日已实现
波动（来源亦测过 20 日窗口，夏普最高但换手约翻倍），QQQ 波动
高于标普500，目标波动率取 15%，每日调仓。

精确规则（本实现）：
- 已实现波动 = 复权价日收益最近 20 日标准差 × sqrt(252)（年化）；
- 目标仓位 = min(1, 0.15 / 已实现波动)，下限 0，不加杠杆；
  其余资金为现金，收益按 0 计；
- 波动率只用 t 日及之前收益；引擎约定 t 日收盘决定仓位、
  赚 t+1 日收益（防未来函数）；预热不足（<20 日）时空仓。
- 每日调仓：仓位小幅变动也按佣金+滑点各 0.05% 对变动幅度收费，
  换手成本在结果中如实呈现。
"""
import numpy as np
import pandas as pd

TARGET_VOL = 0.15
LOOKBACK = 20
TRADING_DAYS = 252


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    daily_ret = price.pct_change()
    realized_vol = daily_ret.rolling(LOOKBACK).std() * np.sqrt(TRADING_DAYS)
    weight = (TARGET_VOL / realized_vol).clip(lower=0.0, upper=1.0)
    return weight.fillna(0.0)
