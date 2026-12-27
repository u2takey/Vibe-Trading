"""ETF 动量轮动 Top3·跨资产（美股池）。

来源：掘金公开量化笔记《动量轮动策略》
https://juejin.cn/post/7722340985145360447
适配差异：原文为 A股 ETF 池，此适配为美股跨资产池
SPY/QQQ/IWM/EEM/GLD/TLT/XLE（股/新兴/黄金/长债/能源）。

规则：每月末以 60 日风险调整动量打分（年化收益/波动：60 日涨幅
年化 ÷ 60 日日收益标准差年化），等权持有动量为正的前 3 名（入选
不足 3 只时在入选者间等权），全负空仓计息。月末信号、次日生效，
月内持仓漂移。
"""
import numpy as np
import pandas as pd

from _portfolio_common import monthly_from_scores

SYMBOLS = ["SPY", "QQQ", "IWM", "EEM", "GLD", "TLT", "XLE"]
BENCHMARK = "SPY"
LOOKBACK = 60
TOP_N = 3


def risk_adj_momentum(prices: pd.DataFrame, lookback: int = LOOKBACK) -> pd.DataFrame:
    mom = prices / prices.shift(lookback) - 1.0
    ann_ret = (1.0 + mom) ** (252 / lookback) - 1.0
    vol = prices.pct_change().rolling(lookback).std() * np.sqrt(252)
    return ann_ret / vol


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_from_scores(risk_adj_momentum(pool), top_n=TOP_N)
