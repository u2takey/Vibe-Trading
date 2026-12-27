"""股债轮动·A股（沪深300ETF vs 国债ETF）。

来源：中文社区绝对收益/股债轮动框架（时序动量选资产），参考
https://bigquant.com/papers/1267fe39-eaa3-4472-8db9-7842c111eebd
对华泰《绝对收益型ETF轮动策略》的公开解构。
适配差异：框架的极简版——只取股债二选一时序动量，不冒充原研报
完整策略。标的：510300.SS（沪深300ETF）vs 511010.SS（国债ETF）。
A股 T+1/涨跌停/停牌/印花税未模拟（成本 A股档 0.08%）。

规则：每月末比较过去 60 日涨幅，全仓持有更强者，两者皆负空仓计息。
"""
import pandas as pd

from _portfolio_common import momentum, monthly_from_scores

SYMBOLS = ["510300.SS", "511010.SS"]
BENCHMARK = "510300.SS"
LOOKBACK = 60


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_from_scores(momentum(pool, LOOKBACK), top_n=1)
