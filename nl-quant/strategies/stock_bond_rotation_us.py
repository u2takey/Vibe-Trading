"""股债时序动量轮动·美股（SPY vs TLT）。

来源：中文社区绝对收益/股债轮动框架（时序动量选资产），参考
https://bigquant.com/papers/1267fe39-eaa3-4472-8db9-7842c111eebd
对华泰《绝对收益型ETF轮动策略》的公开解构。
适配差异：这是该框架的极简版——只取股债二选一时序动量，不冒充
原研报完整策略（原研报含更多资产与信号层）。

规则：每月末比较 SPY 与 TLT 过去 60 日涨幅，全仓持有更强者，
两者皆负空仓计息。月末信号、次日生效，月内漂移（单标的无漂移差）。
"""
import pandas as pd

from _portfolio_common import momentum, monthly_from_scores

SYMBOLS = ["SPY", "TLT"]
BENCHMARK = "SPY"
LOOKBACK = 60


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_from_scores(momentum(pool, LOOKBACK), top_n=1)
