"""二八轮动·美股适配（大盘 SPY vs 小盘 IWM）。

来源：二八轮动是中文量化圈经典大小盘轮动策略，邢不行《量化投资
学习入门指南》课程体系含大小盘轮动一节；规则参考公开博客
https://www.cnblogs.com/Linzj5950/articles/18509968
适配差异：原策略为 A股版（沪深300 vs 中证500），此为美股适配：
大盘 = SPY（标普500ETF）、小盘 = IWM（罗素2000ETF）。

规则：每日比较过去 20 日涨幅，全仓持有更强者；两者皆负则空仓计息。
信号 t 日收盘决定、t+1 生效；切换成本按权重变化绝对值之和 × 美股
单边费率 0.02%（全仓 A→B 收 0.04%）。
"""
import pandas as pd

from _portfolio_common import strongest_daily

SYMBOLS = ["SPY", "IWM"]
BENCHMARK = "SPY"
LOOKBACK = 20


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    return strongest_daily(prices[SYMBOLS], LOOKBACK)
