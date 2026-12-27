"""二八轮动原版·A股（沪深300ETF vs 中证500ETF）。

来源：二八轮动是中文量化圈经典大小盘轮动策略，邢不行《量化投资
学习入门指南》课程体系含大小盘轮动一节；规则参考公开博客
https://www.cnblogs.com/Linzj5950/articles/18509968
本文件为原版标的：大盘 510300.SS（沪深300ETF）、小盘 510500.SS
（中证500ETF）。A股 T+1/涨跌停/停牌/印花税未模拟（成本按 A股档
0.08% 每单位权重变化计，含印花税近似）。

规则：每日比较过去 20 日涨幅，全仓持有更强者；两者皆负空仓计息。
"""
import pandas as pd

from _portfolio_common import strongest_daily

SYMBOLS = ["510300.SS", "510500.SS"]
BENCHMARK = "510300.SS"
LOOKBACK = 20


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    return strongest_daily(prices[SYMBOLS], LOOKBACK)
