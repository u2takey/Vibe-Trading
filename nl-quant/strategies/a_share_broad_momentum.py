"""A股宽基动量轮动（每月买最强）。

来源：公开回测文章
https://fintools.mangofolio.com/articles/momentum-rotation-etf.html
该文结论为 A股宽基动量轮动跑输等权；本文件独立复测同类规则。
池：510050.SS（上证50）/510300.SS（沪深300）/510500.SS（中证500）/
159915.SZ（创业板）/512100.SS（中证1000，2016-09-29 起有 Yahoo
数据，上市及 60 日动量预热前在池中剔除）。
A股 T+1/涨跌停/停牌/印花税未模拟（成本 A股档 0.08%）。

规则：每月末以过去 60 个交易日（约 3 个月）涨幅选最强 1 只全仓
持有，最强动量 <= 0 时持现金计息。月末信号、次日生效。
"""
import pandas as pd

from _portfolio_common import momentum, monthly_from_scores

SYMBOLS = ["510050.SS", "510300.SS", "510500.SS", "159915.SZ", "512100.SS"]
BENCHMARK = "510300.SS"
LOOKBACK = 60


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_from_scores(momentum(pool, LOOKBACK), top_n=1)
