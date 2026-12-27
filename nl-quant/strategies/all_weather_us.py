"""全天候躺平版·美股（Dalio 公开简易权重）。

来源：知乎专栏《桥水基金全天候策略拆解，构建中国ETF躺平版策略》
https://zhuanlan.zhihu.com/p/1928931310233170748
适配差异：权重为 Dalio 公开简易版（股票30/中期国债15/长期国债40/
黄金7.5/大宗商品7.5）；该文做的是中国 ETF 版，此为美股原版标的：
SPY 30% / IEF 15% / TLT 40% / GLD 7.5% / DBC 7.5%。

规则：每月末信号、次日再平衡回目标权重，月内漂移。基准 SPY 买入
持有——保守多资产组合 vs 纯股票，比较的是风险收益取舍而非择时。
"""
import pandas as pd

from _portfolio_common import monthly_fixed_weights

SYMBOLS = ["SPY", "IEF", "TLT", "GLD", "DBC"]
BENCHMARK = "SPY"
TARGET = {"SPY": 0.30, "IEF": 0.15, "TLT": 0.40, "GLD": 0.075, "DBC": 0.075}


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_fixed_weights(pool.index, pool.columns,
                                 lambda _date: dict(TARGET))
