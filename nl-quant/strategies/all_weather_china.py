"""全天候中国 ETF 版（Dalio 公开简易权重）。

来源：知乎专栏《桥水基金全天候策略拆解，构建中国ETF躺平版策略》
https://zhuanlan.zhihu.com/p/1928931310233170748 （原文即中国版）。
权重：股票 510300.SS 30% / 5年国债ETF 511020.SS 15% / 10年国债
ETF 511260.SS 40% / 黄金ETF 518880.SS 7.5% / 豆粕ETF 159985.SZ 7.5%。
数据处理（Yahoo 首日为准，报告注明）：
- 511260.SS 数据自 2017-08-04 起；此前 40% 长债仓位用国债ETF
  511010.SS 代理（原计划用 511020 替代，但其 Yahoo 数据自
  2018-12-21 才有，故链式改用 511010）。
- 511020.SS 数据自 2018-12-21 起；此前 15% 中债仓位用 511010.SS 代理。
- 159985.SZ 数据自 2019-09-24 起；此前 7.5% 商品仓位持现金计息。
每月末信号、次日再平衡，月内漂移。A股 T+1/涨跌停/停牌/印花税
未模拟（成本 A股档 0.08%）。
"""
import pandas as pd

from _portfolio_common import monthly_fixed_weights

SYMBOLS = ["510300.SS", "511020.SS", "511260.SS", "518880.SS",
           "159985.SZ", "511010.SS"]
BENCHMARK = "510300.SS"


def _weights_on(date) -> dict:
    w = {"510300.SS": 0.30, "518880.SS": 0.075}
    # 15% 中期国债：511020 数据自 2018-12-21 起，此前 511010 代理
    if date >= pd.Timestamp("2018-12-21"):
        w["511020.SS"] = 0.15
    else:
        w["511010.SS"] = w.get("511010.SS", 0.0) + 0.15
    # 40% 长期国债：511260 数据自 2017-08-04 起，此前 511010 代理
    if date >= pd.Timestamp("2017-08-04"):
        w["511260.SS"] = 0.40
    else:
        w["511010.SS"] = w.get("511010.SS", 0.0) + 0.40
    # 7.5% 豆粕：159985 数据自 2019-09-24 起，此前持现金
    if date >= pd.Timestamp("2019-09-24"):
        w["159985.SZ"] = 0.075
    return w


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    pool = prices[SYMBOLS]
    return monthly_fixed_weights(pool.index, pool.columns, _weights_on)
