"""邢不行小市值因子·美股 ETF 代理（差异巨大，醒目标注）。

来源：邢不行最知名公开策略是每月买市值最小的 10 只股票
（2006–2016 声称翻 400 倍），见 https://zhuanlan.zhihu.com/p/29601992
适配差异（核心局限）：个股全市场数据本引擎没有。本文件是小市值
因子的 ETF 代理 + 择时：长期持有小盘 ETF IWM，并用 200 日均线
择时（站上持有、跌破空仓计息），基准 SPY。与原策略每月选最小
10 只个股差异巨大：原策略超额来自极小市值个股的因子暴露与个股
层面的流动性/壳价值等，ETF 代理无法复现，仅检验「小盘暴露本身
+ 趋势择时」在美股是否成立。不要把本报告读成对原策略的验证或否定。
"""
import pandas as pd

SYMBOLS = ["IWM"]
BENCHMARK = "SPY"
MA_WINDOW = 200


def generate_weights(prices: pd.DataFrame) -> pd.DataFrame:
    price = prices["IWM"]
    ma = price.rolling(MA_WINDOW).mean()
    w = ((price > ma) & ma.notna()).astype(float)
    return w.to_frame("IWM")
