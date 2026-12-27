"""月末效应（Lakonishok & Smidt 1988; QuantifiedStrategies公开版）。
来源: https://www.quantifiedstrategies.com/stock-market-seasonality-calendar/
规则: 每月倒数第5个交易日收盘买SPY, 次月第3个交易日收盘卖, 其余现金。
权重在买入日..卖出前一日为1(次日生效口径)。基准SPY持有。"""
import numpy as np, pandas as pd
SYMBOLS=["SPY"]; BENCHMARK="SPY"
def generate_weights(prices):
    idx=prices.index; w=pd.Series(0.0,index=idx)
    s=pd.Series(idx,index=idx)
    # trading-day rank from month end / from month start
    grp=s.groupby([idx.year,idx.month])
    rank_from_end=grp.transform(lambda x: pd.Series(range(len(x),0,-1),index=x.index))
    rank_from_start=grp.transform(lambda x: pd.Series(range(1,len(x)+1),index=x.index))
    # hold returns on last-4..last and first1..3: decision days last-5..last-1 and first1..2
    hold=((rank_from_end<=5)&(rank_from_end>=2))|((rank_from_start>=1)&(rank_from_start<=2))
    w[hold.to_numpy()]=1.0
    return pd.DataFrame({"SPY":w},index=idx)
