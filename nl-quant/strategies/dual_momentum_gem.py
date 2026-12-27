"""双动量 GEM（Gary Antonacci, Dual Momentum Investing 2014; 2012 SSRN）。
来源: https://conf-zone.com/en/strategy/dual-momentum
规则: 月末看过去12个月(252交易日近似)总收益; SPY未跑赢BIL(国库券)则全仓AGG,
否则全仓SPY/EFA中12个月收益更高者。基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
SYMBOLS=["SPY","EFA","AGG","BIL"]; BENCHMARK="SPY"
def generate_weights(prices):
    pool=prices[SYMBOLS]; mom=momentum(pool,252)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); mv=mom.to_numpy()
    cols=list(pool.columns)
    for i in np.where(mask)[0]:
        if np.isnan(mv[i]).any(): continue
        arr[i,:]=0.0
        if mv[i,cols.index("SPY")]<=mv[i,cols.index("BIL")]:
            arr[i,cols.index("AGG")]=1.0
        else:
            pick="SPY" if mv[i,cols.index("SPY")]>=mv[i,cols.index("EFA")] else "EFA"
            arr[i,cols.index(pick)]=1.0
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
