"""永久组合（Harry Browne, Fail-Safe Investing 1999）。
来源: https://finabase.io/learn/strategies/permanent-and-all-weather-portfolios
规则: SPY/TLT/GLD/BIL各25%, 每年12月末再平衡回25%, 其余时间漂移。基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask
SYMBOLS=["SPY","TLT","GLD","BIL"]; BENCHMARK="SPY"
def generate_weights(prices):
    pool=prices[SYMBOLS]
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index)&(pool.index.month==12)
    arr=w.to_numpy()
    for i in np.where(mask)[0]:
        if pool.iloc[i].isna().any(): continue
        arr[i,:]=0.25
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
