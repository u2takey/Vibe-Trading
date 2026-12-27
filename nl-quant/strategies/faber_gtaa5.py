"""Faber GTAA5（Mebane Faber 2007, J. Wealth Mgmt; SSRN 962461）。
来源: https://inversionmensual.com/en/strategies/faber-gtaa-5/
规则: SPY/EFA/IEF/GSG/VNQ各20%; 月末价高于10个月末均线则持有该20%,
否则该份转现金(计息2%)。基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask
SYMBOLS=["SPY","EFA","IEF","GSG","VNQ"]; BENCHMARK="SPY"
def generate_weights(prices):
    pool=prices[SYMBOLS]
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); me=np.where(mask)[0]
    monthly=pool.iloc[me]; sma=monthly.rolling(10).mean()
    arr=w.to_numpy()
    for k,i in enumerate(me):
        row=monthly.iloc[k]; avg=sma.iloc[k]
        if avg.isna().any() or row.isna().any(): continue
        arr[i,:]=[(0.2 if row[s]>avg[s] else 0.0) for s in pool.columns]
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
