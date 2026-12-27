"""A股股/债/金三资产动量（大类资产动量公开框架的A股版）。
来源: https://www.pandaaiquant.com/community/post/1587
规则: 510300/518880/511010月末比126日动量, 全仓最强且为正者,
全负则现金。基准510300。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
SYMBOLS=["510300.SS","518880.SS","511010.SS"]; BENCHMARK="510300.SS"
def generate_weights(prices):
    pool=prices[SYMBOLS]; mom=momentum(pool,126)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); mv=mom.to_numpy()
    for i in np.where(mask)[0]:
        if np.isnan(mv[i]).any(): continue
        arr[i,:]=0.0; j=int(np.argmax(mv[i]))
        if mv[i,j]>0: arr[i,j]=1.0
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
