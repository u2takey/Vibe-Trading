"""收益率曲线择时（10年-3月利差, 纽约联储衰退模型常用指标）。
来源: https://guptagaurav.info/articles/does-an-inverted-yield-curve-still-mean-recession
规则: 月末10Y(^TNX)-3M(^IRX)利差>0持有SPY, 倒挂则持有IEF, 月度检查。
注: 收益率序列由runner注入prices的TNX/IRX列。基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask
SYMBOLS=["SPY","IEF"]; BENCHMARK="SPY"
def generate_weights(prices):
    pool=prices[SYMBOLS]; spread=prices["TNX"]-prices["IRX"]
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy()
    for i in np.where(mask)[0]:
        if pd.isna(spread.iloc[i]) or pool.iloc[i].isna().any(): continue
        arr[i,:]=[1.0,0.0] if spread.iloc[i]>0 else [0.0,1.0]
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
