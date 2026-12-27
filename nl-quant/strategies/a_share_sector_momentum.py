"""A股行业ETF动量轮动（开源金工行业轮动3.0的极简公开版适配）。
来源: https://bigquant.com/papers/b9408fc1-2ce1-4e4b-8e89-e5aebea6ac85
原研报: 六大模型多因子+双周调仓; 此处仅保留行业动量核心: 6只行业ETF
(证券/银行/医药/消费/军工/有色)月末按63日动量选前2等权, 动量为负的
份额留现金。差异巨大, 仅检验行业动量本身。基准510300。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
SYMBOLS=["512880.SS","512800.SS","512010.SS","159928.SZ","512660.SS","512400.SS"]
BENCHMARK="510300.SS"
def generate_weights(prices):
    pool=prices[SYMBOLS]; mom=momentum(pool,63)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); mv=mom.to_numpy()
    for i in np.where(mask)[0]:
        if np.isnan(mv[i]).any(): continue
        order=np.argsort(-mv[i])[:2]; arr[i,:]=0.0
        for j in order:
            if mv[i,j]>0: arr[i,j]=0.5
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
