"""红利低波/沪深300动量轮动（中文社区红利低波风格轮动公开思路）。
来源: https://www.agents-quant.com/blog/qixing-etf-rotation-local-backtest/
规则: 512890(红利低波)与510300月末比126日动量, 全仓更强者;
两者动量均负则持有511010国债ETF。基准510300。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
SYMBOLS=["512890.SS","510300.SS","511010.SS"]; BENCHMARK="510300.SS"
def generate_weights(prices):
    pool=prices[SYMBOLS]; mom=momentum(pool,126)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); mv=mom.to_numpy()
    cols=list(pool.columns); ci={c:i for i,c in enumerate(cols)}
    for i in np.where(mask)[0]:
        if np.isnan(mv[i]).any(): continue
        arr[i,:]=0.0
        a,b=mv[i,ci["512890.SS"]],mv[i,ci["510300.SS"]]
        if max(a,b)<=0: arr[i,ci["511010.SS"]]=1.0
        else: arr[i,ci["512890.SS" if a>=b else "510300.SS"]]=1.0
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
