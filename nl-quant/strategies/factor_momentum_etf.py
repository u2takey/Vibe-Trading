"""因子动量轮动（Arnott et al. Factor Momentum 研究的ETF落地版）。
来源: https://trendsandbreakouts.com/factor-momentum
规则: MTUM/QUAL/VLUE/USMV月末按过去1个月(21交易日)收益排名,
等权持有前2, 月度调仓。原研究用多空因子收益, 此为多头ETF代理, 差异已标注。
基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
SYMBOLS=["MTUM","QUAL","VLUE","USMV"]; BENCHMARK="SPY"
def generate_weights(prices):
    pool=prices[SYMBOLS]; mom=momentum(pool,21)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); mv=mom.to_numpy()
    cols=list(pool.columns)
    for i in np.where(mask)[0]:
        if np.isnan(mv[i]).any(): continue
        order=np.argsort(-mv[i])[:2]; arr[i,:]=0.0
        for j in order: arr[i,j]=0.5
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
