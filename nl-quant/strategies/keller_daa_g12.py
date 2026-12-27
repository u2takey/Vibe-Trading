"""Keller DAA-G12 防御资产配置（Keller & Keuning 2018, SSRN 3212862）。
来源: https://inversionmensual.com/en/strategies/daa/
规则: 13612W动量(12*1m+4*3m+2*6m+1*12m, 交易日21/63/126/252近似);
金丝雀VWO/BND均正: 12只风险资产前6等权; 一负: 前3各1/6+50%最佳现金资产
(SHY/IEF/LQD); 均负: 100%最佳现金资产。基准SPY。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask, momentum
RISK=["SPY","IWM","QQQ","VGK","EWJ","VWO","VNQ","GSG","GLD","TLT","HYG","LQD"]
CASH=["SHY","IEF","LQD"]; CANARY=["VWO","BND"]
SYMBOLS=list(dict.fromkeys(RISK+CASH+CANARY)); BENCHMARK="SPY"
def _score(pool):
    return (12*momentum(pool,21)+4*momentum(pool,63)+2*momentum(pool,126)+momentum(pool,252))
def generate_weights(prices):
    pool=prices[SYMBOLS]; sc=_score(pool)
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); sv=sc.to_numpy()
    cols=list(pool.columns); ci={c:i for i,c in enumerate(cols)}
    for i in np.where(mask)[0]:
        if np.isnan(sv[i]).any(): continue
        bad=sum(1 for c in CANARY if sv[i,ci[c]]<=0)
        risk_sorted=sorted(RISK,key=lambda s:-sv[i,ci[s]])
        best_cash=max(CASH,key=lambda s:sv[i,ci[s]])
        arr[i,:]=0.0
        if bad==0:
            for s in risk_sorted[:6]: arr[i,ci[s]]=1/6
        elif bad==1:
            for s in risk_sorted[:3]: arr[i,ci[s]]=1/6
            arr[i,ci[best_cash]]+=0.5
        else:
            arr[i,ci[best_cash]]=1.0
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
