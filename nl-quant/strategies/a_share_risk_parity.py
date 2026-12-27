"""A股逆波动风险平价（桥水风险平价思想的中国ETF落地, 公开实践参考）。
来源: https://idealauror.github.io/all-weather-portfolio/
规则: 510300/511260(10年国债)/518880(黄金)/511010(5年国债)月末按
过去60日波动率倒数加权, 月度调仓。无杠杆。基准510300。"""
import numpy as np, pandas as pd
from _portfolio_common import month_end_mask
SYMBOLS=["510300.SS","511260.SS","518880.SS","511010.SS"]; BENCHMARK="510300.SS"
def generate_weights(prices):
    pool=prices[SYMBOLS]; rets=pool.pct_change()
    vol=rets.rolling(60).std()
    w=pd.DataFrame(np.nan,index=pool.index,columns=pool.columns)
    mask=month_end_mask(pool.index); arr=w.to_numpy(); vv=vol.to_numpy()
    for i in np.where(mask)[0]:
        if np.isnan(vv[i]).any() or (vv[i]<=0).any(): continue
        inv=1.0/vv[i]; arr[i,:]=inv/inv.sum()
    return pd.DataFrame(arr,index=pool.index,columns=pool.columns)
