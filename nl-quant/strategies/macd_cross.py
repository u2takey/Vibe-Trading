"""MACD 金叉死叉（Gerald Appel 1970 年代提出）。

自然语言描述：MACD 线（DIF）在信号线（DEA）上方时满仓持有，下方时空仓；
DIF 上穿 DEA 为金叉买入，下穿为死叉卖出。

精确规则：
- DIF = 复权收盘价 12 日 EMA − 26 日 EMA；DEA = DIF 的 9 日 EMA
  （EMA 用 ewm adjust=False 递推，标准参数 12/26/9）；
- DIF > DEA → 目标仓位 1；否则 0；只做多、二元仓位；
- 预热期（前 26 日）空仓，避免 EMA 初值噪声；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数。
"""
import pandas as pd


def generate_positions(df: pd.DataFrame) -> pd.Series:
    price = df["adj_close"] if "adj_close" in df else df["close"]
    dif = (price.ewm(span=12, adjust=False).mean()
           - price.ewm(span=26, adjust=False).mean())
    dea = dif.ewm(span=9, adjust=False).mean()
    pos = (dif > dea).astype(float)
    pos.iloc[:26] = 0.0
    return pos
