"""杠杆 ETF + 标的指数 200 日均线择时（TQQQ × QQQ 信号）。

来源：Michael Gayed《Leverage for the Long Run: A Systematic Approach
to Managing Risk and Magnifying Returns in Stocks》（2016，
Dow Award 论文）：用标的指数（如纳斯达克100/SPY）相对其 200 日
均线的位置决定是否持有 3 倍杠杆 ETF（如 TQQQ/UPRO），跌破均线
转现金，试图避开杠杆 ETF 在熊市中的毁灭性回撤与波动损耗，
保留牛市的杠杆收益（规则为公开内容，此处用自己的话复述）。

重要风险披露：TQQQ 为每日重置 3 倍杠杆，长期收益不等于 QQQ
长期收益的 3 倍；震荡市中每日重置产生杠杆衰减（volatility
decay），横盘越久、波动越大，衰减越重。择时只能避开持续下跌
趋势，避不开震荡衰减与跳空。本回测标的为 TQQQ 自身复权价，
衰减已内含在价格中，如实呈现。

精确规则（本实现）：
- 信号标的 QQQ（非 TQQQ 本身）：QQQ 复权收盘价 > QQQ 200 日
  简单移动平均 → 满仓持有 TQQQ（仓位 1）；否则空仓现金（0）；
- QQQ 数据由本文件经 nlquant.data.fetch 自行加载（本地缓存
  data/QQQ.csv，含回测起点之前的历史以预热 SMA200），按 TQQQ
  的交易日索引对齐（reindex + 前向填充兜底）；
- 只做多、二元仓位；QQQ 均线数据不足时空仓；
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，无未来函数；
  空仓现金按引擎口径计 2%/年利息；换仓成本按美股档
  总 0.02%/单位换手。
"""
import pandas as pd

from nlquant import data as data_mod

SIGNAL_SYMBOL = "QQQ"
MA_WINDOW = 200


def generate_positions(df: pd.DataFrame) -> pd.Series:
    fetch_start = (df.index.min() - pd.Timedelta(days=500)).date()
    fetch_end = df.index.max().date()
    qqq = data_mod.fetch(SIGNAL_SYMBOL, str(fetch_start), str(fetch_end))
    price = qqq["adj_close"] if "adj_close" in qqq else qqq["close"]
    ma = price.rolling(MA_WINDOW).mean()
    signal = (price > ma).astype(float).where(ma.notna(), 0.0)
    aligned = signal.reindex(df.index).ffill().fillna(0.0)
    return aligned
