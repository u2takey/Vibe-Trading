"""随机指标超卖金叉（Stochastic oversold cross，FS-003 公开版）。

来源：forensics.us 公开脚本库 FS-003
https://www.forensics.us/backtesting/scripts/fs-003
（规则为公开内容，此处用自己的话复述，不转载原文）。

原作者/公开声称：在 10 年美股（价格 >= 7 美元、日成交额 >= 2000 万
美元、含退市股）上按锁定规则测得 110,294 笔交易，扣除每笔 0.10%
成本后单笔平均 +0.28%，随机入场对照为 -0.01%。

精确规则（本实现）：
- 指标：慢速随机指标 (14,3,3)：原始 %K = (收盘 - 14 日最低) /
  (14 日最高 - 14 日最低) * 100，%K 为其 3 日均线，%D 为 %K 的
  3 日均线；
- 入场：空仓且昨日 %K、%D 均 < 20，今日 %K 上穿 %D -> 满仓
  （引擎次日生效，等价于信号日收盘成交；原版为次日开盘，口径
  差异在报告中注明）；
- 止损：信号日往前 5 日（含信号日）最低价 - 0.01（复权口径下
  0.01 按复权因子缩放），固定不移动；本站日线引擎以「收盘价
  跌破止损价则离场」近似原版盘中止损单；
- 离场：持仓且（%K 收盘 > 80，或收盘跌破止损价，或持仓满
  20 个交易日）-> 空仓；无做空、无加仓、无趋势过滤；
- OHLC 按 adj_close/close 因子复权后再算指标与止损；
- 成本美股总 0.02%/换手，空仓现金 2%/年计息。
"""
import numpy as np
import pandas as pd

PERIOD = 14
SMOOTH_K = 3
SMOOTH_D = 3
OVERSOLD = 20.0
OVERBOUGHT = 80.0
STOP_LOOKBACK = 5
MAX_HOLD_DAYS = 20


def generate_positions(df: pd.DataFrame) -> pd.Series:
    factor = (df["adj_close"] / df["close"]) if "adj_close" in df else 1.0
    high = df["high"] * factor
    low = df["low"] * factor
    close = df["adj_close"] if "adj_close" in df else df["close"]

    ll = low.rolling(PERIOD).min()
    hh = high.rolling(PERIOD).max()
    rng = (hh - ll).replace(0, np.nan)
    raw_k = (close - ll) / rng * 100.0
    pct_k = raw_k.rolling(SMOOTH_K).mean()
    pct_d = pct_k.rolling(SMOOTH_D).mean()
    stop_base = low.rolling(STOP_LOOKBACK).min()
    cent = 0.01 * (factor if not isinstance(factor, float) else 1.0)

    k = pct_k.to_numpy()
    d = pct_d.to_numpy()
    c = close.to_numpy()
    sb = stop_base.to_numpy()
    ct = cent.to_numpy() if hasattr(cent, "to_numpy") else np.full(len(df), cent)

    pos = np.zeros(len(df))
    holding = False
    hold_days = 0
    stop_price = np.nan
    for i in range(len(df)):
        if np.isnan(k[i]) or np.isnan(d[i]):
            pos[i] = 1.0 if holding else 0.0
            continue
        if holding:
            hold_days += 1
            # hold_days counts position-decision days since entry signal;
            # entry signal day = day 0, held days are the next 20.
            if k[i] > OVERBOUGHT or c[i] <= stop_price or hold_days >= MAX_HOLD_DAYS:
                holding = False
                hold_days = 0
                stop_price = np.nan
        elif i > 0 and not np.isnan(k[i - 1]) and not np.isnan(d[i - 1]):
            if k[i - 1] < OVERSOLD and d[i - 1] < OVERSOLD and k[i - 1] <= d[i - 1] and k[i] > d[i]:
                holding = True
                hold_days = 0
                stop_price = sb[i] - ct[i]
        pos[i] = 1.0 if holding else 0.0
    return pd.Series(pos, index=df.index)
