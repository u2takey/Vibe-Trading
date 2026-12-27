"""KDJ 金叉死叉（带超买/超卖过滤）——招商银行 600036.SS。

来源（公开中文站点，2026-12-27 查阅）：
- shoupan《KDJ策略：原理、买卖规则与 A 股实测》
  https://www.shoupan.asia/strategy/kdj
- 原作者声称（转述，非本站验证）：在其 229 只 A 股、近 2 年
  （数据截至 2026-11-23）的实测中，KDJ 默认参数中位收益 +42.7%，
  24% 的个股跑赢同期买入持有，中位最大回撤 -40.1%、中位胜率 43%、
  中位交易 36 笔；其口径为信号收盘后产生、次日开盘成交，
  扣除佣金与印花税。作者同时提示该策略信号密集、手续费磨损明显，
  强趋势里 K/D 钝化会使交叉信号失真。

精确规则（本文件按原文实现）：
- KDJ(9,3,3)：RSV = (收盘 - 近 9 日最低) / (近 9 日最高 - 近 9 日最低) * 100；
  K = 2/3 * 前一日 K + 1/3 * RSV；D = 2/3 * 前一日 D + 1/3 * K；
  K、D 初值均取 50（行情软件常用初值，原文未注明，本站假设并披露）。
- 买入：K 上穿 D（金叉，前一日 K <= D、当日 K > D）且当日 K < 80
  → 目标仓位 1（满仓）。
- 卖出：K 下穿 D（死叉，前一日 K >= D、当日 K < D）且当日 K > 20
  → 目标仓位 0（空仓）。
- 未触发任一条件时保持原仓位；只做多、二元仓位；初始空仓，
  等第一个符合过滤条件的金叉才入场。
- 引擎约定：t 日收盘决定仓位，赚 t+1 日收益（与原文「次日开盘成交」
  略有差异：本站按次日全天收益计，不单独取开盘价）。

假设与近似：
- 高/低价按 adj_close/close 的比例同步复权后再算 RSV，
  避免除权除息日在 9 日窗口内造成假跳变；原文口径未注明复权方式。
- T+1、涨跌停、停牌、印花税未模拟；佣金+滑点各 0.05%
  按仓位变化幅度由引擎收取（原文含印花税，本站成本口径更低，
  结果相对原文口径偏乐观）。
"""
import numpy as np
import pandas as pd

N = 9            # RSV 周期
BUY_K_MAX = 80.0   # 金叉买入要求 K < 80（不在超买区）
SELL_K_MIN = 20.0  # 死叉卖出要求 K > 20（不在超卖区）


def generate_positions(df: pd.DataFrame) -> pd.Series:
    close = df["close"].astype(float)
    if "adj_close" in df:
        factor = (df["adj_close"] / close).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    else:
        factor = pd.Series(1.0, index=df.index)
    adj_close = close * factor
    adj_high = df["high"].astype(float) * factor
    adj_low = df["low"].astype(float) * factor

    hh = adj_high.rolling(N).max()
    ll = adj_low.rolling(N).min()
    span = (hh - ll).replace(0.0, np.nan)
    rsv = ((adj_close - ll) / span * 100.0).to_numpy(dtype=float)

    k_val, d_val = 50.0, 50.0
    prev_k, prev_d = k_val, d_val
    holding = 0.0
    pos = np.zeros(len(df))
    for i in range(len(df)):
        if not np.isnan(rsv[i]):
            prev_k, prev_d = k_val, d_val
            k_val = 2.0 / 3.0 * k_val + 1.0 / 3.0 * rsv[i]
            d_val = 2.0 / 3.0 * d_val + 1.0 / 3.0 * k_val
            golden = prev_k <= prev_d and k_val > d_val
            death = prev_k >= prev_d and k_val < d_val
            if golden and k_val < BUY_K_MAX:
                holding = 1.0
            elif death and k_val > SELL_K_MIN:
                holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
