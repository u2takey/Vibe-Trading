"""52周新高突破（52-Week High Breakout）——收盘创一年新高买入，跌破20日低点卖出。

来源（公开博客，2026-12-27 打开核对）：
- Varyn《52-week high breakout strategy: 10-year NSE backtest》
  https://varyn.in/backtests/52-week-high-breakout-backtest/ （2026-12-03 发布）
- 作者声称（其自测，印度 NSE 10 只大盘股，2016-11-10 至 2026-11-09）：
  日线收盘高于此前 250 个交易日最高价买入、收盘低于此前 20 个交易日
  最低价卖出，120 笔交易胜率 43.3%，扣印度费用后总收益 +15.82%
  （约年化 1.5%），同期持有同批股票 +279.08%；最大回撤仅 -8.83%
  （持有 -36.19%），在场时间约 27%。即：回撤小主要因为大多时间空仓，
  收益大幅跑输买入持有。本文件把同一规则原样搬到单标的 AMD 复核。

精确规则（与来源字面一致，仅执行时点按本引擎约定）：
- 入场：空仓时，当日收盘价 > 此前 250 个交易日的最高价
  （high 列，不含当日，shift(1) 防未来函数）→ 目标仓位 1（满仓）。
  来源用 250 日（约 52 周，印度一年约 250 个交易日），本回测照用 250，
  不改成美股惯用的 252，以免偏离来源。
- 出场：持仓时，当日收盘价 < 此前 20 个交易日的最低价
  （low 列，不含当日）→ 目标仓位 0（清仓）。
- 其余时间保持原仓位；只做多、二元仓位；250 日数据不足（预热期）空仓。
- 来源为次日开盘成交；本引擎约定 t 日收盘决定的仓位赚 t+1 日收益
  （等价于次日生效），信号只用 t 日及之前数据，无未来函数。
- 价格口径：信号用原始 close/high/low，收益用复权价（引擎约定）。
  AMD 本区间无拆股、无分红，原始价与复权价基本一致。
"""
import numpy as np
import pandas as pd

ENTRY_DAYS = 250
EXIT_DAYS = 20


def generate_positions(df: pd.DataFrame) -> pd.Series:
    entry_channel = df["high"].rolling(ENTRY_DAYS).max().shift(1)
    exit_channel = df["low"].rolling(EXIT_DAYS).min().shift(1)

    pos = np.zeros(len(df))
    holding = 0.0
    c = df["close"].to_numpy()
    hi = entry_channel.to_numpy()
    lo = exit_channel.to_numpy()
    for i in range(len(df)):
        if holding == 0.0 and not np.isnan(hi[i]) and c[i] > hi[i]:
            holding = 1.0
        elif holding == 1.0 and not np.isnan(lo[i]) and c[i] < lo[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
