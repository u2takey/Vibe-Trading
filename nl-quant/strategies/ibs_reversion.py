"""IBS（Internal Bar Strength）均值回归策略。

来源：QuantifiedStrategies.com（其 Substack 公开文章
「The IBS Indicator: The Powerful Indicator You Have Never Heard of」，
https://quantifiedstrategies.substack.com/p/the-ibs-indicator-the-powerful-indicator ）。
作者声称（转述）：在 QQQ 上「IBS 低于 0.1 买入、高于 0.9 卖出」的简单规则
过去约 30 年年化收益约 14%、单笔平均收益约 0.9%、胜率约 70%，
净值由 100,000 升至约 330 万；并提醒必须尽量贴近收盘价成交，
拖到次日开盘会使单笔平均收益由 0.9% 降至 0.75%。

精确规则：
- IBS = (close - low) / (high - low)，取值 0~1；high==low 时无定义，按 0.5 处理（不触发）。
- 空仓时当日 IBS < 0.1（收盘贴近日内低点，弱势）→ 目标仓位 1（满仓做多）；
- 持仓时当日 IBS > 0.9（收盘贴近日内高点，强势）→ 目标仓位 0（清仓）；
- 其余时间保持原仓位；只做多、二元仓位，无止损、无趋势过滤。
- 假设与差异：原文以信号日收盘价成交；本引擎为 t 日收盘决定仓位、赚 t+1 日
  收益，等价于信号日收盘价成交（审计 2026-12-27 更正旧「延迟成交」措辞），
  与原文口径一致，实盘需贴近收盘下单才能接近。成本按全站分档
  （美股总 0.02%/换手），空仓现金按 2%/年计息。IBS 用原始 OHLC 计算，
  收益用复权价。
"""
import numpy as np
import pandas as pd

BUY_BELOW = 0.1
SELL_ABOVE = 0.9


def generate_positions(df: pd.DataFrame) -> pd.Series:
    spread = df["high"] - df["low"]
    ibs = ((df["close"] - df["low"]) / spread.replace(0, np.nan)).fillna(0.5)
    pos = np.zeros(len(df))
    holding = 0.0
    v = ibs.to_numpy()
    for i in range(len(df)):
        if holding == 0.0 and v[i] < BUY_BELOW:
            holding = 1.0
        elif holding == 1.0 and v[i] > SELL_ABOVE:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
