"""EMA 9/21 均线交叉（只做多简化版）——BTC-USD 日线。

来源（公开博客，2026-12-27 查阅）：
- Profit Prism《EMA Crossover Strategy (9/21): Rules and Backtest Results》
  https://profitprismx.com/learn/ema-crossover-strategy
  作者署名：Profit Prism（站点团队，无个人署名），2026-10-21 发布。
- 原作者规则（意译）：9 日 EMA 上穿 21 日 EMA 时在该 K 线收盘做多，
  下穿时做空，反向交叉平仓并反手；每笔带 2×ATR(14) 止损。
- 原作者声称：在 6 个币种（BTC/ETH/SOL/XRP/BNB/DOGE）USDT 永续合约
  2020-01-01~2026-09-30 的自测中，日线级别平均每笔 +0.91R
  （R=入场到止损的距离）、胜率 30.7%、7 年中 6 年为正、6 个币种均为正，
  其中日线多头平均 +1.84R、空头约 -0.02R；15 分钟级别为负。

本文件精确规则（简化，假设披露）：
- EMA9 / EMA21 用收盘价计算（pandas ewm span=9/21, adjust=False，
  首值以首个收盘价播种；预热期数据由引擎在回测区间前多取）。
- 当日 EMA9 > EMA21 → 目标仓位 1（满仓做多）；EMA9 <= EMA21 → 0（空仓）。
  即状态式持有，等价于「上穿买入、下穿卖出」，不做空。
- 与原版差异：去掉做空（原作者自测空头约零贡献）、去掉 2×ATR 止损与
  按 R 定仓位，改为单标的二元仓位满仓/空仓；标的为 BTC 现货日线
  （Yahoo BTC-USD，7 天/周交易），非永续合约，无资金费率。
  因此收益口径与原作者的 R 倍数不可直接对比，只能检验
  「日线 9/21 交叉多头方向有效」这一核心声称。
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，信号只用 t 日及之前数据。
"""
import pandas as pd

FAST = 9
SLOW = 21


def generate_positions(df: pd.DataFrame) -> pd.Series:
    close = df["close"]
    ema_fast = close.ewm(span=FAST, adjust=False).mean()
    ema_slow = close.ewm(span=SLOW, adjust=False).mean()
    return (ema_fast > ema_slow).astype(float)
