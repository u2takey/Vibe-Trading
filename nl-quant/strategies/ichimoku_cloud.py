"""一目均衡表 Ichimoku 云突破（只做多）——GLD 日线。

来源（公开脚本，2026-12-27 查阅）：
- TradingView 公开脚本《Ichimoku Cloud Strategy (Trend + Breakout)》，
  作者 edwinardyanto（闭源脚本，规则在说明页公开）。
  https://www.tradingview.com/script/01YwV8Tj-Ichimoku-Cloud-Strategy-Trend-Breakout/
- 原作者规则（意译）：只做多。入场须四条件同日成立——
  转折线 Tenkan(9) > 基准线 Kijun(26)；Kijun 同时高于云层两条边界
  先行带 A / B（即基准线整体在云上方）；Tenkan 上升；Kijun 上升。
  出场：价格跌破云层下沿，或 Tenkan 下穿 Kijun（后者为可开关项，默认开）。
  可选 ATR 止损/止盈（2×ATR / 3×ATR，默认可开关）。
- 原作者声称：在 BTCUSDT 4 小时图（Binance，2017-08-17~2026-02-26）、
  初始 1,000 USDT、佣金 0.05%、每笔 10% 仓位设置下，198 笔交易、
  胜率 42.42%、盈利因子 1.829、最大回撤 6.09%。

本文件精确规则（日线复现，假设披露）：
- Tenkan = (9 日最高 + 9 日最低)/2；Kijun = (26 日最高 + 26 日最低)/2；
  先行带 A = (Tenkan+Kijun)/2，先行带 B = (52 日最高+52 日最低)/2；
  当日云层 = A、B 各前移 26 日后的值（shift(26)，标准位移，
  防未来函数；原作者说明用 displacement-1 索引，差异 1 日，此处取标准 26）。
- 空仓时：四入场条件同日成立（Tenkan>Kijun、Kijun>云上沿、
  Tenkan>昨日 Tenkan、Kijun>昨日 Kijun）→ 目标仓位 1。
  注：Kijun>云上沿蕴含价格通常在云上方，比「价格在云上+TK 多头」更严，
  与原作者「基准线锚定在云上方」的结构过滤一致。
- 持仓时：收盘价 < 云下沿，或 Tenkan 下穿 Kijun
  （昨日 Tenkan>=Kijun 且今日 Tenkan<Kijun）→ 目标仓位 0。
  其余时间保持原仓位（滞回，不因入场条件失效就出场）。
- 与原版差异：标的换为 GLD（黄金 ETF）日线而非 BTCUSDT 4 小时；
  关闭可选 ATR 止损/止盈；仓位为满仓/空仓二元（原作者每笔 10% 仓位，
  其最大回撤 6.09% 与仓位缩放强相关，不可直接对比）。
- 引擎约定：t 日收盘决定的仓位赚 t+1 日收益，信号只用 t 日及之前数据。
"""
import numpy as np
import pandas as pd

TENKAN = 9
KIJUN = 26
SENKOU_B = 52
DISPLACEMENT = 26


def _midpoint(df: pd.DataFrame, n: int) -> pd.Series:
    return (df["high"].rolling(n).max() + df["low"].rolling(n).min()) / 2.0


def generate_positions(df: pd.DataFrame) -> pd.Series:
    close = df["close"]
    tenkan = _midpoint(df, TENKAN)
    kijun = _midpoint(df, KIJUN)
    span_a = ((tenkan + kijun) / 2.0).shift(DISPLACEMENT)
    span_b = _midpoint(df, SENKOU_B).shift(DISPLACEMENT)
    cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
    cloud_bottom = pd.concat([span_a, span_b], axis=1).min(axis=1)

    entry = (
        (tenkan > kijun)
        & (kijun > cloud_top)
        & (tenkan > tenkan.shift(1))
        & (kijun > kijun.shift(1))
    )
    exit_ = (close < cloud_bottom) | (
        (tenkan.shift(1) >= kijun.shift(1)) & (tenkan < kijun)
    )

    pos = np.zeros(len(df))
    holding = 0.0
    e = entry.fillna(False).to_numpy()
    x = exit_.fillna(False).to_numpy()
    for i in range(len(df)):
        if holding == 0.0 and e[i]:
            holding = 1.0
        elif holding == 1.0 and x[i]:
            holding = 0.0
        pos[i] = holding
    return pd.Series(pos, index=df.index)
