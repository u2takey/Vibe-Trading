"""港美双重上市 ADR 折价套利（Leo 提出，2026-12-27）。

规则（Leo 原话）：选港股美股同时上市的公司，在美股交易时段看折价，
折价大于 1.5% 就在美股买入，回到 0% 或溢价就卖出，考虑当时汇率。

日线近似实现：
- 理论价 = 港股收盘价 × ADR 换算比例 ÷ USD/HKD 当日汇率；
  折价率 = ADR 收盘价 / 理论价 − 1（原始收盘价，非复权）。
- 时序：港股 T 日 16:00（北京时间）收盘早于美股 T 日开盘，故美股
  T 日可用港股 T 日收盘作参考；港股休市时用最近一个港股收盘价，
  距今超过 4 个自然日则当日不发新信号（保持原仓位）。
- 空仓且折价 < −1.5% → 满仓买入 ADR；持仓且折价 ≥ 0% → 清仓。
  仓位决定于美股 T 日收盘、次日生效（引擎口径，等价收盘成交）。
- 这不是无风险套利：美股时段港股已收盘，参考价是「昨收」性质，
  折价包含市场对港股次日走势的预期，收敛不保证；实盘盘中信号
  与日线收盘近似有差异。

ADR 比例（已核实）：
- 腾讯 TCEHY（OTC 非保荐 ADR）: 1 ADR = 1 股 0700.HK
  （Citi 存托计划 Ratio ORD:DR 1:1；SEC F-6 亦同）。
- 网易 NTES: 1 ADS = 5 股 9999.HK（2020-10-01 起；此前 1:25，
  故回测自 2020-10-05 起，避开比例变更期）。
- 小鹏 XPEV: 1 ADS = 2 股 9868.HK（SEC 20-F / 公司公告）。
"""
import pandas as pd

PAIRS = {
    # ADR: (港股代码, ADR比例=每ADR对应港股股数, 回测起始)
    "TCEHY": ("0700.HK", 1, "2010-01-01"),
    "NTES": ("9999.HK", 5, "2020-10-05"),
    "XPEV": ("9868.HK", 2, "2021-07-07"),
}
BUY_DISCOUNT = -0.015
SELL_DISCOUNT = 0.0
MAX_HK_STALE_DAYS = 4


def discount_series(adr: pd.DataFrame, hk: pd.DataFrame,
                    fx: pd.Series, ratio: float) -> pd.DataFrame:
    """美股交易日索引上的折价率序列。

    adr/hk: OHLCV（close 为原始收盘价）；fx: USD/HKD 日汇率。
    返回 DataFrame[disc, hk_close, hk_date, fx, stale_days]。
    """
    df = pd.DataFrame(index=adr.index)
    df["adr_close"] = adr["close"]
    df["hk_close"] = hk["close"].reindex(df.index, method="ffill")
    df["hk_date"] = pd.Series(hk.index, index=hk.index).reindex(
        df.index, method="ffill")
    df["fx"] = fx.reindex(df.index, method="ffill")
    df = df.dropna(subset=["adr_close", "hk_close", "fx"])
    df["disc"] = df["adr_close"] / (df["hk_close"] * ratio / df["fx"]) - 1.0
    df["stale_days"] = (pd.Series(df.index, index=df.index)
                        - df["hk_date"]).dt.days
    return df


def generate_positions(disc: pd.DataFrame) -> pd.Series:
    """折价 < −1.5% 买入、≥ 0% 卖出的状态机仓位（0/1）。

    参考价过旧（港股休市 >4 天）的日子不改变仓位。
    """
    pos = pd.Series(0.0, index=disc.index)
    holding = False
    for date, row in disc.iterrows():
        if row["stale_days"] <= MAX_HK_STALE_DAYS:
            if not holding and row["disc"] < BUY_DISCOUNT:
                holding = True
            elif holding and row["disc"] >= SELL_DISCOUNT:
                holding = False
        pos[date] = 1.0 if holding else 0.0
    return pos
