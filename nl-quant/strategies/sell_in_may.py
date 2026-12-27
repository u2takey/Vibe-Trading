"""Sell in May / Halloween 季节性择时（只做多、二元仓位）。

来源（公开博客）：1KAlpha《Does "Sell in May and Go Away" Actually
Work? A 152-Year Test》（2026-08-24），
http://1kalpha.com/blog/sell-in-may-sp500-backtest
该文复述 Bouman & Jacobsen 2002 年 American Economic Review 的
Halloween 指标：11 月–次年 4 月（冬季）收益系统性高于 5–10 月
（夏季）。作者用 1871–2023 年标普500月度数据检验后声称：季节差
真实存在（冬季半年均值 +6.1% vs 夏季 +4.2%），但夏季均值仍为正，
所以「每年 5 月清仓、11 月买回」的字面策略长期大幅跑输买入持有。
本报告把这条规则原样搬到 SPY 日线 2010–2025 复核（规则为公开
内容，此处用自己的话复述，不转载原文）。

精确规则（本实现）：
- 下一交易日落在 11、12、1、2、3、4 月 → 目标仓位 1（满仓）；
- 下一交易日落在 5、6、7、8、9、10 月 → 目标仓位 0（现金）。
- 日历是事先已知的，用「下一交易日的月份」只是让持仓日恰好覆盖
  11–4 月，不涉及任何价格未来函数；引擎约定 t 日收盘决定仓位、
  赚 t+1 日收益。样本最后一日无下一交易日，按当日月份处理。
- 只做多、无杠杆；现金收益按 0 计（与来源的保守口径一致）。
"""
import pandas as pd

HOLD_MONTHS = {11, 12, 1, 2, 3, 4}


def generate_positions(df: pd.DataFrame) -> pd.Series:
    months = pd.Series(df.index.month, index=df.index)
    next_month = months.shift(-1).fillna(months)
    return next_month.isin(HOLD_MONTHS).astype(float)
