"""隔夜收益异象（Lou, Polk & Skouras 2019; Alpha Architect成本检验）。
来源: https://alphaarchitect.com/trading-costs-wipe-out-the-overnight-return-anomaly/
规则: 每日收盘买SPY、次日开盘卖, 只赚隔夜段; 日内空仓现金计息近似
(现金2%/年按日计入策略日收益)。由runner用open/close直接计算净值,
不用组合引擎。基准SPY买入持有。"""
SYMBOLS=["SPY"]; BENCHMARK="SPY"
