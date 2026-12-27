"""Known-answer audit tests for nlquant.engine (2026-12-27).

Run: cd ~/workspace/nl-quant && python3 tests/test_engine_audit.py
Plain asserts, no pytest dependency.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nlquant.engine import backtest  # noqa: E402


def make_df(prices, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(prices))
    p = pd.Series(prices, index=idx, dtype=float)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p,
                         "adj_close": p, "volume": 1.0}, index=idx)


def test_always_long_equals_benchmark_minus_entry_cost():
    # position=1 decided every day; engine shifts by 1, so day0 earns 0,
    # day1 pays one entry turnover (0.05%+0.05%) and earns ret[1:].
    df = make_df([100, 110, 99, 108.9, 120])
    pos = pd.Series(1.0, index=df.index)
    m = backtest(df, pos, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)["metrics"]
    bench_gross = 120 / 100  # ret[0] is NaN->0, so bench = P[-1]/P[0]
    # Engine subtracts cost from the entry day's return (ret - c), it is
    # not multiplicative (1+ret)(1-c); difference is c*ret_day ~ 1e-5.
    # strat daily rets: 0, 0.10-0.001, -0.10, 0.10, 120/108.9-1
    expected = 1.099 * 0.90 * 1.10 * (120 / 108.9) - 1
    assert abs(m["benchmark_return"] - (bench_gross - 1)) < 1e-6, m
    assert abs(m["total_return"] - expected) < 1e-6, (m, expected)
    print("PASS always-long = B&H minus exactly one 0.10% entry cost")


def test_always_flat_is_zero():
    df = make_df([100, 50, 200, 10, 300])
    pos = pd.Series(0.0, index=df.index)
    m = backtest(df, pos, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)["metrics"]
    assert m["total_return"] == 0.0 and m["max_drawdown"] == 0.0, m
    assert m["trade_count"] == 0 and m["win_rate"] is None, m
    print("PASS always-flat = 0% return, 0 drawdown, no trades")


def test_synthetic_hand_computed():
    # prices:      100   110    99   108.9   98.01
    # daily ret:    -    +10%  -10%   +10%   -10%
    # decided pos:  1     1      0      0       1
    # held (shift): 0     1      1      0       0
    # turnover:     0     1      0      1       0   (entry d1, exit d3)
    # strat ret:    0   .099   -.10   -.001     0
    # equity factor = 1.099 * 0.90 * 0.999 = 0.9881109...
    df = make_df([100, 110, 99, 108.9, 98.01])
    pos = pd.Series([1, 1, 0, 0, 1], index=df.index, dtype=float)
    res = backtest(df, pos, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)
    m, curve = res["metrics"], res["curve"]
    expected_factor = 1.099 * 0.90 * 0.999
    assert abs(m["total_return"] - (expected_factor - 1)) < 1e-6, m
    assert list(curve["position"]) == [0, 1, 1, 0, 0], curve["position"]
    # one round trip, losing (0.9881... exit-cost day included) -> win 0
    assert m["trade_count"] == 1 and m["win_rate"] == 0.0, m
    # drawdown from peak 1.099 to 0.9881109
    assert abs(m["max_drawdown"] - (expected_factor / 1.099 - 1)) < 1e-6, m
    print("PASS synthetic hand-computed (lag, entry+exit costs, trade, DD)")


def test_no_lookahead_signal_day_jump_not_earned():
    # Price jumps +50% on day1 only. Signal decided day1 (after seeing
    # the jump) must NOT earn day1's return; only day2's (+0%).
    df = make_df([100, 150, 150, 150])
    pos = pd.Series([0, 1, 1, 1], index=df.index, dtype=float)
    m = backtest(df, pos, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)["metrics"]
    # held = [0,0,1,1]; entry cost on day2; returns after jump are 0
    assert abs(m["total_return"] - (-0.001)) < 1e-6, m
    assert abs(m["benchmark_return"] - 0.5) < 1e-6, m
    print("PASS no lookahead: signal-day jump not earned, only -0.10% cost")


def test_short_and_flip_cost():
    # decided: -1 from day0 -> held short from day1; price falls 10%/day
    df = make_df([100, 90, 81, 72.9])
    pos = pd.Series(-1.0, index=df.index)
    m = backtest(df, pos, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)["metrics"]
    # r = [0, 0.10-0.001, 0.10, 0.10]
    expected = 1.099 * 1.1 * 1.1 - 1
    assert abs(m["total_return"] - expected) < 1e-6, (m, expected)
    # flip long->short: turnover 2 charged 0.20%
    pos2 = pd.Series([1, 1, -1, -1], index=df.index, dtype=float)
    curve = backtest(df, pos2, start="2020-01-01", commission=0.0005, slippage=0.0005, cash_rate=0.0)["curve"]
    # held=[0,1,1,-1]; day3 ret=-10%, held -1 -> +10% minus 2*0.001
    assert abs(curve["strategy_return"].iloc[3] - (0.10 - 0.002)) < 1e-12
    print("PASS short P&L sign and long->short flip charged 0.20%")


def test_determinism():
    rng = np.random.default_rng(7)
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 500))
    df = make_df(prices, start="2019-01-01")
    pos = (df["adj_close"] > df["adj_close"].rolling(50).mean()).astype(float)
    a = backtest(df, pos, start="2019-06-01")["metrics"]
    b = backtest(df, pos, start="2019-06-01")["metrics"]
    assert a == b
    print("PASS determinism: identical metrics on rerun")



def test_crypto_sharpe_annualization():
    # Same daily returns: Sharpe with 365 periods = 252-version * sqrt(365/252)
    rng = np.random.default_rng(3)
    prices = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, 400))
    df = make_df(prices, start="2019-01-01")
    pos = pd.Series(1.0, index=df.index)
    s252 = backtest(df, pos, start="2019-01-01", cash_rate=0.0)["metrics"]["sharpe"]
    s365 = backtest(df, pos, start="2019-01-01",
                    periods_per_year=365, cash_rate=0.0)["metrics"]["sharpe"]
    assert abs(s365 / s252 - np.sqrt(365 / 252)) < 0.01, (s252, s365)
    print("PASS crypto Sharpe annualization scales by sqrt(365/252)")


def test_sharpe_excess_over_cash():
    # Always flat earning exactly cash rate -> excess return 0 -> Sharpe 0,
    # cash interest must not flatter Sharpe.
    rng = np.random.default_rng(11)
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 300))
    df = make_df(prices, start="2019-01-01")
    pos = pd.Series(0.0, index=df.index)
    m = backtest(df, pos, start=str(df.index[1].date()))["metrics"]
    assert abs(m["sharpe"]) < 1e-9, m
    print("PASS Sharpe on excess over cash rate (flat cash -> 0)")

if __name__ == "__main__":
    test_always_long_equals_benchmark_minus_entry_cost()
    test_always_flat_is_zero()
    test_synthetic_hand_computed()
    test_no_lookahead_signal_day_jump_not_earned()
    test_short_and_flip_cost()
    test_determinism()
    test_crypto_sharpe_annualization()
    


def test_cash_interest():
    # Always flat with default cash_rate=2%: equity compounds at daily
    # (1.02)**(1/252)-1 over the eval window; 252 bdays ~ +2%.
    df = make_df([100.0] * 253)
    pos = pd.Series(0.0, index=df.index)
    m = backtest(df, pos, start=str(df.index[0].date()))["metrics"]
    expected = 0.02  # 252 accrual days (day0 return NaN->0)
    assert abs(m["total_return"] - expected) < 1e-6, (m, expected)
    assert m["cash_rate"] == 0.02 and m["avg_exposure"] == 0.0
    # Half position: cash half earns interest, invested half flat price.
    pos_half = pd.Series(0.5, index=df.index)
    m2 = backtest(df, pos_half, start=str(df.index[0].date()),
                  commission=0.0, slippage=0.0)["metrics"]
    daily = 0.5 * (1.02 ** (1 / 252) - 1)
    # day0 NaN->0, then 252 days at half cash
    expected2 = (1 + daily) ** 252 - 1
    assert abs(m2["total_return"] - expected2) < 1e-6, (m2, expected2)
    # Full short: no idle cash, no interest (disclosed treatment).
    pos_short = pd.Series(-1.0, index=df.index)
    m3 = backtest(df, pos_short, start=str(df.index[0].date()),
                  commission=0.0, slippage=0.0)["metrics"]
    assert m3["total_return"] == 0.0, m3
    print("PASS cash interest: flat ~2%/yr, half-position half, short none")


def test_cost_tiers():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from nlquant.cli import cost_tier
    assert cost_tier("SPY") == 0.0002
    assert cost_tier("600519.SS") == 0.0008
    assert cost_tier("000001.SZ") == 0.0008
    assert cost_tier("BTC-USD") == 0.0010
    print("PASS cost tiers US 0.02% / A-share 0.08% / crypto 0.10%")


if __name__ == "__main__":
    test_cash_interest()
    test_cost_tiers()
    test_sharpe_excess_over_cash()
    print("ALL AUDIT + METHODOLOGY TESTS PASSED")

