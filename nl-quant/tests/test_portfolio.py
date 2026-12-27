"""Known-answer tests for nlquant.portfolio (multi-asset engine).

Run: cd ~/workspace/nl-quant && python3 tests/test_portfolio.py
Plain asserts, no pytest dependency.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nlquant.portfolio import equal_weight_buyhold, portfolio_backtest  # noqa: E402


def make_prices(series_dict, start="2020-01-01"):
    n = len(next(iter(series_dict.values())))
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame(series_dict, index=idx, dtype=float)


def test_constant_weight_equals_equal_weight_buyhold():
    # Decide 50/50 on day0 only (NaN afterwards = drift). After the one
    # entry cost, equity must equal equal-weight buy & hold exactly:
    # daily-rebalancing to 50/50 would give a different number.
    prices = make_prices({"A": [100, 110, 99, 108.9, 120],
                          "B": [100, 90, 99, 89.1, 80]})
    w = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    w.iloc[0] = [0.5, 0.5]
    m = portfolio_backtest(prices, w, start="2020-01-01", benchmark="A",
                           cost_rate=0.0, cash_rate=0.0)["metrics"]
    # Held from day1: A 120/100=1.2, B 80/100=0.8 -> mean 1.0 -> 0%.
    # Day0 eval return is 0 (still cash, cash_rate=0).
    assert abs(m["total_return"] - 0.0) < 1e-9, m
    ew = equal_weight_buyhold(prices, ["A", "B"], "2020-01-02")
    assert abs(ew - 0.0) < 1e-9, ew
    # Entry cost: turnover = |0.5-0|+|0.5-0| = 1 -> charged 1x rate once.
    m2 = portfolio_backtest(prices, w, start="2020-01-01", benchmark="A",
                            cost_rate=0.001, cash_rate=0.0)["metrics"]
    # day1 gross = .5*.10 + .5*(-.10) = 0, minus 0.001 cost; then drift.
    assert m2["rebalance_count"] == 1 and abs(m2["total_turnover"] - 1.0) < 1e-9
    assert m2["total_return"] < m["total_return"]
    print("PASS constant weights (drift) = equal-weight buy&hold; entry turnover 1")


def test_all_cash_earns_cash_interest():
    prices = make_prices({"A": [100.0] * 253, "B": [50.0] * 253})
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    m = portfolio_backtest(prices, w, start=str(prices.index[0].date()),
                           benchmark="A")["metrics"]
    # 253 eval days of daily cash accrual at 2%/252-compounded.
    expected = 1.02 ** (253 / 252) - 1
    assert abs(m["total_return"] - expected) < 1e-6, (m, expected)
    assert abs(m["sharpe"]) < 1e-9, m  # excess over cash = 0
    assert m["trade_count"] is None and m["win_rate"] is None
    print("PASS all-cash earns 2%/yr, Sharpe 0, trade/win None")


def test_no_lookahead_and_switch_cost():
    # A jumps +50% on day1, flat after; B flat. Signal decided day1
    # (after seeing the jump) must not earn day1. Switch A->B later
    # costs 2x rate (sell A + buy B); entry from cash costs 1x.
    prices = make_prices({"A": [100, 150, 150, 150, 150],
                          "B": [100, 100, 100, 100, 100]})
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    w.iloc[1] = [1.0, 0.0]   # decided day1 -> held day2
    w.iloc[2] = [1.0, 0.0]
    w.iloc[3] = [0.0, 1.0]   # decided day3 -> held day4 (switch)
    w.iloc[4] = [0.0, 1.0]
    res = portfolio_backtest(prices, w, start="2020-01-01", benchmark="A",
                             cost_rate=0.001, cash_rate=0.0)
    r = res["curve"]["strategy_return"]
    # day0: cash 0; day1: held cash (decision day0) 0 -> jump not earned
    assert r.iloc[0] == 0.0 and r.iloc[1] == 0.0, r
    # day2: entry turnover 1 -> -0.001; day3: hold A flat 0;
    # day4: switch turnover 2 -> -0.002
    assert abs(r.iloc[2] - (-0.001)) < 1e-12, r
    assert abs(r.iloc[3] - 0.0) < 1e-12, r
    assert abs(r.iloc[4] - (-0.002)) < 1e-12, r
    assert abs(res["metrics"]["benchmark_return"] - 0.5) < 1e-9
    print("PASS no lookahead; entry 1x cost, A->B switch 2x cost")


def test_monthly_drift_vs_daily_rebalance():
    # Same target 50/50: deciding only on day0 (drift) vs deciding
    # every day (daily rebalance, extra turnover after drift) differ,
    # and daily re-deciding charges turnover on the drift gap.
    rng = np.random.default_rng(5)
    pa = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, 120))
    pb = 100 * np.cumprod(1 + rng.normal(0.0, 0.01, 120))
    prices = make_prices({"A": pa, "B": pb})
    w_drift = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    w_drift.iloc[0] = [0.5, 0.5]
    w_daily = pd.DataFrame(0.5, index=prices.index, columns=prices.columns)
    md = portfolio_backtest(prices, w_drift, start="2020-01-01",
                            benchmark="A", cost_rate=0.0002)["metrics"]
    my = portfolio_backtest(prices, w_daily, start="2020-01-01",
                            benchmark="A", cost_rate=0.0002)["metrics"]
    assert md["rebalance_count"] == 1, md
    assert my["rebalance_count"] > 50 and my["total_turnover"] > md["total_turnover"]
    print("PASS monthly drift (1 rebalance) vs daily rebalance turnover")


def test_half_cash_interest():
    prices = make_prices({"A": [100.0] * 253})
    w = pd.DataFrame(0.5, index=prices.index, columns=prices.columns)
    m = portfolio_backtest(prices, w, start=str(prices.index[0].date()),
                           benchmark="A", cost_rate=0.0)["metrics"]
    # Day0 still all cash; days1..252 half cash. Approx: compare bounds.
    full = 1.02 ** (253 / 252) - 1
    assert 0.4 * full < m["total_return"] < 0.6 * full, m
    print("PASS half position earns roughly half cash interest")


if __name__ == "__main__":
    test_constant_weight_equals_equal_weight_buyhold()
    test_all_cash_earns_cash_interest()
    test_no_lookahead_and_switch_cost()
    test_monthly_drift_vs_daily_rebalance()
    test_half_cash_interest()
    print("ALL PORTFOLIO TESTS PASSED")
