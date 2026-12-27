"""Backtest engine.

Timing convention (no lookahead): a strategy returns target position
weights decided from data up to day t's close. The engine shifts them
by one day, so a position decided at t's close earns day t+1's return.

Returns are computed on adj_close (split+dividend adjusted) when the
data provides it, else on close. Costs: (commission + slippage) is
charged on the absolute change in position weight each day.

Cash interest (standard口径 since 2026-12-27 audit): the idle-cash
fraction (1 - |position|) earns cash_rate per year, accrued daily at
(1+cash_rate)**(1/periods_per_year)-1. A full short position holds no
idle cash in this model (margin collateral interest assumed to offset
borrow cost; disclosed in reports). Sharpe is computed on excess
return over the daily cash rate (Rf = cash_rate), for strategy and
benchmark alike, so cash interest does not flatter the ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def backtest(df: pd.DataFrame, positions: pd.Series, start: str,
             commission: float = 0.0001, slippage: float = 0.0001,
             initial: float = 100_000.0,
             periods_per_year: int = 252,
             cash_rate: float = 0.02) -> dict:
    """periods_per_year: 252 for equities, 365 for 7-day crypto markets
    (Sharpe annualization and cash accrual; CAGR uses calendar years).
    Default costs = US tier 0.02% total per unit turnover; CLI picks the
    tier by symbol (US 0.02% / A-share 0.08% / crypto 0.10%)."""
    price = df["adj_close"] if "adj_close" in df else df["close"]
    ret = price.pct_change()
    pos = positions.reindex(df.index).fillna(0.0).clip(-1.0, 1.0)
    held = pos.shift(1).fillna(0.0)               # decided t, earns t+1
    turnover = held.diff().abs().fillna(held.abs())
    daily_cash = (1.0 + cash_rate) ** (1.0 / periods_per_year) - 1.0
    cash_frac = 1.0 - held.abs()
    strat_ret = (held * ret + cash_frac * daily_cash
                 - turnover * (commission + slippage))

    mask = df.index >= pd.Timestamp(start)
    r = strat_ret[mask].fillna(0.0)
    bench_ret = ret[mask].fillna(0.0)
    equity = initial * (1 + r).cumprod()
    bench_equity = initial * (1 + bench_ret).cumprod()
    drawdown = equity / equity.cummax() - 1

    years = max((r.index[-1] - r.index[0]).days / 365.25, 1e-9)
    total = equity.iloc[-1] / initial - 1
    excess = r - daily_cash
    sharpe = (excess.mean() / r.std()
              * np.sqrt(periods_per_year)) if r.std() > 0 else 0.0
    bench_total = bench_equity.iloc[-1] / initial - 1
    bench_dd = bench_equity / bench_equity.cummax() - 1
    bench_excess = bench_ret - daily_cash
    bench_sharpe = (bench_excess.mean() / bench_ret.std()
                    * np.sqrt(periods_per_year)) if bench_ret.std() > 0 else 0.0

    # Round-trip trades: contiguous stretches with held position != 0.
    held_eval = held[mask]
    in_trade = held_eval != 0
    starts = in_trade & ~in_trade.shift(1, fill_value=False)
    trade_rets = []
    seg_start = None
    for date, active in in_trade.items():
        if active and seg_start is None:
            seg_start = date
        if not active and seg_start is not None:
            trade_rets.append((1 + r.loc[seg_start:date]).prod() - 1)
            seg_start = None
    if seg_start is not None:
        trade_rets.append((1 + r.loc[seg_start:]).prod() - 1)
    wins = sum(1 for t in trade_rets if t > 0)

    metrics = {
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "trading_days": int(len(r)),
        "initial": initial,
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_return": round(float(total), 6),
        "cagr": round(float((1 + total) ** (1 / years) - 1), 6),
        "max_drawdown": round(float(drawdown.min()), 6),
        "sharpe": round(float(sharpe), 4),
        "trade_count": len(trade_rets),
        "win_rate": round(wins / len(trade_rets), 4) if trade_rets else None,
        "benchmark_return": round(float(bench_total), 6),
        "benchmark_cagr": round(float((1 + bench_total) ** (1 / years) - 1), 6),
        "benchmark_max_drawdown": round(float(bench_dd.min()), 6),
        "benchmark_sharpe": round(float(bench_sharpe), 4),
        "commission": commission,
        "slippage": slippage,
        "cash_rate": cash_rate,
        "avg_exposure": round(float(held[mask].abs().mean()), 4),
        "days_in_market_pct": round(float((held[mask] != 0).mean()), 4),
    }
    curve = pd.DataFrame({
        "close": df["close"][mask],
        "adj_close": price[mask],
        "position": held_eval,
        "strategy_return": r,
        "equity": equity,
        "benchmark_equity": bench_equity,
        "drawdown": drawdown,
    })
    return {"metrics": metrics, "curve": curve}
