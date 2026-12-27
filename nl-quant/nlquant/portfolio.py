"""Multi-asset portfolio backtest engine (strategy layer, 2026-12-27).

Same口径 as nlquant.engine (single-asset), extended to weight vectors:

- Timing / no lookahead: target weights decided at day t's close take
  effect on day t+1 and earn day t+1's return. A weights row of all-NaN
  means "no rebalance decision that day" (holdings drift); a row with
  values (zeros included) is a rebalance decision. Daily strategies
  emit a row every day; monthly strategies emit only on month-end
  signal days, so holdings drift between rebalances like real shares.
- Costs: charged on sum(|delta asset weights|) * cost_rate, where the
  delta is versus drifted pre-trade weights. The cash leg is excluded,
  matching the single-asset engine: cash->full position costs 1x rate,
  full switch A->B costs 2x rate (sell A + buy B), exit to cash 1x.
  Standard tiers: US 0.02% / A-share 0.08% per unit (see cli.cost_tier).
- Idle cash (1 - sum(weights), long-only) earns cash_rate/year accrued
  daily; Sharpe is excess over the daily cash rate (Rf = cash_rate),
  for strategy and benchmark alike.
- Benchmark: single symbol buy & hold (adj_close), same eval window;
  the first eval day earns the return versus the prior close, exactly
  like nlquant.engine.
- trade_count / win_rate are None for portfolios: rotation switches do
  not define round trips. rebalance_count / total_turnover are reported
  instead; do not fabricate a win rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_prices(symbols, root=None):
    """Adj-close price frame from the data/ cache (fetch if missing)."""
    from pathlib import Path

    from . import data as data_mod

    root = Path(root) if root else Path(__file__).resolve().parent.parent
    cols = {}
    for sym in symbols:
        sym = data_mod.normalize_symbol(sym)
        cache = root / "data" / f"{sym}.csv"
        if cache.exists():
            df = pd.read_csv(cache, parse_dates=["date"], index_col="date")
        else:
            df = data_mod.fetch(sym, "1998-01-01", "2025-12-31")
        cols[sym] = df["adj_close"] if "adj_close" in df else df["close"]
    prices = pd.DataFrame(cols).sort_index()
    return prices


def portfolio_backtest(prices: pd.DataFrame, weights: pd.DataFrame,
                       start: str, end: str = "2025-12-31",
                       benchmark: str | None = None,
                       cost_rate: float = 0.0002,
                       initial: float = 100_000.0,
                       periods_per_year: int = 252,
                       cash_rate: float = 0.02) -> dict:
    """prices: adj_close per symbol (NaN before listing).
    weights: target weights decided at each day's close; all-NaN row =
    no decision (drift). Rows must sum to <= 1 (long-only)."""
    prices = prices.sort_index()
    weights = weights.reindex(index=prices.index, columns=prices.columns)
    # Forward-fill prices for return calc (suspension = 0 return that
    # day); pre-listing stays NaN and must carry zero weight.
    filled = prices.ffill()
    rets = filled.pct_change().fillna(0.0).to_numpy(dtype=float)
    W = weights.to_numpy(dtype=float)
    decide = ~np.isnan(W).all(axis=1)
    W = np.nan_to_num(W)
    if (W.sum(axis=1) > 1.0 + 1e-9).any() or (W < -1e-9).any():
        raise ValueError("weights must be long-only and sum to <= 1")

    n, k = rets.shape
    daily_cash = (1.0 + cash_rate) ** (1.0 / periods_per_year) - 1.0
    held = np.zeros(k)          # drifted asset weights at prior close
    cash_w = 1.0
    strat_ret = np.zeros(n)
    exposure = np.zeros(n)
    turnover_day = np.zeros(n)
    rebalance_day = np.zeros(n, dtype=bool)
    for i in range(n):
        if i > 0 and decide[i - 1]:
            target = W[i - 1]
            turn = float(np.abs(target - held).sum())
            turnover_day[i] = turn
            rebalance_day[i] = turn > 1e-9
            held = target.copy()
            cash_w = 1.0 - held.sum()
        else:
            turn = 0.0
        gross = float(held @ rets[i]) + cash_w * daily_cash
        strat_ret[i] = gross - turn * cost_rate
        exposure[i] = held.sum()
        # Drift holdings to today's close for tomorrow's turnover calc.
        denom = 1.0 + gross
        if denom != 0:
            held = held * (1.0 + rets[i]) / denom
            cash_w = cash_w * (1.0 + daily_cash) / denom

    bench_sym = benchmark or prices.columns[0]
    bench_ret_all = (filled[bench_sym].pct_change().fillna(0.0)
                     .to_numpy(dtype=float))

    mask = ((prices.index >= pd.Timestamp(start))
            & (prices.index <= pd.Timestamp(end)))
    idx = prices.index[mask]
    if len(idx) == 0:
        raise ValueError(f"empty eval window {start}..{end}")
    r = pd.Series(strat_ret[mask], index=idx)
    bench_ret = pd.Series(bench_ret_all[mask], index=idx)
    equity = initial * (1 + r).cumprod()
    bench_equity = initial * (1 + bench_ret).cumprod()
    drawdown = equity / equity.cummax() - 1
    bench_dd = bench_equity / bench_equity.cummax() - 1

    years = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    total = equity.iloc[-1] / initial - 1
    bench_total = bench_equity.iloc[-1] / initial - 1

    def sharpe(rr):
        sd = rr.std()
        return float((rr - daily_cash).mean() / sd
                     * np.sqrt(periods_per_year)) if sd > 0 else 0.0

    exp_eval = exposure[mask]
    metrics = {
        "start": str(idx[0].date()),
        "end": str(idx[-1].date()),
        "trading_days": int(len(idx)),
        "initial": initial,
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_return": round(float(total), 6),
        "cagr": round(float((1 + total) ** (1 / years) - 1), 6),
        "max_drawdown": round(float(drawdown.min()), 6),
        "sharpe": round(sharpe(r), 4),
        "trade_count": None,
        "win_rate": None,
        "rebalance_count": int(rebalance_day[mask].sum()),
        "total_turnover": round(float(turnover_day[mask].sum()), 4),
        "benchmark": bench_sym,
        "benchmark_return": round(float(bench_total), 6),
        "benchmark_cagr": round(float((1 + bench_total) ** (1 / years) - 1), 6),
        "benchmark_max_drawdown": round(float(bench_dd.min()), 6),
        "benchmark_sharpe": round(sharpe(bench_ret), 4),
        "commission": cost_rate / 2,
        "slippage": cost_rate / 2,
        "cash_rate": cash_rate,
        "avg_exposure": round(float(exp_eval.mean()), 4),
        "days_in_market_pct": round(float((exp_eval > 1e-9).mean()), 4),
    }
    curve = pd.DataFrame({
        "close": filled[bench_sym][mask],
        "adj_close": filled[bench_sym][mask],
        "position": exp_eval,
        "strategy_return": r,
        "equity": equity,
        "benchmark_equity": bench_equity,
        "drawdown": drawdown,
    }, index=idx)
    return {"metrics": metrics, "curve": curve}


def equal_weight_buyhold(prices: pd.DataFrame, symbols, start: str,
                         end: str = "2025-12-31") -> float:
    """Supplementary reference: equal initial weights, buy & hold (drift),
    no costs. Return over the eval window (first day vs prior close)."""
    sub = prices[symbols].ffill()
    mask = (sub.index >= pd.Timestamp(start)) & (sub.index <= pd.Timestamp(end))
    eval_idx = sub.index[mask]
    pos = sub.index.get_loc(eval_idx[0])
    base = sub.iloc[pos - 1] if pos > 0 else sub.iloc[pos]
    ratios = sub.loc[eval_idx[-1]] / base
    return float(ratios.mean() - 1)
