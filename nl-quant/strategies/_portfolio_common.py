"""Shared helpers for multi-asset (portfolio) strategies.

Weights convention (nlquant.portfolio): a row decided at day t's close
takes effect t+1; all-NaN row = no decision that day (holdings drift).
Daily strategies emit every day; monthly ones emit only on the last
trading day of each month (signal day), holdings drift in between.
"""
import numpy as np
import pandas as pd


def momentum(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Lookback-day return per symbol (NaN until enough history)."""
    return prices / prices.shift(lookback) - 1.0


def strongest_daily(prices: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Daily: full weight on the strongest lookback momentum if > 0,
    else all cash. Symbols without history are ineligible."""
    mom = momentum(prices, lookback)
    w = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    valid = mom.notna().any(axis=1)
    best = mom.idxmax(axis=1)
    best_val = mom.max(axis=1)
    rows = np.where(valid & (best_val > 0))[0]
    col_idx = {c: i for i, c in enumerate(prices.columns)}
    arr = w.to_numpy()
    for r in rows:
        arr[r, col_idx[best.iloc[r]]] = 1.0
    return pd.DataFrame(arr, index=prices.index, columns=prices.columns)


def month_end_mask(index: pd.DatetimeIndex) -> np.ndarray:
    """True on the last trading day present in the index for each month."""
    s = pd.Series(index, index=index)
    return (s.groupby([index.year, index.month]).transform("max")
            == s).to_numpy()


def monthly_from_scores(scores: pd.DataFrame, top_n: int = 1) -> pd.DataFrame:
    """Monthly: on month-end signal days, equal-weight the top_n symbols
    with score > 0 (renormalized among those selected; none positive =
    all cash). Other days NaN (drift)."""
    w = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    mask = month_end_mask(scores.index)
    arr = w.to_numpy()
    vals = scores.to_numpy(dtype=float)
    for i in np.where(mask)[0]:
        row = vals[i]
        order = np.argsort(-np.where(np.isnan(row), -np.inf, row))
        picked = [j for j in order[:top_n]
                  if not np.isnan(row[j]) and row[j] > 0]
        arr[i, :] = 0.0
        if picked:
            for j in picked:
                arr[i, j] = 1.0 / len(picked)
    return pd.DataFrame(arr, index=scores.index, columns=scores.columns)


def monthly_fixed_weights(index, columns, weight_fn) -> pd.DataFrame:
    """Monthly fixed-weight portfolio: weight_fn(date) -> dict symbol->w
    (may vary by date for listing/proxy handling). NaN on non-signal days."""
    w = pd.DataFrame(np.nan, index=index, columns=columns)
    mask = month_end_mask(index)
    arr = w.to_numpy()
    col_idx = {c: i for i, c in enumerate(columns)}
    for i in np.where(mask)[0]:
        arr[i, :] = 0.0
        for sym, wt in weight_fn(index[i]).items():
            arr[i, col_idx[sym]] = wt
    return pd.DataFrame(arr, index=index, columns=columns)
