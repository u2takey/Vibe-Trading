"""Data layer: real US + A-share daily OHLCV with disk cache.

Primary source: Yahoo Finance chart API (query1.finance.yahoo.com),
which returns raw OHLCV plus adjclose (split+dividend adjusted).
Returns in the engine are computed on adj_close when present.
Yahoo serves A-shares as 600519.SS (Shanghai) / 000001.SZ (Shenzhen),
CNY, adjusted; Beijing (.BJ) symbols return 404 there (checked
2026-12-27), so BSE codes are mapped but will fail to fetch.

Fallback (US symbols only): Stooq CSV. As of 2026-12-27 Stooq serves
a JavaScript browser-verification page to non-browser clients from
this machine, so the fallback currently fails there; it is kept for
other networks.

Cache: data/{SYMBOL}.csv holds every row ever fetched for the symbol
(A-shares keep their suffix, e.g. data/600519.SS.csv, so markets
never collide). A request fully covered by the cache does not hit
the network.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "Chrome/120 Safari/537.36")
COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


_A_SHARE_SUFFIXED = re.compile(r"^\d{6}\.(SS|SZ|BJ)$")


def normalize_symbol(symbol: str) -> str:
    """Canonical Yahoo symbol.

    A-share 6-digit codes map by prefix: 60/68/90 -> .SS (Shanghai),
    00/30/20 -> .SZ (Shenzhen), 92/4xxxxx/8xxxxx -> .BJ (Beijing,
    mapped for completeness; Yahoo has no .BJ data). Already-suffixed
    A-share codes pass through. Anything else is treated as a US
    ticker and upper-cased unchanged.
    """
    s = symbol.strip().upper()
    if _A_SHARE_SUFFIXED.match(s):
        return s
    if re.fullmatch(r"\d{6}", s):
        if s[:2] in ("60", "68", "90"):
            return f"{s}.SS"
        if s[:2] in ("00", "30", "20"):
            return f"{s}.SZ"
        if s[:2] == "92" or s[0] in "48":
            return f"{s}.BJ"
        raise ValueError(f"unknown A-share code prefix: {symbol!r}")
    return s


def is_a_share(symbol: str) -> bool:
    return bool(_A_SHARE_SUFFIXED.match(normalize_symbol(symbol)))


def _cache_path(symbol: str) -> Path:
    return DATA_DIR / f"{normalize_symbol(symbol)}.csv"


def _load_cache(symbol: str) -> pd.DataFrame | None:
    p = _cache_path(symbol)
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["date"], index_col="date")
    return df.sort_index()


def _save_cache(symbol: str, df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    out = df.copy()
    out.index.name = "date"
    out.to_csv(_cache_path(symbol), date_format="%Y-%m-%d")


def _fetch_yahoo(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}"
    params = {
        "period1": int(start.timestamp()),
        # +1 day so `end` itself is included
        "period2": int((end + pd.Timedelta(days=1)).timestamp()),
        "interval": "1d",
        "events": "div,splits",
    }
    r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    result = r.json()["chart"]["result"]
    if not result:
        raise RuntimeError(f"Yahoo returned no data for {symbol}")
    node = result[0]
    quote = node["indicators"]["quote"][0]
    adj = node["indicators"].get("adjclose", [{}])[0].get("adjclose")
    # Bar timestamps are exchange-local market open; convert in the
    # exchange's own timezone or A-share dates shift back a day.
    tz = node.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(node["timestamp"], unit="s", utc=True).tz_convert(
        tz).normalize().tz_localize(None)
    df = pd.DataFrame({
        "open": quote["open"], "high": quote["high"], "low": quote["low"],
        "close": quote["close"],
        "adj_close": adj if adj is not None else quote["close"],
        "volume": quote["volume"],
    }, index=idx)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["close"])


def _fetch_stooq(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={symbol.lower()}.us&i=d"
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    if "Date,Open" not in r.text[:200]:
        raise RuntimeError("Stooq returned a browser-verification page, not CSV")
    df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date")
    df.columns = [c.lower() for c in df.columns]
    df["adj_close"] = df["close"]  # Stooq daily CSV is split-adjusted only
    return df.loc[start:end, COLUMNS].sort_index()


def fetch(symbol: str, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Daily OHLCV for [start, end] inclusive, cached under data/.

    `symbol` may be a US ticker (SPY), a 6-digit A-share code
    (600519, 000001), or a suffixed A-share code (600519.SS).
    """
    symbol = normalize_symbol(symbol)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    cache = None if refresh else _load_cache(symbol)
    if cache is not None and len(cache) and cache.index.min() <= start_ts \
            and cache.index.max() >= min(end_ts, pd.Timestamp.today().normalize()
                                          - pd.Timedelta(days=4)):
        return cache.loc[start_ts:end_ts].copy()

    errors = []
    fresh = None
    sources = [("yahoo", _fetch_yahoo)]
    if not is_a_share(symbol):  # Stooq fallback covers US symbols only
        sources.append(("stooq", _fetch_stooq))
    for name, fn in sources:
        try:
            fresh = fn(symbol, start_ts, end_ts)
            if len(fresh):
                break
            errors.append(f"{name}: empty result")
        except Exception as e:  # noqa: BLE001 - report all source failures
            errors.append(f"{name}: {type(e).__name__}: {e}")
    if fresh is None or not len(fresh):
        raise RuntimeError(f"All data sources failed for {symbol}: " + "; ".join(errors))

    if cache is not None and len(cache):
        merged = pd.concat([cache, fresh])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = fresh
    _save_cache(symbol, merged)
    return merged.loc[start_ts:end_ts].copy()
