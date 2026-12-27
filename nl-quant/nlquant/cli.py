"""CLI: python -m nlquant {data,backtest} ..."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from . import data as data_mod
from .engine import backtest

ROOT = Path(__file__).resolve().parent.parent
WARMUP_DAYS = 400  # extra history so indicators are warm at `start`


def _load_strategy(path: str):
    spec = importlib.util.spec_from_file_location("strategy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "generate_positions"):
        raise SystemExit(f"{path} must define generate_positions(df)")
    return mod


def cmd_data(args) -> int:
    symbol = data_mod.normalize_symbol(args.symbol)
    df = data_mod.fetch(symbol, args.start, args.end, refresh=args.refresh)
    print(f"{symbol}: {len(df)} rows, "
          f"{df.index.min().date()} .. {df.index.max().date()}")
    print(df.tail(5).to_string())
    print(f"cache: data/{symbol}.csv")
    return 0


def cmd_backtest(args) -> int:
    symbol = data_mod.normalize_symbol(args.symbol)
    fetch_start = (pd.Timestamp(args.start) - pd.Timedelta(days=WARMUP_DAYS)).date()
    df = data_mod.fetch(symbol, str(fetch_start), args.end,
                        refresh=args.refresh)
    if df.empty:
        raise SystemExit("no data returned")
    strategy = _load_strategy(args.strategy)
    positions = strategy.generate_positions(df)
    result = backtest(df, positions, start=args.start,
                      commission=args.commission, slippage=args.slippage,
                      initial=args.initial)
    m = result["metrics"]

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    stem = f"{symbol}_{Path(args.strategy).stem}_{args.start}_{args.end}"
    curve_path = runs / f"{stem}_equity.csv"
    result["curve"].to_csv(curve_path, index_label="date", date_format="%Y-%m-%d")
    (runs / f"{stem}_summary.json").write_text(
        json.dumps(m, indent=2, ensure_ascii=False))
    chart_path = _chart(result["curve"], runs / f"{stem}.png",
                        f"{symbol} {Path(args.strategy).stem}")

    pct = lambda x: f"{x * 100:.2f}%" if x is not None else "n/a"  # noqa: E731
    print(f"== {symbol} | {args.strategy} | {m['start']} .. {m['end']} "
          f"({m['trading_days']} trading days) ==")
    print(f"final equity      {m['final_equity']:,.2f}  (initial {m['initial']:,.0f})")
    print(f"total return      {pct(m['total_return'])}")
    print(f"CAGR              {pct(m['cagr'])}")
    print(f"max drawdown      {pct(m['max_drawdown'])}")
    print(f"Sharpe (ann.)     {m['sharpe']}")
    print(f"trades            {m['trade_count']}  win rate {pct(m['win_rate'])}")
    print(f"buy & hold        {pct(m['benchmark_return'])}")
    print(f"costs             commission {m['commission']} + slippage {m['slippage']} per unit turnover")
    print(f"curve: {curve_path.relative_to(ROOT)}")
    if chart_path:
        print(f"chart: {chart_path.relative_to(ROOT)}")
    return 0


def _chart(curve: pd.DataFrame, path: Path, title: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(curve.index, curve["equity"], label="strategy")
    ax1.plot(curve.index, curve["benchmark_equity"], label="buy & hold", alpha=0.7)
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.fill_between(curve.index, curve["drawdown"] * 100, 0, color="red", alpha=0.4)
    ax2.set_ylabel("drawdown %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="nlquant",
                                description="Natural-language quant backtesting (US stocks + A-shares)")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="fetch/inspect daily data for a symbol")
    d.add_argument("--symbol", required=True,
                   help="US ticker (SPY) or A-share code (600519 / 000001.SZ)")
    d.add_argument("--start", default="2020-01-01")
    d.add_argument("--end", default="2025-12-31")
    d.add_argument("--refresh", action="store_true", help="ignore cache")
    d.set_defaults(fn=cmd_data)

    b = sub.add_parser("backtest", help="backtest a strategy file")
    b.add_argument("--symbol", required=True,
                   help="US ticker (SPY) or A-share code (600519 / 000001.SZ)")
    b.add_argument("--strategy", required=True, help="path to strategy .py")
    b.add_argument("--start", default="2020-01-01")
    b.add_argument("--end", default="2025-12-31")
    b.add_argument("--commission", type=float, default=0.0005)
    b.add_argument("--slippage", type=float, default=0.0005)
    b.add_argument("--initial", type=float, default=100_000.0)
    b.add_argument("--refresh", action="store_true", help="ignore data cache")
    b.set_defaults(fn=cmd_backtest)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
