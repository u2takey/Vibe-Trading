#!/usr/bin/env python3
"""Run ADR discount-arb backtests: TCEHY / NTES / XPEV (2026-12-27).

Writes runs/<ADR>_adr_discount_arb_<start>_2025-12-31_{equity.csv,
summary.json} and /tmp/adr_arb_stats.json with discount-distribution
stats, adverse-window runs and cost sensitivity.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "strategies"))
from adr_discount_arb import PAIRS, discount_series, generate_positions  # noqa
from nlquant.data import fetch  # noqa
from nlquant.engine import backtest  # noqa

ROOT = Path(__file__).resolve().parent
END = "2025-12-31"
ADVERSE = {  # ADR: (start, end, label)
    "TCEHY": ("2010-01-01", "2021-12-31", "2010–2021 结构性溢价年代"),
    "NTES": ("2021-01-01", "2022-12-31", "2021–2022 中概股大跌段"),
    "XPEV": ("2022-01-01", "2022-12-31", "2022 新能源车熊市段"),
}


def trade_stats(curve: pd.DataFrame) -> dict:
    pos = curve["position"]
    in_trade = pos != 0
    starts = in_trade & ~in_trade.shift(1, fill_value=False)
    rets, lens, seg = [], [], None
    for date, active in in_trade.items():
        if active and seg is None:
            seg = date
        if not active and seg is not None:
            seg_df = curve.loc[seg:date]
            rets.append((1 + seg_df["strategy_return"]).prod() - 1)
            lens.append(int((seg_df["position"] != 0).sum()))
            seg = None
    if seg is not None:
        seg_df = curve.loc[seg:]
        rets.append((1 + seg_df["strategy_return"]).prod() - 1)
        lens.append(int((seg_df["position"] != 0).sum()))
    return {
        "avg_holding_days": round(sum(lens) / len(lens), 1) if lens else None,
        "median_holding_days": float(pd.Series(lens).median()) if lens else None,
        "max_holding_days": max(lens) if lens else None,
        "avg_trade_return": round(float(pd.Series(rets).mean()), 6) if rets else None,
        "median_trade_return": round(float(pd.Series(rets).median()), 6) if rets else None,
        "best_trade": round(max(rets), 6) if rets else None,
        "worst_trade": round(min(rets), 6) if rets else None,
    }


def main():
    fx = fetch("HKD=X", "2010-01-01", END)["close"]
    out = {}
    for adr_sym, (hk_sym, ratio, start) in PAIRS.items():
        adr = fetch(adr_sym, start, END)
        hk = fetch(hk_sym, start, END)
        disc = discount_series(adr, hk, fx, ratio)
        positions = generate_positions(disc)
        df = adr.loc[disc.index]
        res = backtest(df, positions, start=start)
        m, curve = res["metrics"], res["curve"]
        stem = f"{adr_sym}_adr_discount_arb_{start}_{END}"
        curve_out = curve.reset_index().rename(columns={"index": "date"})
        curve_out.to_csv(ROOT / "runs" / f"{stem}_equity.csv", index=False)
        (ROOT / "runs" / f"{stem}_summary.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=1))

        d = disc["disc"]
        stats = {
            "stem": stem, "hk": hk_sym, "ratio": ratio,
            "metrics": m, **trade_stats(curve),
            "disc_mean": round(float(d.mean()), 6),
            "disc_median": round(float(d.median()), 6),
            "disc_std": round(float(d.std()), 6),
            "disc_p5": round(float(d.quantile(0.05)), 6),
            "disc_p95": round(float(d.quantile(0.95)), 6),
            "disc_min": round(float(d.min()), 6),
            "disc_min_date": str(d.idxmin().date()),
            "disc_max": round(float(d.max()), 6),
            "disc_max_date": str(d.idxmax().date()),
            "pct_below_buy": round(float((d < -0.015).mean()), 4),
            "pct_above_zero": round(float((d >= 0).mean()), 4),
            "disc_yearly_median": {
                str(y): round(float(v), 4)
                for y, v in d.groupby(d.index.year).median().items()},
            "adr_volume_median": int(adr["volume"].median()),
            "adr_volume_recent252_median": int(adr["volume"].tail(252).median()),
            "stale_gt4_days": int((disc["stale_days"] > 4).sum()),
        }
        # adverse window
        a_start, a_end, a_label = ADVERSE[adr_sym]
        sub = df.loc[:a_end]
        adv = backtest(sub, positions.loc[:a_end], start=a_start)["metrics"]
        stats["adverse"] = {"label": a_label, **adv}
        # cost sensitivity: total per-turnover 0.10% / 0.30%
        for label, half in [("cost_0.10pct", 0.0005), ("cost_0.30pct", 0.0015)]:
            s = backtest(df, positions, start=start,
                         commission=half, slippage=half)["metrics"]
            stats[label] = {"total_return": s["total_return"],
                            "sharpe": s["sharpe"]}
        out[adr_sym] = stats
        print(adr_sym, m["start"], m["end"],
              f"strat {m['total_return']*100:+.2f}% vs hold {m['benchmark_return']*100:+.2f}%",
              f"DD {m['max_drawdown']*100:.1f}/{m['benchmark_max_drawdown']*100:.1f}",
              f"Sharpe {m['sharpe']:.2f}/{m['benchmark_sharpe']:.2f}",
              f"trades {m['trade_count']} win {m['win_rate']}",
              f"inmkt {m['days_in_market_pct']*100:.1f}%",
              f"disc med {stats['disc_median']*100:+.2f}% <-1.5% {stats['pct_below_buy']*100:.1f}%",
              f"avghold {stats['avg_holding_days']}d avgtrade {stats['avg_trade_return']}")
        print("  adverse", a_label, f"{adv['total_return']*100:+.2f}% vs {adv['benchmark_return']*100:+.2f}%",
              "cost0.30%", f"{stats['cost_0.30pct']['total_return']*100:+.2f}%")
    Path("/tmp/adr_arb_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote /tmp/adr_arb_stats.json")


if __name__ == "__main__":
    main()
