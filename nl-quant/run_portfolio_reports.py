#!/usr/bin/env python3
"""Run the 10 Chinese-blogger portfolio strategies (2026-12-27 batch):
6 US + 4 A-share. Writes runs/<prefix>_equity.csv + _summary.json for
main and adverse windows, prints a results table, dumps /tmp JSON."""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "strategies"))
from nlquant.portfolio import (  # noqa: E402
    equal_weight_buyhold, load_prices, portfolio_backtest)

ROOT = Path(__file__).resolve().parent

# slug, strategy file, market, main start, adverse (start, end, label)
CONFIGS = [
    ("erba-rotation-spy-iwm-2010-2025", "erba_rotation_us", "美股",
     "2010-01-01", ("2000-07-01", "2010-12-31", "2000–2010（IWM 2000-05 上市，逆风自 2000-07 起）")),
    ("qixing-sector-rotation-us-2010-2025", "qixing_sector_rotation_us", "美股",
     "2010-01-01", ("2000-01-01", "2010-12-31", "2000–2010")),
    ("etf-momentum-top3-cross-asset-2010-2025", "etf_momentum_top3", "美股",
     "2010-01-01", ("2005-03-01", "2010-12-31", "2005–2010（GLD 2004-11 上市，池齐备后起）")),
    ("all-weather-us-2010-2025", "all_weather_us", "美股",
     "2010-01-01", ("2006-03-01", "2010-12-31", "2006–2010（DBC 2006-02 上市，组合齐备后起，含金融危机）")),
    ("stock-bond-rotation-us-2010-2025", "stock_bond_rotation_us", "美股",
     "2010-01-01", ("2002-11-01", "2010-12-31", "2002–2010（TLT 2002-07 上市 + 60 日预热后起）")),
    ("xing-smallcap-proxy-iwm-2010-2025", "xing_smallcap_proxy", "美股",
     "2010-01-01", ("2001-04-01", "2010-12-31", "2001–2010（IWM 上市 + 200 日均线预热后起）")),
    ("erba-rotation-a-share-2015-2025", "erba_rotation_a", "A股",
     "2015-01-01", ("2015-01-01", "2016-12-31", "2015–2016 股灾及熔断段（主区间子集，非独立样本）")),
    ("a-share-broad-momentum-2015-2025", "a_share_broad_momentum", "A股",
     "2015-01-01", ("2015-01-01", "2016-12-31", "2015–2016 股灾及熔断段（主区间子集，非独立样本）")),
    ("all-weather-china-etf-2015-2025", "all_weather_china", "A股",
     "2015-01-01", ("2015-01-01", "2016-12-31", "2015–2016 股灾及熔断段（主区间子集，非独立样本）")),
    ("stock-bond-rotation-a-share-2015-2025", "stock_bond_rotation_a", "A股",
     "2015-01-01", ("2015-01-01", "2016-12-31", "2015–2016 股灾及熔断段（主区间子集，非独立样本）")),
]


def load_strategy(stem):
    spec = importlib.util.spec_from_file_location(
        stem, ROOT / "strategies" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_one(mod, prices, weights, start, end, cost_rate):
    return portfolio_backtest(prices, weights, start=start, end=end,
                              benchmark=mod.BENCHMARK, cost_rate=cost_rate)


def main():
    out = {}
    for slug, stem, market, main_start, adverse in CONFIGS:
        mod = load_strategy(stem)
        symbols = list(dict.fromkeys(mod.SYMBOLS + [mod.BENCHMARK]))
        prices = load_prices(symbols)
        weights = mod.generate_weights(prices)
        cost = 0.0008 if market == "A股" else 0.0002

        res = run_one(mod, prices, weights, main_start, "2025-12-31", cost)
        prefix = f"{mod.BENCHMARK}_{stem}_{main_start}_2025-12-31"
        res["curve"].to_csv(ROOT / "runs" / f"{prefix}_equity.csv",
                            index_label="date", date_format="%Y-%m-%d")
        (ROOT / "runs" / f"{prefix}_summary.json").write_text(
            json.dumps(res["metrics"], indent=2, ensure_ascii=False))

        adv = run_one(mod, prices, weights, adverse[0], adverse[1], cost)
        adv_prefix = f"{mod.BENCHMARK}_{stem}_{adverse[0]}_{adverse[1]}"
        adv["curve"].to_csv(ROOT / "runs" / f"{adv_prefix}_equity.csv",
                            index_label="date", date_format="%Y-%m-%d")
        (ROOT / "runs" / f"{adv_prefix}_summary.json").write_text(
            json.dumps(adv["metrics"], indent=2, ensure_ascii=False))

        # Supplementary: equal-weight buy&hold of pool symbols that have
        # data at main start (512100 excluded pre-listing, noted).
        avail = [s for s in mod.SYMBOLS
                 if prices[s].loc[:main_start].notna().any()
                 and prices[s].asof(prices.index[prices.index >= main_start][0]) == prices[s].asof(prices.index[prices.index >= main_start][0])]
        ew = equal_weight_buyhold(prices, avail, main_start, "2025-12-31")

        curve = res["curve"]
        yearly = {}
        for year, grp in curve.groupby(curve.index.year):
            prev = curve.loc[curve.index < grp.index[0]]
            base_s = prev["equity"].iloc[-1] if len(prev) else 100_000.0
            base_b = prev["benchmark_equity"].iloc[-1] if len(prev) else 100_000.0
            yearly[int(year)] = [round(float(grp["equity"].iloc[-1] / base_s - 1) * 100, 2),
                                 round(float(grp["benchmark_equity"].iloc[-1] / base_b - 1) * 100, 2)]
        out[slug] = {"stem": stem, "market": market, "prefix": prefix,
                     "symbols": mod.SYMBOLS, "benchmark": mod.BENCHMARK,
                     "metrics": res["metrics"], "adverse_label": adverse[2],
                     "adverse": adv["metrics"], "ew_buyhold": round(ew, 6),
                     "ew_symbols": avail, "yearly": yearly}
        m, a = res["metrics"], adv["metrics"]
        print(f"{slug:<42} {m['start']}~{m['end']} strat {m['total_return']*100:+.2f}% "
              f"bench {m['benchmark_return']*100:+.2f}% DD {m['max_drawdown']*100:.2f}% "
              f"Sharpe {m['sharpe']:.2f}/{m['benchmark_sharpe']:.2f} "
              f"rebal {m['rebalance_count']} turn {m['total_turnover']:.1f} "
              f"exp {m['avg_exposure']:.2f} EW {ew*100:+.2f}% | "
              f"adv {a['total_return']*100:+.2f}% vs {a['benchmark_return']*100:+.2f}% "
              f"DD {a['max_drawdown']*100:.2f}% Sharpe {a['sharpe']:.2f}/{a['benchmark_sharpe']:.2f}")
    Path("/tmp/portfolio_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote /tmp/portfolio_results.json")


if __name__ == "__main__":
    main()
