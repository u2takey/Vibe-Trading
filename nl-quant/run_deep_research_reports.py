#!/usr/bin/env python3
"""Run 11 deep-research strategies (2026-12-27 batch2): 7 US + 4 A-share."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "strategies"))
from nlquant.portfolio import equal_weight_buyhold, load_prices, portfolio_backtest
from nlquant import data as data_mod
ROOT = Path(__file__).resolve().parent
CONFIGS = [
 ("dual-momentum-gem-2010-2025","dual_momentum_gem","美股","2010-01-01",("2008-01-01","2010-12-31","2008–2010 金融危机段（BIL 2007上市后）")),
 ("faber-gtaa5-2010-2025","faber_gtaa5","美股","2010-01-01",("2007-08-01","2010-12-31","2007–2010（GSG 2006上市+10月预热后，含金融危机）")),
 ("keller-daa-g12-2010-2025","keller_daa_g12","美股","2010-01-01",("2008-06-01","2010-12-31","2008–2010（BND/HYG 2007上市+12月预热后）")),
 ("factor-momentum-etf-2014-2025","factor_momentum_etf","美股","2014-01-01",("2022-01-01","2022-12-31","2022 因子杀跌年（主区间子集，非独立样本）")),
 ("permanent-portfolio-2010-2025","permanent_portfolio","美股","2010-01-01",("2005-01-01","2010-12-31","2005–2010（GLD 2004上市后，含金融危机）")),
 ("turn-of-month-spy-2010-2025","turn_of_month_spy","美股","2010-01-01",("2000-01-01","2010-12-31","2000–2010")),
 ("yield-curve-timing-spy-2010-2025","yield_curve_timing","美股","2010-01-01",("2000-01-01","2010-12-31","2000–2010")),
 ("overnight-spy-2010-2025","overnight_spy","美股","2010-01-01",("2000-01-01","2010-12-31","2000–2010")),
 ("a-share-sector-momentum-2018-2025","a_share_sector_momentum","A股","2018-01-01",("2022-01-01","2022-12-31","2022 熊市年（主区间子集）")),
 ("a-share-risk-parity-2015-2025","a_share_risk_parity","A股","2015-01-01",("2015-01-01","2016-12-31","2015–2016 股灾段（主区间子集）")),
 ("dividend-lowvol-rotation-2019-2025","dividend_lowvol_rotation","A股","2019-07-01",("2022-01-01","2022-12-31","2022 熊市年（主区间子集）")),
 ("a-share-tri-asset-momentum-2015-2025","a_share_tri_asset_momentum","A股","2015-01-01",("2015-01-01","2016-12-31","2015–2016 股灾段（主区间子集）")),
]
def load_strategy(stem):
    spec=importlib.util.spec_from_file_location(stem, ROOT/"strategies"/f"{stem}.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def overnight_run(start,end):
    df=pd.read_csv(ROOT/"data"/"SPY.csv",parse_dates=["date"],index_col="date").sort_index()
    # overnight return earned on day t = open_t/close_{t-1}-1, adjusted approx:
    # scale raw overnight by adj factor ratio to include dividends approx
    raw_on=df["open"]/df["close"].shift(1)-1
    adj_ret=df["adj_close"].pct_change()
    intra=df["close"]/df["open"]-1
    # dividend adjustment: adj total = (1+on_adj)(1+intra_adj); assume intra unadjusted
    on_adj=(1+adj_ret)/(1+intra)-1
    daily_cash=(1.02)**(1/252)-1
    cost=0.0004  # buy+sell each 0.02% standard US tier
    strat=on_adj - cost + daily_cash*0  # cash intraday ~half day, ignored, disclosed
    mask=(df.index>=start)&(df.index<=end)
    r=strat[mask].fillna(0); bench=adj_ret[mask].fillna(0)
    eq=100000*(1+r).cumprod(); beq=100000*(1+bench).cumprod()
    dd=eq/eq.cummax()-1; bdd=beq/beq.cummax()-1
    years=max((r.index[-1]-r.index[0]).days/365.25,1e-9)
    def sh(x): return float((x-daily_cash).mean()/x.std()*np.sqrt(252)) if x.std()>0 else 0
    gross=(on_adj[mask].fillna(0))
    metrics={"start":str(r.index[0].date()),"end":str(r.index[-1].date()),"trading_days":int(len(r)),
      "initial":100000,"final_equity":round(float(eq.iloc[-1]),2),
      "total_return":round(float(eq.iloc[-1]/100000-1),6),
      "gross_total_return":round(float((1+gross).prod()-1),6),
      "cagr":round(float((eq.iloc[-1]/100000)**(1/years)-1),6),
      "max_drawdown":round(float(dd.min()),6),"sharpe":round(sh(r),4),
      "trade_count":int(len(r)),"win_rate":round(float((r>0).mean()),4),
      "benchmark":"SPY","benchmark_return":round(float(beq.iloc[-1]/100000-1),6),
      "benchmark_cagr":round(float((beq.iloc[-1]/100000)**(1/years)-1),6),
      "benchmark_max_drawdown":round(float(bdd.min()),6),"benchmark_sharpe":round(sh(bench),4),
      "commission":0.0002,"slippage":0.0002,"cash_rate":0.02,
      "avg_exposure":0.5,"days_in_market_pct":1.0}
    curve=pd.DataFrame({"close":df["close"][mask],"adj_close":df["adj_close"][mask],
      "position":1.0,"strategy_return":r,"equity":eq,"benchmark_equity":beq,"drawdown":dd},index=r.index)
    return {"metrics":metrics,"curve":curve}

def main():
    out={}
    for slug,stem,market,start,adverse in CONFIGS:
        mod=load_strategy(stem); cost=0.0008 if market=="A股" else 0.0002
        if stem=="overnight_spy":
            res=overnight_run(start,"2025-12-31"); adv=overnight_run(adverse[0],adverse[1])
            symbols=["SPY"]; bench="SPY"; ew=res["metrics"]["benchmark_return"]
        else:
            symbols=list(dict.fromkeys(mod.SYMBOLS+[mod.BENCHMARK]))
            prices=load_prices(symbols)
            if stem=="yield_curve_timing":
                for nm,sym in [("TNX","^TNX"),("IRX","^IRX")]:
                    y=pd.read_csv(ROOT/"data"/f"{sym}.csv",parse_dates=["date"],index_col="date")
                    prices[nm]=y["close"].reindex(prices.index).ffill()
            weights=mod.generate_weights(prices)
            res=portfolio_backtest(prices,weights,start=start,end="2025-12-31",benchmark=mod.BENCHMARK,cost_rate=cost)
            adv=portfolio_backtest(prices,weights,start=adverse[0],end=adverse[1],benchmark=mod.BENCHMARK,cost_rate=cost)
            bench=mod.BENCHMARK
            avail=[s for s in mod.SYMBOLS if prices[s].loc[:start].notna().any()]
            ew=equal_weight_buyhold(prices,avail,start,"2025-12-31")
        prefix=f"{bench}_{stem}_{start}_2025-12-31"
        res["curve"].to_csv(ROOT/"runs"/f"{prefix}_equity.csv",index_label="date",date_format="%Y-%m-%d")
        (ROOT/"runs"/f"{prefix}_summary.json").write_text(json.dumps(res["metrics"],indent=2,ensure_ascii=False))
        adv_prefix=f"{bench}_{stem}_{adverse[0]}_{adverse[1]}"
        adv["curve"].to_csv(ROOT/"runs"/f"{adv_prefix}_equity.csv",index_label="date",date_format="%Y-%m-%d")
        (ROOT/"runs"/f"{adv_prefix}_summary.json").write_text(json.dumps(adv["metrics"],indent=2,ensure_ascii=False))
        curve=res["curve"]; yearly={}
        for year,grp in curve.groupby(curve.index.year):
            prev=curve.loc[curve.index<grp.index[0]]
            bs=prev["equity"].iloc[-1] if len(prev) else 100000.0
            bb=prev["benchmark_equity"].iloc[-1] if len(prev) else 100000.0
            yearly[int(year)]=[round(float(grp["equity"].iloc[-1]/bs-1)*100,2),round(float(grp["benchmark_equity"].iloc[-1]/bb-1)*100,2)]
        # recent returns from curve
        def recent(n):
            e=curve["equity"]; b=curve["benchmark_equity"]
            return [round(float(e.iloc[-1]/e.iloc[-1-n]-1)*100,2),round(float(b.iloc[-1]/b.iloc[-1-n]-1)*100,2)]
        out[slug]={"stem":stem,"market":market,"prefix":prefix,"symbols":mod.SYMBOLS,"benchmark":bench,
          "metrics":res["metrics"],"adverse_label":adverse[2],"adverse":adv["metrics"],
          "ew_buyhold":round(float(ew),6),"yearly":yearly,"recent_6m":recent(126),"recent_1y":recent(252)}
        m,a=res["metrics"],adv["metrics"]
        print(f"{slug:<42} {m['start']}~{m['end']} strat {m['total_return']*100:+.2f}% bench {m['benchmark_return']*100:+.2f}% DD {m['max_drawdown']*100:.2f}% Sharpe {m['sharpe']:.2f}/{m['benchmark_sharpe']:.2f} 1y {out[slug]['recent_1y']} | adv {a['total_return']*100:+.2f}% vs {a['benchmark_return']*100:+.2f}% DD {a['max_drawdown']*100:.2f}%")
    Path("/tmp/deep_results.json").write_text(json.dumps(out,ensure_ascii=False,indent=1))
    print("wrote /tmp/deep_results.json")
if __name__=="__main__": main()
