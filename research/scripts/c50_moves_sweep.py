#!/usr/bin/env python3
"""c50_moves_sweep.py — is 2.25 the right 'typical moves away' threshold for the live rule? A fine sweep (asked 2026-12-15).

    python research/scripts/c50_moves_sweep.py > research/data/c50_moves_sweep.txt

Runs c38_vol_scaled_distance.py's data preparation as is (same candles, same Polymarket chart prices, same v1 windows / 24h
conditions / Fed days / 0.975 price limit) and then, for every threshold k from 1.0 to 3.5: v1's distance band AND at least k
typical moves away, one trade per asset, rule and event-day at the first snapshot that qualifies, $50 a trade.
  realised   what those trades made on the ~3 months of chart prices
  expected   the same trades at the same prices, but with each trade's chance of losing taken from SEVEN YEARS of candles:
             how often a level z moves away was touched from that rule's window start (z = the trade's own moves-away)
The realised column is one short sample; the expected column is what the long record says those prices are worth.
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
here = os.path.dirname(os.path.abspath(__file__)); ns = {"__name__": "__main__", "__file__": os.path.join(here, "c38_vol_scaled_distance.py")}; argv = sys.argv; sys.argv = [argv[0]]
with contextlib.redirect_stdout(io.StringIO()): exec(compile(open(ns["__file__"]).read(), "c38", "exec"), ns)
sys.argv = argv; Q, U, D, run, a = ns["Q"], ns["U"], ns["D"], ns["run"], ns["a"]; W = {"SELL UPSIDE": (ns["wu"], (3, 7), U), "SELL DOWNSIDE": (ns["wd"], (4, 7), D)}
def curve(X):                                                   # P(touch) as a function of moves away, from the 7 years
    r = np.sort((X.exc / X.tm).values); return lambda z: 1 - np.searchsorted(r, np.asarray(z), side="left") / len(r)
KS = [round(x, 2) for x in np.arange(1.0, 3.51, 0.05)]; OUT = {}
print(f"##### c50 threshold sweep. Chart prices {Q.event_date.min()} .. {Q.event_date.max()}; 7-year odds from {U.day.min()} .. {U.day.max()}; ${a.cap:g} a trade")
for nm, (w, band, X) in W.items():
    p_of = curve(X); rows = []
    for k_ in KS:
        x = run(w & (Q.z >= k_) & (Q.pct >= band[0]) & (Q.pct <= band[1]))
        if x.empty: continue
        p = p_of(x.z.values); ev = a.cap * ((1 - p) * (1 / x.no - 1) - p - a.fee_rate * (1 - x.no)); x = x.assign(p=p, ev=ev); OUT[(nm, k_)] = x
        rows.append({"at least k moves": k_, "trades": len(x), "losses": int((x.win == 0).sum()), "avg price": round(x.no.mean(), 4), "realised net $": round(x.net.sum(), 1), "7y chance of a loss, avg %": round(p.mean() * 100, 2), "break-even loss %": round((1 - x.no.mean()) * 100, 2),
                     "expected losses": round(p.sum(), 2), "expected net $": round(ev.sum(), 1), "expected per trade c": round(ev.mean() * 100, 1), "7y touch rate AT k, %": round(float(p_of(k_)) * 100, 2)})
    v = run(w & (Q.pct >= band[0]) & (Q.pct <= band[1])); pv = p_of(v.z.values); evv = a.cap * ((1 - pv) * (1 / v.no - 1) - pv - a.fee_rate * (1 - v.no))
    print(f"\n=== {nm} (v1 band {band[0]}-{band[1]}%) ===\nplain v1 (no moves rule): {len(v)} trades, {int((v.win == 0).sum())} losses, realised ${v.net.sum():+.1f}, expected losses {pv.sum():.2f}, expected net ${evv.sum():+.1f}")
    print(pd.DataFrame(rows).to_string(index=False))
print("\n=== BOTH RULES TOGETHER ===")
rows = []
for k_ in KS:
    xs = [OUT[(nm, k_)] for nm in W if (nm, k_) in OUT]
    if not xs: continue
    x = pd.concat(xs); rows.append({"at least k moves": k_, "trades": len(x), "losses": int((x.win == 0).sum()), "realised net $": round(x.net.sum(), 1), "expected losses": round(x.p.sum(), 2), "expected net $": round(x.ev.sum(), 1), "expected per trade c": round(x.ev.mean() * 100, 1)})
T = pd.DataFrame(rows); print(T.to_string(index=False))
b = T.loc[T["expected net $"].idxmax()]; print(f"\nhighest expected net: k = {b['at least k moves']:g} (${b['expected net $']:+.1f}); every k within $5 of it: {', '.join(f'{k:g}' for k in T[T['expected net $'] >= b['expected net $'] - 5]['at least k moves'])}")
print("\nwhat one trade is worth by its own distance (all qualifying v1-band trades at k = 1.0, grouped by moves away): trades | losses | avg price | 7y loss % | break-even % | expected c per trade")
x = pd.concat([OUT[(nm, 1.0)].assign(rule=nm) for nm in W if (nm, 1.0) in OUT]); x["zb"] = pd.cut(x.z, [1, 1.5, 1.75, 2, 2.25, 2.5, 3, 4, 99])
print(x.groupby(["rule", "zb"], observed=True).apply(lambda g: pd.Series({"trades": len(g), "losses": int((g.win == 0).sum()), "avg price": round(g.no.mean(), 3), "7y loss %": round(g.p.mean() * 100, 1), "break-even %": round((1 - g.no.mean()) * 100, 1), "expected c/trade": round(g.ev.mean() * 100, 1), "realised $": round(g.net.sum(), 1)}), include_groups=False).to_string())
