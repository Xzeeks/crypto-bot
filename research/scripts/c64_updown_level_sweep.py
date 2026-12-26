#!/usr/bin/env python3
"""c64_updown_level_sweep.py — is 1.5 typical moves the right lead for the 4-hour up-or-down rule? (asked 2026-12-26)

    python research/scripts/c64_updown_level_sweep.py > research/data/c64_updown_level_sweep.txt

Runs c61_updown_study.py first (same data, same fills) and reuses its functions. The frozen paper rule (c62) is NOT changed by this file.
Expected results use two loss models: candles of 2020-24, and candles of 2025-26 only.
"""
import contextlib, io, os, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
with contextlib.redirect_stdout(io.StringIO()): sys.argv = [sys.argv[0]] + sys.argv[1:]; G = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "c61_updown_study.py"))
S, run, H, feats, prob, fit = (G[k] for k in ("S", "run", "H", "feats", "prob", "fit")); q = H[(H.W == 240) & H.L.isin([30, 60, 120]) & (H.yr >= 2025)]; b25 = fit(feats(q), q.lose.values)
base = (S.W == 240) & (S.L >= 30); LV = (0.75, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.25, 2.5)
def p25(x): return prob(feats(x.assign(wk=pd.to_datetime(x.day).dt.day_of_week >= 5)), b25)
def ev(x, p): return (x.stake * ((1 - p) / x.px - 1 - 0.01 * (1 - x.px))).sum()
def row(lab, x):
    if x.empty: return {"lead": lab, "trades": 0}
    r = p25(x); return {"lead": lab, "trades": len(x), "lost": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 3), "break-even loss %": round((1 - x.px.mean()) * 100, 1), "history loss % 20-24": round(x.p.mean() * 100, 1), "history loss % 25-26": round(r.mean() * 100, 1), "actual net $": round(x.net.sum()), "expected net $ 20-24": round(ev(x, x.p)), "expected net $ 25-26": round(ev(x, r)), "expected per $ % (25-26)": round(ev(x, r) / x.stake.sum() * 100, 1), "staked $": round(x.stake.sum())}
print("##### c64 lead sweep, 4-hour up-or-down, 30-120 min left, 0.975 or less, $50 a window,", S[S.W == 240].day.min(), "..", S[S.W == 240].day.max())
print("\n=== 1. the same lead asked of both measures ==="); X = {k: run(base & (S.z4 >= k) & (S.z30 >= k), .975) for k in LV}; print(pd.DataFrame([row(f"{k:g}", x) for k, x in X.items()]).to_string(index=False))
print("\n=== 2. every price one cent worse ==="); print(pd.DataFrame([row(f"{k:g}", run(base & (S.z4 >= k) & (S.z30 >= k), .975, None, .01)) for k in (1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0)]).to_string(index=False))
print("\n=== 3. what each looser step ADDS: windows traded at the lower lead that the next level does not trade ==="); rows = []
for lo, hi in ((0.75, 1.0), (1.0, 1.2), (1.2, 1.4), (1.4, 1.5), (1.5, 1.6), (1.6, 1.8), (1.8, 2.0), (2.0, 2.5)): rows.append(row(f"{lo:g} not {hi:g}", X[lo][~X[lo].cid.isin(X[hi].cid)]))
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== 4. a different lead on each measure: expected net $ (2025-26 model) / actual net $ / trades / lost ==="); g = (1.0, 1.25, 1.5, 1.75, 2.0); t = []
for a in g:
    o = {"30-day \\ 4-hour": a}
    for b in g: x = run(base & (S.z30 >= a) & (S.z4 >= b), .975); o[f"{b:g}"] = f"{ev(x, p25(x)):.0f} / {x.net.sum():+.0f} / {len(x)} / {int((x.win == 0).sum())}"
    t.append(o)
print(pd.DataFrame(t).to_string(index=False))
print("\n=== 5. candles only: % of windows in which the leader lost, by lead reached on both measures (2020 onward | 2025-26) ==="); h = H[H.W == 240]; t = []
for L in (120, 60, 30): t.append({"min left": L, **{f"{lo:g}-{hi:g}": (lambda v: f"{v.lose.mean() * 100:.1f} | {v[v.yr >= 2025].lose.mean() * 100:.1f}")(h[(h.L == L) & (h[["z30", "z4"]].min(axis=1).between(lo, hi))]) for lo, hi in ((1, 1.2), (1.2, 1.4), (1.4, 1.6), (1.6, 1.8), (1.8, 2), (2, 2.5), (2.5, 9))}})
print(pd.DataFrame(t).to_string(index=False))
