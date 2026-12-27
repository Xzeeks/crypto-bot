#!/usr/bin/env python3
"""c70_sunday_and_quiet_evenings.py — the day-of-week effect found in c69: Sunday evening (New York) is the riskiest for the live rules, Friday and
Saturday the safest (asked 2026-12-27).   python research/scripts/c70_sunday_and_quiet_evenings.py > research/data/c70_sunday_and_quiet_evenings.txt
Loss models here have a Sunday and a Friday/Saturday term (c69's 'weekend' lumped Saturday with Sunday). Chosen on 2020-24, judged on 2025-26."""
import contextlib, io, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c69_dynamic_rule.py")
A, B, SIDE, HS, Z, fit, prob, run1, line, HOL = (g[k] for k in ("A", "B", "SIDE", "HS", "Z", "fit", "prob", "run1", "line", "HOL")); A["dow"] = [d.weekday() for d in A.day]; GRP = {"Sunday": [6], "Friday + Saturday": [4, 5], "Mon-Thu": [0, 1, 2, 3]}
print("##### c70 PART 1: % of days the live rule's NEAREST allowed level (further of 3% up / 4% down and 2.25 moves, within 7%) was touched, by evening and year (touched/cases)"); rows = []
for n, ds in GRP.items():
    for u, H, lo in ((True, 9, 3), (False, 6, 4)):
        col, cond = SIDE[u]; q = A[cond & (A.H == H) & A.dow.isin(ds)].copy(); q["L"] = np.maximum(lo, 2.25 * q.tm); q = q[q.L <= 7]; q["hit"] = q[col] * q.tm >= q.L; o = {"evening": n, "side": "up, 9h left" if u else "down, 6h left", "all": f"{q.hit.mean() * 100:.1f}% ({int(q.hit.sum())}/{len(q)})"}; o.update({str(y): f"{x.hit.mean() * 100:.1f}" for y, x in q.groupby("yr")}); rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== 1.2 distance (moves) that carries the average evening's risk at 2.25 ==="); r = []
for n, ds in GRP.items():
    o = {"evening": n}
    for u, H in ((True, 9), (True, 5), (False, 6), (False, 3)):
        col, cond = SIDE[u]
        for y in (0, 2025): b = (A[cond & (A.H == H)][col] >= 2.25).mean(); v = A[cond & (A.H == H) & A.dow.isin(ds) & (A.yr >= y)][col]; o[f"{'up' if u else 'down'} {H}h{' 25-26' if y else ''}"] = round(np.quantile(v, 1 - b), 2)
    r.append(o)
print(pd.DataFrame(r).to_string(index=False))
Fm = lambda z, r4, r24, su, fs, h: np.column_stack([np.ones(len(z)), np.log(z), z, np.log(r4), np.log(r24), z * np.log(r4), z * np.log(r24), su, fs, su * z, np.log(h), su * np.log(h)])
def model(u, m): col, cond = SIDE[u]; q = A[cond & m]; su, fs = (q.dow == 6).values.astype(float), q.dow.isin([4, 5]).values.astype(float); return fit(np.vstack([Fm(np.full(len(q), z), q.r4.values, q.r24.values, su, fs, q.H.values) for z in Z]), np.concatenate([(q[col].values >= z).astype(float) for z in Z]))
OLD = {u: model(u, A.yr <= 2024) for u in (True, False)}; NEW = {u: model(u, A.yr >= 2025) for u in (True, False)}; ALL = {u: model(u, A.yr > 0) for u in (True, False)}
B["dow"] = pd.to_datetime(B.event_date).dt.day_of_week
for u in (True, False):
    m = B.up == u; X = Fm(B.mv[m].values, B.r4[m].values, B.r24[m].values, (B.dow[m] == 6).values.astype(float), B.dow[m].isin([4, 5]).values.astype(float), B.hrs[m].values); B.loc[m, "p"] = prob(X, OLD[u]); B.loc[m, "pj"] = prob(X, NEW[u]); B.loc[m, "pa"] = prob(X, ALL[u])
run1.__globals__["B"] = B; floor = np.where(B.up, B.pct >= 3, B.pct >= 4); low = B.pct >= 1.5; mv = B.mv.values; su, fs = (B.dow == 6).values, B.dow.isin([4, 5]).values; k = lambda s, f, o=2.25: mv >= np.where(su, s, np.where(fs, f, o))
C = {"LIVE: 2.25 every evening": (floor & k(2.25, 2.25), .975), "Sunday 2.75": (floor & k(2.75, 2.25), .975), "Sunday 3.0": (floor & k(3, 2.25), .975), "Sunday 3.5": (floor & k(3.5, 2.25), .975), "no trades on Sunday": (floor & k(99, 2.25), .975),
     "Fri+Sat 1.75": (floor & k(2.25, 1.75), .975), "Fri+Sat 1.75, % floor 1.5": (np.where(fs, low, floor) & k(2.25, 1.75), .975), "Fri+Sat 1.5, % floor 1.5": (np.where(fs, low, floor) & k(2.25, 1.5), .975), "Fri+Sat limit 98.5c": (floor & k(2.25, 2.25), np.where(fs, .985, .975)), "Fri+Sat limit 99c": (floor & k(2.25, 2.25), np.where(fs, .99, .975)), "Fri+Sat 1.75, floor 1.5, limit 98.5c": (np.where(fs, low, floor) & k(2.25, 1.75), np.where(fs, .985, .975)),
     "BOTH: Sunday 3.0; Fri+Sat 1.75, floor 1.5": (np.where(fs, low, floor) & k(3, 1.75), .975), "BOTH: Sunday 3.0; Fri+Sat limit 98.5c": (floor & k(3, 2.25), np.where(fs, .985, .975)), "BOTH: Sunday 3.0; Fri+Sat 1.75, floor 1.5, 98.5c": (np.where(fs, low, floor) & k(3, 1.75), np.where(fs, .985, .975))}
X = {n: run1(*a) for n, a in C.items()}; b0 = X["LIVE: 2.25 every evening"]; print(f"\n##### PART 2: the 'hit' rule on real order books {B.event_date.min()} .. {B.event_date.max()}, up to $50 (expected results: 2025-26 losses with the day of the week)\n"); print(pd.DataFrame([line(n, x, b0) for n, x in X.items()]).to_string(index=False)); d0 = pd.to_datetime(b0.day).dt.day_of_week
print("\n   the live rule by evening: " + "; ".join(f"{n}: {len(x)} trades, {int((x.win == 0).sum())} lost, avg price {x.px.mean():.3f} (break-even {100 - x.px.mean() * 100:.1f}%), expected loss {x.p.mean() * 100:.1f}%, actual ${x.net.sum():.0f}, expected ${x.ev.sum():.0f}" for n, ds in GRP.items() for x in [b0[d0.isin(ds)]]))
x = b0[d0 == 6]; print("   Sunday trades by distance: " + "; ".join(f"{q_}: {len(v)} at {v.px.mean():.3f}, expected loss {v.p.mean() * 100:.1f}%, expected ${v.ev.sum():.1f}" for q_, v in x.groupby(pd.cut(x.mv, [2.24, 2.5, 3, 3.5, 9]), observed=True)))
# 4-hour rule by day and window
S, H_, run2, C4, Y = (g[n] for n in ("S", "H_", "run2", "C4", "Y")); print("\n##### PART 3: the 4-hour rule. % of windows in which a 1.5+ lead was lost, 120 and 60 minutes left pooled, 2020 onward (cases)")
import duckdb
c61 = run2.__globals__["g"]; K = c61["K"]; o = []
for a_, kk in K.items():
    n, t0 = kk["n"], kk["t0"]; st = np.arange((-(t0 // 60)) % 60, n - 241, 60); st = st[st > 0]; ny = pd.to_datetime(t0 + 60 * st, unit="s", utc=True).tz_convert("America/New_York"); m = ny.hour % 4 == 0; st, ny = st[m], ny[m]
    for L in (120, 60): j = st + 240 - L - 1; op, en = kk["ty"][st - 1], kk["ty"][st + 239]; mv_ = np.log(kk["c"][j] / op); z = np.minimum(np.abs(mv_) / (kk["s30"][j] * np.sqrt(L)), np.abs(mv_) / (kk["s4"][j] * np.sqrt(L))); ok = np.isfinite(z) & (z >= 1.5) & np.isfinite(en); o.append(pd.DataFrame(dict(h=ny.hour[ok], dow=ny.dayofweek[ok], yr=ny.year[ok], lose=np.where(mv_ > 0, en < op, en >= op)[ok])))
o = pd.concat(o); o["d"] = o.dow.map(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]))); t = o.groupby(["d", "h"]).lose.agg(["mean", "size"]); print((t["mean"] * 100).round(1).unstack().reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).assign(all=(o.groupby("d").lose.mean() * 100).round(1), cases=o.groupby("d").size()).to_string())
y = Y["LIVE: 1.5 on both"]; print("   the live rule's month by start day: " + "; ".join(f"{n} {len(v)}/{int((v.win == 0).sum())} lost/{v.net.sum():+.0f}" for n, v in y.groupby(pd.to_datetime(y.day).dt.strftime("%a"))))
