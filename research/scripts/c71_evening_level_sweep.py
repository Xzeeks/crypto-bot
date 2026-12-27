#!/usr/bin/env python3
"""c71_evening_level_sweep.py — fine sweep of the distance for Sunday and for Friday+Saturday evenings, 'hit' rule (asked 2026-12-27).
    python research/scripts/c71_evening_level_sweep.py > research/data/c71_evening_level_sweep.txt
Two price samples: A the logged order books (since 15 Nov), B Polymarket chart prices (since 12 Sep; midpoint + typical half-spread). Expected results
use c70's loss models with the day of the week, fitted on ALL years since 2020 ('all') and on 2025-26 only ('25-26')."""
import contextlib, io, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("research/scripts/c70_sunday_and_quiet_evenings.py"); sys.argv = ["c58", "--assets", "bitcoin,ethereum"]; h = runpy.run_path("research/scripts/c58_touch_other_assets.py")
A, B, SIDE, run1, Fm, ALL, NEW, prob, K = (g[k] for k in ("A", "B", "SIDE", "run1", "Fm", "ALL", "NEW", "prob", "g")); K = K["K"]; FEE = .01; CAP = 50
def ev(x, p): return (x.stake * ((1 - p) / x.px - 1 - FEE * (1 - x.px))).sum()
def out(n, x, b=None):
    if x.empty: return {"moves": n, "trades": 0}
    o = {"moves": n, "trades": len(x), "lost": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 3), "break-even %": round((1 - x.px.mean()) * 100, 1), "loss % all": round(x.pa.mean() * 100, 1), "loss % 25-26": round(x.pn.mean() * 100, 1), "actual $": round(x.net.sum(), 1), "expected $ all": round(ev(x, x.pa), 1), "expected $ 25-26": round(ev(x, x.pn), 1)}; return o
# sample A: run1 returns p = pj (2025-26); rerun with pa in its place for the other column
R = run1.__globals__; pj = B.pj.copy()
def runA(ok): R["B"]["pj"] = pj; x = run1(ok); R["B"]["pj"] = B.pa; y = run1(ok); R["B"]["pj"] = pj; x["pn"] = x.p; x["pa"] = y.p; return x
R["B"] = B; mv = B.mv.values; floor = np.where(B.up, B.pct >= 3, B.pct >= 4); low = B.pct >= 1.5; su, fs = (B.dow == 6).values, B.dow.isin([4, 5]).values
# sample B
Q = h["Q"].copy(); Q["dow"] = pd.to_datetime(Q.event_date).dt.day_of_week; cu = Q.up & Q.hours.between(3, 9) & Q.r24.between(-4, 2) & ~Q.event_date.isin(h["FED"]); cd = ~Q.up & Q.hours.between(2, 6) & (Q.r24 >= -2); Q = Q[(cu | cd) & (Q.pct >= 1) & (Q.pct <= 7) & (Q.z >= 1) & (Q.no > .5) & (Q.no <= .975 + 1e-9)].copy()
for a_, k in K.items(): m = Q.asset == a_; j = np.clip((Q.ts[m].values - k["t0"]) // 60 - 1, 0, k["n"] - 1); Q.loc[m, "r4"] = k["r4"][j]; Q.loc[m, "q24"] = k["r24"][j]
Q = Q.dropna(subset=["r4", "q24"])
for u in (True, False):
    m = Q.up == u; X = Fm(Q.z[m].values, Q.r4[m].values, Q.q24[m].values, (Q.dow[m] == 6).values.astype(float), Q.dow[m].isin([4, 5]).values.astype(float), Q.hours[m].values); Q.loc[m, "pa"] = prob(X, ALL[u]); Q.loc[m, "pn"] = prob(X, NEW[u])
Q = Q.sort_values(["ts", "pct"]); qf = np.where(Q.up, Q.pct >= 3, Q.pct >= 4)
def runB(ok): x = Q[ok].groupby(["asset", "up", "event_date"], as_index=False).first(); x["win"] = 1 - x.outcome; x["px"] = x.no; x["stake"] = CAP; x["net"] = CAP * (np.where(x.win == 1, 1 / x.px - 1, -1.) - FEE * (1 - x.px)); return x
def hist(ds, k_, lo_u=3, lo_d=4, y=0):
    n = t = 0
    for u, H, lo in ((True, 9, lo_u), (False, 6, lo_d)): col, cond = SIDE[u]; q = A[cond & (A.H == H) & A.dow.isin(ds) & (A.yr >= y)]; L = np.maximum(lo, k_ * q.tm); ok = L <= 7; n += int(ok.sum()); t += int((q[col] * q.tm >= L)[ok].sum())
    return f"{t / n * 100:.1f}% ({t}/{n})"
SU = (2.0, 2.25, 2.4, 2.5, 2.6, 2.7, 2.75, 2.8, 2.9, 2.95, 3.0, 3.1, 3.2, 3.3, 3.5, 3.75, 4.0)
print(f"##### c71 SUNDAY evenings. Candles only: % of the nearest allowed levels hit, both sides, 2020 onward | 2025-26"); print(pd.DataFrame([{"moves": k, "2020 onward": hist([6], k), "2025-26": hist([6], k, y=2025)} for k in SU]).to_string(index=False))
XA = {k: runA(floor & su & (mv >= k)) for k in SU}; XB = {k: runB(qf & (Q.dow == 6).values & (Q.z.values >= k)) for k in SU}
print(f"\n=== A. order books, {B[su].event_date.nunique()} Sundays ==="); print(pd.DataFrame([out(k, x) for k, x in XA.items()]).to_string(index=False)); print(f"\n=== B. chart prices, {Q[Q.dow == 6].event_date.nunique()} Sundays ==="); print(pd.DataFrame([out(k, x) for k, x in XB.items()]).to_string(index=False))
FS = (1.0, 1.25, 1.4, 1.5, 1.6, 1.7, 1.75, 1.8, 1.9, 2.0, 2.1, 2.25, 2.5)
for nm, fl, qq, a, b in (("% floor 1.5", low, Q.pct >= 1.5, 1.5, 1.5), ("live % floor (3 up, 4 down)", floor, qf, 3, 4)):
    print(f"\n\n##### FRIDAY + SATURDAY evenings, {nm}. Candles: "); print(pd.DataFrame([{"moves": k, "2020 onward": hist([4, 5], k, a, b), "2025-26": hist([4, 5], k, a, b, 2025)} for k in FS]).to_string(index=False))
    print(f"\n=== A. order books, {B[fs].event_date.nunique()} evenings ==="); print(pd.DataFrame([out(k, runA(np.asarray(fl) & fs & (mv >= k))) for k in FS]).to_string(index=False)); print(f"\n=== B. chart prices, {Q[Q.dow.isin([4, 5])].event_date.nunique()} evenings ==="); print(pd.DataFrame([out(k, runB(np.asarray(qq) & Q.dow.isin([4, 5]).values & (Q.z.values >= k))) for k in FS]).to_string(index=False))
print("\n\n##### the Sunday model against what happened, 2020 onward (sell upside 9h, downside 6h pooled), by distance: "); r = []
for lo, hi in ((2, 2.25), (2.25, 2.5), (2.5, 2.75), (2.75, 3), (3, 3.5), (3.5, 4)):
    y = p = n = 0
    for u, H in ((True, 9), (False, 6)): col, cond = SIDE[u]; q = A[cond & (A.H == H) & (A.dow == 6)]; z = (lo + hi) / 2; y += (q[col] >= z).sum(); n += len(q); p += prob(Fm(np.full(len(q), z), q.r4.values, q.r24.values, np.ones(len(q)), np.zeros(len(q)), q.H.values), ALL[u]).sum()
    r.append(f"{(lo + hi) / 2:g} moves: model {p / n * 100:.1f}%, actual {y / n * 100:.1f}%")
print("   " + "; ".join(r))
