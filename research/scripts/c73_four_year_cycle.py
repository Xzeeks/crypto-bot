#!/usr/bin/env python3
"""c73_four_year_cycle.py — do years at the same point of BTC's 4-year cycle look alike for our rules? (asked 2026-12-27)
    python research/scripts/c73_four_year_cycle.py > research/data/c73_four_year_cycle.txt
BTC 4-hour candles since January 2013 (signals/chart/base_btc_4h.csv), four cycles. 4-hour bars start at 00, 04, 08 .. UTC, so the 'day' here ends at 04:00 UTC (midnight New
York in summer, 23:00 in winter) and the windows are the last 8 hours ('won't reach') and the last 8 and 4 hours ('won't dip'), with the live rule's 24-hour conditions.
Phases by calendar: halving year (2016, 2020, 2024), top year (2013, 2017, 2021, 2025), bear year (2014, 2018, 2022, 2026), recovery year (2015, 2019, 2023).
Calendar phases are easy to name in hindsight, so part 4 repeats the question with states known at the time: BTC against its 200-day average and against its high so far."""
import itertools
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300); rng = np.random.default_rng(1)
b = pd.read_csv("signals/chart/base_btc_4h.csv", header=None, names="t o h l c".split()); t = b.t.values; assert (np.diff(t) == 14400).all(); c, h, l = b.c.values, b.h.values, b.l.values
e0 = np.where(t % 86400 == 0)[0]; e0 = e0[e0 >= 12]      # the bar 00:00-04:00 UTC is the last of each day; its end is 04:00 UTC
dc = pd.Series(c[e0], index=pd.to_datetime(t[e0], unit="s").normalize()); r = np.log(dc).diff(); sig = (r.rolling(30).std() * 100).shift(1); ma = dc.rolling(200).mean().shift(1); ath = pd.Series(np.maximum.accumulate(h)[e0], index=dc.index).shift(1); prev = dc.shift(1)      # all known at the day's start
R = []
for i, d in zip(e0, dc.index):
    if not sig.get(d, np.nan) > 0: continue
    for H, n in ((8, 2), (4, 1)):
        s = c[i - n]; tm = sig[d] * np.sqrt(H / 24); R.append((d, H, (s / c[i - n - 6] - 1) * 100, (h[i - n + 1:i + 1].max() / s - 1) * 100 / tm, (1 - l[i - n + 1:i + 1].min() / s) * 100 / tm, tm))
A = pd.DataFrame(R, columns=["day", "H", "mv24", "up", "dn", "tm"]); A["label"] = A.day - pd.Timedelta(days=1); A["yr"] = A.label.dt.year; A = A[A.yr >= 2013]; PH = {0: "halving", 1: "top", 2: "bear", 3: "recovery"}; A["phase"] = (A.yr % 4).map(PH); A["cyc"] = (A.yr - 2013) // 4 + 1; A["wk"] = A.label.dt.strftime("%G-%V"); A["vol"] = A.tm / np.sqrt(A.H / 24) * np.sqrt(365)
A["dd"] = (1 - A.day.map(prev) / A.day.map(ath)) * 100; A["above"] = A.day.map(prev) >= A.day.map(ma); A["has"] = A.day.map(ma).notna()
S = {"up 8h": A[(A.H == 8) & A.mv24.between(-4, 2)].assign(m=lambda x: x.up, lo=3), "down 8h": A[(A.H == 8) & (A.mv24 >= -2)].assign(m=lambda x: x.dn, lo=4), "down 4h": A[(A.H == 4) & (A.mv24 >= -2)].assign(m=lambda x: x.dn, lo=4)}
for x in S.values(): x["L"] = np.maximum(x.lo, 2.25 * x.tm); x["fix"] = (x.m * x.tm >= x.lo).astype(float); x["h225"] = (x.m >= 2.25).astype(float); x["h15"] = (x.m >= 1.5).astype(float); x["live"] = (x.m * x.tm >= x.L).astype(float).where(x.L <= 7)
ORD = ["halving", "top", "bear", "recovery"]; Y = {2013 + i: None for i in range(14)}
print(f"##### c73 PART 1: every year, BTC, {A.label.min():%Y-%m-%d} .. {A.label.max():%Y-%m-%d}"); g = A[A.H == 8].groupby("yr"); T = pd.DataFrame({"phase": g.phase.first(), "days": g.size(), "price change %": [round((dc[dc.index.year == y].iloc[-1] / dc[dc.index.year == y].iloc[0] - 1) * 100) for y in g.groups], "median vol": g.vol.median().round()})
for n, x in S.items():
    q = x.groupby("yr"); T[f"{n} fixed %"] = (q.fix.mean() * 100).round(1); T[f"{n} 1.5 mv"] = (q.h15.mean() * 100).round(1); T[f"{n} 2.25 mv"] = (q.h225.mean() * 100).round(1); T[f"{n} live level"] = (q.live.mean() * 100).round(1)
print(T.to_string())
print("\n##### PART 2: the same point of the cycle, side by side (cycle 1 = 2013-16 .. cycle 4 = 2025-28)")
def grid(v): return v.unstack("cyc").reindex(["top", "bear", "recovery", "halving"]).round(1).to_string()
print("--- median 30-day volatility ---"); mv = A[A.H == 8].groupby(["phase", "cyc"]).vol.median(); print(grid(mv))
for n, x in S.items(): print(f"--- {n}: % hit at 2.25 moves ---"); print(grid(x.groupby(["phase", "cyc"]).h225.mean() * 100))
print("\n##### PART 3: is the phase real or chance? Statistic: how far apart the four phases are. p = share of 5,000 random relabellings of the 14 years at least as far apart (small = real)"); yrs = np.array(sorted(A.yr.unique())); lab = np.array([PH[y % 4] for y in yrs])
def spread(num, den, lb): k = [num[lb == p].sum() / den[lb == p].sum() for p in ORD]; o = num.sum() / den.sum(); return sum(den[lb == p].sum() * (v - o) ** 2 for p, v in zip(ORD, k)), k
rows = []; lv = np.log(T["median vol"].values); fitv = np.polyfit(yrs, lv, 1); res = lv - np.polyval(fitv, yrs)
for n, num, den in [("volatility (log)", lv, np.ones(14)), ("volatility, long decline removed", res, np.ones(14))] + [(f"{n}, {w}", x.dropna(subset=[k]).groupby("yr")[k].sum().values, x.dropna(subset=[k]).groupby("yr")[k].size().values.astype(float)) for n, x in S.items() for w, k in (("1.5 moves", "h15"), ("2.25 moves", "h225"), ("live level", "live"))]:
    s0, k0 = spread(num, den, lab); p = np.mean([spread(num, den, rng.permutation(lab))[0] >= s0 - 1e-12 for _ in range(5000)]); f = (lambda v: round(float(np.exp(v)), 2)) if "vol" in n else (lambda v: round(v * 100, 1)); rows.append({"measure": n, **{q: f(v) for q, v in zip(ORD, k0)}, "p": round(p, 3)})
print(pd.DataFrame(rows).to_string(index=False)); # the same question asked inside each cycle: is a phase above or below the OTHER years of its own cycle? Labels are shuffled within a cycle only (cycles 1-3 whole; cycle 4 has two years)
cyc = (yrs - 2013) // 4; full = yrs <= 2024; rows2 = []
def within(v, w, lb, m): d = v - np.array([np.average(v[(cyc == k) & m], weights=w[(cyc == k) & m]) if ((cyc == k) & m).any() else 0.0 for k in cyc]); k_ = np.array([np.average(d[(lb == q) & m], weights=w[(lb == q) & m]) for q in ORD]); return (k_ ** 2).sum(), k_
for n, v, w in [("volatility (log)", lv, np.ones(14))] + [(f"{n}, {w_}", q["sum"].values / q["size"].values * 100, q["size"].values.astype(float)) for n, x in S.items() for w_, k in (("2.25 moves", "h225"), ("live level", "live")) for q in [x.dropna(subset=[k]).groupby("yr")[k].agg(["sum", "size"])]]:
    s0, k0 = within(v, w, lab, full); tot = hit = 0
    for c3 in itertools.product(itertools.permutations(range(4)), repeat=3): lb = lab.copy(); [lb.__setitem__(np.arange(4 * j, 4 * j + 4), lab[4 * j:4 * j + 4][list(q)]) for j, q in enumerate(c3)]; tot += 1; hit += within(v, w, lb, full)[0] >= s0 - 1e-9
    rows2.append({"measure": n, **{q: (f"x{np.exp(a_):.2f}" if "vol" in n else f"{a_:+.1f}") for q, a_ in zip(ORD, k0)}, "p": round(hit / tot, 3)})
print("\n=== against the average of its own cycle, 2013-2024 (three whole cycles; volatility as a multiple, hit rates in points). p from all 13,824 relabellings inside the cycles ==="); print(pd.DataFrame(rows2).to_string(index=False))
print(f"   (volatility rows of the first table: typical level, then the multiple of the long-run trend line, which falls {(1 - np.exp(fitv[0])) * 100:.0f}% a year)")
print("\n=== 3.1 predicting each year 2017-2026: from the SAME PHASE earlier, ALL earlier years, or the LAST TWO years. Average miss, points (lower = better) ==="); rows = []
for n, x in S.items():
    for w, k in (("1.5 moves", "h15"), ("2.25 moves", "h225"), ("live level", "live")):
        q = x.dropna(subset=[k]).groupby("yr")[k].agg(["sum", "size"]); e = {"same phase": [], "all earlier": [], "last 2 years": []}
        for y in range(2017, 2027):
            a = q.loc[y, "sum"] / q.loc[y, "size"]
            for nm, ys in (("same phase", [z for z in q.index if z < y and z % 4 == y % 4]), ("all earlier", [z for z in q.index if z < y]), ("last 2 years", [y - 2, y - 1])): v = q.loc[ys].sum(); e[nm].append(abs(v["sum"] / v["size"] - a) * 100)
        rows.append({"rule": f"{n}, {w}", **{a_: round(np.mean(v), 2) for a_, v in e.items()}, "years same phase was closest": int(sum(s < o and s < p for s, o, p in zip(*e.values())))})
print(pd.DataFrame(rows).to_string(index=False))
ev = {a_: [] for a_ in ("same phase", "all earlier", "last 2 years")}; V = T["median vol"]
for y in range(2017, 2027):
    for nm, ys in (("same phase", [z for z in V.index if z < y and z % 4 == y % 4]), ("all earlier", [z for z in V.index if z < y]), ("last 2 years", [y - 2, y - 1])): ev[nm].append(abs(V[ys].mean() - V[y]))
print("   median volatility, average miss: " + ", ".join(f"{k} {np.mean(v):.0f}" for k, v in ev.items()))
print("\n##### PART 4: states known at the time. % hit (hits/cases), 2014-19 | 2020-26"); A["state"] = np.where(A.above, np.where(A.dd < 20, "uptrend, near high", "uptrend, 20%+ below high"), np.where(A.dd < 50, "downtrend, <50% below high", "downtrend, 50%+ below high")); st = A.state
def pc(v): return f"{v.mean() * 100:.1f}% ({int(v.sum())}/{len(v)})" if len(v) else "-"
rows = []
for s_ in ("uptrend, near high", "uptrend, 20%+ below high", "downtrend, <50% below high", "downtrend, 50%+ below high", "ALL"):
    a8 = A[(A.H == 8) & A.has & ((A.state == s_) | (s_ == "ALL"))]; e = {"state": s_, "days": f"{(a8.yr < 2020).sum()} | {(a8.yr >= 2020).sum()}", "median vol": f"{a8[a8.yr < 2020].vol.median():.0f} | {a8[a8.yr >= 2020].vol.median():.0f}"}
    for n, x in S.items(): x = x[x.has & ((st.loc[x.index] == s_) | (s_ == "ALL"))]; e[f"{n} 2.25 mv"] = pc(x[x.yr < 2020].h225) + " | " + pc(x[x.yr >= 2020].h225); e[f"{n} live"] = pc(x[x.yr >= 2020].live.dropna())
    rows.append(e)
print(pd.DataFrame(rows).to_string(index=False)); print(f"   today: BTC {dc.iloc[-1]:,.0f}, 200-day average {dc.rolling(200).mean().iloc[-1]:,.0f}, {(1 - dc.iloc[-1] / h.max()) * 100:.0f}% below its high -> {A.state.iloc[-1]}")
print("\n=== 4.1 distance passed on 1 evening in 40 (moves), by phase and by state, 2020-26 | all years ==="); rows = []
for k in ORD + ["uptrend, near high", "uptrend, 20%+ below high", "downtrend, <50% below high", "downtrend, 50%+ below high"]:
    rows.append({"group": k, **{n: f"{np.quantile(v[v.yr >= 2020].m, .975):.2f} | {np.quantile(v.m, .975):.2f}" for n, x in S.items() for v in [x[(A.phase if k in ORD else A.state).loc[x.index] == k]]}})
print(pd.DataFrame(rows).to_string(index=False))
