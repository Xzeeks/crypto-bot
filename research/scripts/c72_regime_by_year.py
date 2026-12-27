#!/usr/bin/env python3
"""c72_regime_by_year.py — has the market changed since 2020, and does that change how the studies should be read? (asked 2026-12-27)
    python research/scripts/c72_regime_by_year.py > research/data/c72_regime_by_year.txt
1 volatility by year. 2 how often levels were hit by year, at fixed % distances and at fixed typical moves. 3 where in the day and week the movement
falls. 4 which history predicts the NEXT year best: all of it, or only recent years. 5 the live 'hit' rule's expected result and best level under each
era's loss rates. 6 the 4-hour rule by year. 7 loss rates by volatility level and when volatility jumps. BTC and ETH candles, New York days.
Ranges are 90%, resampling whole weeks (BTC and ETH move together, so the two assets are not independent cases)."""
import contextlib, io, runpy
import numpy as np, pandas as pd
from scipy.stats import spearmanr
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c70_sunday_and_quiet_evenings.py")
A, B, SIDE, run1, Fm, fit, prob, Z, o4 = (g[k] for k in ("A", "B", "SIDE", "run1", "Fm", "fit", "prob", "Z", "o")); K = g["g"]["K"]; rng = np.random.default_rng(0); FEE = .01
def ci(x, col="hit", n=1000):
    w = x.groupby(pd.to_datetime(x.day).dt.strftime("%G-%V"))[col].agg(["sum", "size"]).values; i = rng.integers(0, len(w), (n, len(w))); r = w[i].sum(axis=1); return np.quantile(r[:, 0] / r[:, 1], [.05, .95]) * 100
def cell(x, col="hit"): lo, hi = ci(x, col); return f"{x[col].mean() * 100:.1f}% [{lo:.1f}-{hi:.1f}] ({int(x[col].sum())}/{len(x)})"
ERA = {"2020-22": (2020, 2022), "2023-24": (2023, 2024), "2025-26": (2025, 2026)}
print(f"##### c72 PART 1: 30-day volatility (annualised %), by year; last day {A.day.max()}"); rows = []; S = {}
for a_, k in K.items():
    s = (k["sig"] * np.sqrt(365)).dropna(); s.index = pd.to_datetime(s.index); S[a_] = s
    for y, v in s.groupby(s.index.year): rows.append({"asset": a_, "year": y, "days": len(v), "median": round(v.median()), "low 10%": round(v.quantile(.1)), "high 10%": round(v.quantile(.9)), "max": round(v.max()), "% days above 80": round((v > 80).mean() * 100), "% days below 40": round((v < 40).mean() * 100), "a typical day's move %": round(v.median() / np.sqrt(365), 2)})
print(pd.DataFrame(rows).to_string(index=False))
for a_, s in S.items(): m = s.resample("MS").last().dropna(); m = m[m.index >= "2020-02"]; r = spearmanr(np.arange(len(m)), m.values); m3 = m[m.index >= "2023"]; r3 = spearmanr(np.arange(len(m3)), m3.values); print(f"   {a_}: month-end trend 2020 on: rank correlation with time {r[0]:+.2f} (p {r[1]:.4f}); 2023 on {r3[0]:+.2f} (p {r3[1]:.2f}); last 12 months: " + " ".join(f"{x:.0f}" for x in m[-12:]) + f"; latest {s.iloc[-1]:.0f}")
print("\n##### PART 2: % of evenings a level was hit, by year [90% range] (hits/cases)"); rows = []; tr = []
for u, H, lo in ((True, 9, 3), (False, 6, 4)):
    col, cond = SIDE[u]; q = A[cond & (A.H == H)].copy(); nm = "won't reach, 9h left" if u else "won't dip, 6h left"
    T = {f"fixed {lo}% away": q[col] * q.tm >= lo, "1.5 moves": q[col] >= 1.5, "2.25 moves": q[col] >= 2.25, "3 moves": q[col] >= 3}; L = np.maximum(lo, 2.25 * q.tm); T["live rule's nearest level"] = (q[col] * q.tm >= L).where(L <= 7)
    for n, h in T.items():
        x = q.assign(hit=h.astype(float)).dropna(subset=["hit"]); e = {"side": nm, "level": n}; e.update({str(y): f"{v.hit.mean() * 100:.1f}" for y, v in x.groupby("yr")}); e.update({n_: cell(x[x.yr.between(*r_)]) for n_, r_ in ERA.items()}); rows.append(e)
        wk = x.groupby(pd.to_datetime(x.day).dt.strftime("%G-%V")).agg(h=("hit", "sum"), n=("hit", "size"), y=("yr", "first")); sl = []
        for _ in range(400): b = wk.sample(len(wk), replace=True, random_state=int(rng.integers(1e9))).groupby("y").sum(); r_ = b.h / b.n; sl.append(np.polyfit(b.index, r_ * 100, 1)[0])
        yy = wk.groupby("y").sum(); s0 = np.polyfit(yy.index, yy.h / yy.n * 100, 1)[0]; lo_, hi_ = np.quantile(sl, [.05, .95]); tr.append(f"   {nm}, {n}: {s0:+.2f} points a year [{lo_:+.2f} to {hi_:+.2f}]" + ("  <- clear trend" if lo_ * hi_ > 0 else "  (no clear trend)"))
print(pd.DataFrame(rows).to_string(index=False)); print("\n   straight-line trend across the years:\n" + "\n".join(tr))
print("\n=== the distance (typical moves) only passed on 1 evening in 50 / 1 in 20 ==="); r = []
for u, H in ((True, 9), (False, 6)):
    col, cond = SIDE[u]; q = A[cond & (A.H == H)]; r.append({"side": "up 9h" if u else "down 6h", **{str(y): f"{np.quantile(v[col], .98):.2f} / {np.quantile(v[col], .95):.2f}" for y, v in q.groupby("yr")}, "all": f"{np.quantile(q[col], .98):.2f} / {np.quantile(q[col], .95):.2f}"})
print(pd.DataFrame(r).to_string(index=False))
print("\n##### PART 3: when the movement happens. Share of variance from minute candles, by year"); rows = []
for a_, k in K.items():
    c = k["at"](k["t0"] + 60 * np.arange(1, k["n"] + 1)); r2 = pd.Series(np.diff(np.log(c), prepend=np.nan) ** 2).fillna(0).values; m = k["n"] // 60; h = r2[: m * 60].reshape(m, 60).sum(1); ny = pd.to_datetime(k["t0"] + 3600 * np.arange(m), unit="s", utc=True).tz_convert("America/New_York"); f = pd.DataFrame(dict(v=h, h=ny.hour, d=ny.dayofweek, y=ny.year)); f["v"] = f.v.clip(upper=f.groupby("y").v.transform(lambda s: s.quantile(.999)))
    for y, x in f[f.y >= 2020].groupby("y"):
        tot = x.v.sum(); dm = x.groupby("d").v.mean(); wkd = dm[[0, 1, 2, 3, 4]].mean(); ev = x[x.h >= 18].groupby("d").v.mean(); em = ev[[0, 1, 2, 3]].mean()
        rows.append({"asset": a_, "year": y, "US stock hours 9-16 %": round(x[x.h.between(9, 15)].v.sum() / tot * 100, 1), "15:00-midnight %": round(x[x.h >= 15].v.sum() / tot * 100, 1), "18:00-midnight %": round(x[x.h >= 18].v.sum() / tot * 100, 1), "Sat move vs weekday": round(np.sqrt(dm[5] / wkd), 2), "Sun move vs weekday": round(np.sqrt(dm[6] / wkd), 2), "Fri eve vs Mon-Thu eve": round(np.sqrt(ev[4] / em), 2), "Sat eve": round(np.sqrt(ev[5] / em), 2), "Sun eve": round(np.sqrt(ev[6] / em), 2)})
print(pd.DataFrame(rows).to_string(index=False)); print("   (an even spread would be 29% for 9-16, 37.5% from 15:00, 25% from 18:00)")
def mdl(u, m): col, cond = SIDE[u]; q = A[cond & m]; su, fs = (q.dow == 6).values.astype(float), q.dow.isin([4, 5]).values.astype(float); return fit(np.vstack([Fm(np.full(len(q), z), q.r4.values, q.r24.values, su, fs, q.H.values) for z in Z]), np.concatenate([(q[col].values >= z).astype(float) for z in Z]))
print("\n##### PART 4: predicting each year from (a) every earlier year, (b) the last 2 years, (c) the last year. Levels 2-3.5 moves away. predicted % vs actual %, and log loss x1000 (lower = better)"); rows = []; tot = np.zeros(3)
for y in range(2022, 2027):
    e = {"year": y}; ll = np.zeros(3); pr = np.zeros(3); act = n = 0
    for u in (True, False):
        col, cond = SIDE[u]; q = A[cond & (A.yr == y)]; zz = np.arange(2, 3.51, .25); X = np.vstack([Fm(np.full(len(q), z), q.r4.values, q.r24.values, (q.dow == 6).values.astype(float), q.dow.isin([4, 5]).values.astype(float), q.H.values) for z in zz]); t = np.concatenate([(q[col].values >= z).astype(float) for z in zz])
        for i, m in enumerate((A.yr < y, A.yr.between(y - 2, y - 1), A.yr == y - 1)): p = np.clip(prob(X, mdl(u, m)), 1e-5, 1 - 1e-5); ll[i] -= (t * np.log(p) + (1 - t) * np.log(1 - p)).sum(); pr[i] += p.sum()
        act += t.sum(); n += len(t)
    e.update({"actual %": round(act / n * 100, 2)}); [e.update({f"{nm} %": round(pr[i] / n * 100, 2)}) for i, nm in enumerate(("all earlier", "last 2y", "last 1y"))]; [e.update({f"log loss {nm}": round(ll[i] / n * 1000, 1)}) for i, nm in enumerate(("all", "2y", "1y"))]; tot += ll / n; rows.append(e)
print(pd.DataFrame(rows).to_string(index=False)); print("   average log loss x1000: all earlier %.2f, last 2 years %.2f, last year %.2f" % tuple(tot / 5 * 1000))
print(f"\n##### PART 5: the live 'hit' rule on the logged order books ({B.event_date.min()} .. {B.event_date.max()}, up to $50), expected $ under each era's loss rates"); R = run1.__globals__; R["B"] = B; keep = B.pj.copy(); P = {}
for n_, r_ in {**ERA, "all years": (2020, 2026)}.items():
    p = pd.Series(np.nan, index=B.index)
    for u in (True, False): m = B.up == u; p[m] = prob(Fm(B.mv[m].values, B.r4[m].values, B.r24[m].values, (B.dow[m] == 6).values.astype(float), B.dow[m].isin([4, 5]).values.astype(float), B.hrs[m].values), mdl(u, A.yr.between(*r_)))
    P[n_] = p
fl = np.where(B.up, B.pct >= 3, B.pct >= 4); mv = B.mv.values; su = (B.dow == 6).values
for lab, day, LV in (("Monday to Saturday", ~su, (1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5)), ("Sunday", su, (2, 2.25, 2.5, 2.75, 2.9, 3, 3.25, 3.5, 4))):
    rows = []
    for k_ in LV:
        e = {"moves": k_}
        for n_, p in P.items():
            B["pj"] = p; x = run1(fl & day & (mv >= k_)); e["trades"] = len(x); e["lost"] = int((x.win == 0).sum()); e["actual $"] = round(x.net.sum(), 1); e["break-even %"] = round((1 - x.px.mean()) * 100, 1); e[f"loss % {n_}"] = round(x.p.mean() * 100, 1); e[f"exp $ {n_}"] = round((x.stake * ((1 - x.p) / x.px - 1 - FEE * (1 - x.px))).sum(), 1)
        rows.append(e)
    print(f"\n--- {lab} ---"); print(pd.DataFrame(rows).to_string(index=False))
B["pj"] = keep
print("\n##### PART 6: the 4-hour rule, % of windows in which a 1.5+ lead was lost (120 and 60 min left pooled), by year"); print("   " + "; ".join(f"{y}: {v.lose.mean() * 100:.1f}% ({int(v.lose.sum())}/{len(v)})" for y, v in o4.groupby("yr")))
print("\n##### PART 7: the live rule's nearest level, % hit, by 30-day volatility, and after a jump"); rows = []; jb = []
for u, H, lo in ((True, 9, 3), (False, 6, 4)):
    col, cond = SIDE[u]; q = A[cond & (A.H == H)].copy(); q["L"] = np.maximum(lo, 2.25 * q.tm); q = q[q.L <= 7]; q["hit"] = (q[col] * q.tm >= q.L).astype(float); q["rv"] = q.tm / np.sqrt(H / 24) * np.sqrt(365); q["vb"] = pd.cut(q.rv, [0, 40, 60, 80, 300], labels=["under 40", "40-60", "60-80", "over 80"])
    for b, v in q.groupby("vb", observed=True): rows.append({"side": "up" if u else "down", "30-day vol": b, **{n_: (f"{x.hit.mean() * 100:.1f}% ({int(x.hit.sum())}/{len(x)})" if len(x) else "-") for n_, r_ in {**ERA, "all": (2020, 2026)}.items() for x in [v[v.yr.between(*r_)]]}})
    q["jump"] = pd.cut(q.r24, [0, .7, 1, 1.4, 2, 99], labels=["<0.7", "0.7-1", "1-1.4", "1.4-2", "2+"]); jb.append({"side": "up" if u else "down", **{str(b): f"{v.hit.mean() * 100:.1f}% ({int(v.hit.sum())}/{len(v)})" for b, v in q.groupby("jump", observed=True)}})
print(pd.DataFrame(rows).to_string(index=False)); print("\n   by the last 24 hours' volatility / the 30-day figure:"); print(pd.DataFrame(jb).to_string(index=False))
