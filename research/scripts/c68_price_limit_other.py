#!/usr/bin/env python3
"""c68_price_limit_other.py — higher price limits on the markets c67 did not cover (asked 2026-12-27): hourly up-or-down, SOL/XRP 4-hour, daily
up-or-down, and the "above" ladder.      python research/scripts/c68_price_limit_other.py > research/data/c68_price_limit_other.txt
Hourly / 4-hour / daily: real taker buys 15-75 s after each minute mark. Above: logged order books. $50 a trade, first minute that qualifies.
Expected results use loss rates from candles since 2020 (models of c61 and c60), so a run without a loss is not taken at face value.
"""
import contextlib, io, os, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300); FEE = .01; LIMS = (.975, .98, .985, .99, .995); sys.argv = ["x"]
def load(n):
    with contextlib.redirect_stdout(io.StringIO()): return runpy.run_path(f"research/scripts/{n}")
def line(n, x):
    if x.empty: return {"rule": n, "trades": 0}
    h = sorted(x.day)[len(x) // 2]; return {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "expected lost": round(x.p.sum(), 1), "avg price": round(x.px.mean(), 4), "break-even loss %": round((1 - x.px.mean()) * 100, 1), "actual loss %": round((x.win == 0).mean() * 100, 1), "history loss %": round(x.p.mean() * 100, 1), "avg stake": round(x.stake.mean()), "actual $": round(x.net.sum(), 1), "expected $": round((x.stake * ((1 - x.p) / x.px - 1 - FEE * (1 - x.px))).sum(), 1), "1st half $": round(x[x.day < h].net.sum(), 1), "2nd half $": round(x[x.day >= h].net.sum(), 1)}
g = load("c61_updown_study.py"); S, H, feats, prob, fit = (g[k] for k in ("S", "H", "feats", "prob", "fit")); R = g["run"].__globals__
def fresh(W, Ls, wk=True): q = H[(H.W == W) & H.L.isin(Ls) & (H.yr >= 2025)]; return fit(feats(q), q.lose.values)
B60 = fresh(60, (2, 3, 5, 10, 15, 20, 30)); S["mz"] = S[["z30", "z4"]].min(axis=1)
def run(mask, lim, lo=0.0):
    T = S[mask].copy()
    if lo: T["pxs"] = [np.where(p > lo + 1e-9, p, 9.9) for p in T.pxs]
    R["S"] = T; x = g["run"](pd.Series(True, index=T.index), lim); R["S"] = S
    if len(x) and x.W.iloc[0] == 60: x["p"] = prob(feats(x.assign(wk=pd.to_datetime(x.day).dt.day_of_week >= 5)), B60)
    return x
hr = S.W == 60; print(f"##### c68 PART 1: HOURLY up-or-down, BTC and ETH, {S[hr].day.min()} .. {S[hr].day.max()}, {S[hr].cid.nunique()} windows")
print("\n=== 1.1 the leading side bought at ANY price up to the limit, by lead (moves on both measures) and minutes left ===")
print(pd.DataFrame([line(f"{a}-{b} min, {z:g}+ moves, <= {l}", run(hr & (S.L >= a) & (S.L <= b) & (S.mz >= z), l)) for a, b in ((2, 10), (10, 30)) for z in (1.5, 2, 2.5) for l in LIMS]).to_string(index=False))
print("\n=== 1.2 ONLY the dear prices: above 97.5c (a cheap price in these markets is a warning) ===")
print(pd.DataFrame([line(f"{a}-{b} min, {z:g}+ moves, {lo}-{l}", run(hr & (S.L >= a) & (S.L <= b) & (S.mz >= z), l, lo)) for a, b in ((2, 10), (10, 30), (2, 30)) for z in (1, 1.5, 2) for lo, l in ((.975, .985), (.975, .99), (.985, .995))]).to_string(index=False))
# ---- SOL/XRP 4-hour and daily
c = load("c65_updown_other_markets.py"); b4 = fresh(240, (30, 60, 120)); print("\n\n##### PART 2: 4-hour on SOL and XRP; daily on four coins. 30-120 min left, 1.5+ moves")
def t2(db, w, a, lim, k=1.5):
    x, _ = c["trades"](db, w, a, lim=lim, k=k)
    if x.empty: return x
    x = x.rename(columns={"price": "px"}); dd = pd.to_datetime(x.day); x["p"] = prob(feats(pd.DataFrame(dict(z30=x.mv30, z4=x.mv4, wk=dd.dt.day_of_week >= 5, eve=x.window == "20:00", L=x.left))), b4); return x
for nm, w, a in (("SOL/XRP 4-hour", [240], ["sol", "xrp"]), ("daily, four coins", [1440], ["btc", "eth", "sol", "xrp"])):
    X = {l: t2("updown_more.duckdb", w, a, l) for l in LIMS}; print(f"\n=== {nm} ==="); print(pd.DataFrame([line(f"<= {l}", x) for l, x in X.items()]).to_string(index=False)); key = lambda x: set(zip(x.coin, x.day, x.window)); b0 = key(X[.975])
    print("   extra windows only:"); print(pd.DataFrame([line(f"<= {l}", x[[k not in b0 for k in zip(x.coin, x.day, x.window)]]) for l, x in X.items() if l > .975]).to_string(index=False)); y = {l: t2("updown_more.duckdb", w, a, l, 2.5) for l in (.975, .985, .99)}; print("   2.5+ moves:"); print(pd.DataFrame([line(f"2.5+, <= {l}", x) for l, x in y.items()]).to_string(index=False))
# ---- above ladder
z = load("c60_above_second_dimension.py"); B = z["B"]; print(f"\n\n##### PART 3: the 'above' ladder, last hour before noon, order books {B.event_date.min()} .. {B.event_date.max()}")
def ab(m, lim):
    x = z["run"](m & (B.px <= lim)); return x.rename(columns={"event_date": "day"})
one = B.L <= 60; print(pd.DataFrame([line(f"{n}, <= {l}", ab(m, l)) for n, m in (("2+ moves on both (shadow rule)", one & (B.z >= 2) & (B.z4 >= 2)), ("2.5+ on both", one & (B.z >= 2.5) & (B.z4 >= 2.5)), ("3+ on both", one & (B.z >= 3) & (B.z4 >= 3)), ("1-2 hours left, 3+ on both", (B.L > 60) & (B.z >= 3) & (B.z4 >= 3))) for l in (.975, .98, .985, .99)]).to_string(index=False))
