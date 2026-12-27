#!/usr/bin/env python3
"""c69_dynamic_rule.py — distance and price limit that move with how quiet the market is NOW (asked 2026-12-27).

    python research/scripts/c69_dynamic_rule.py > research/data/c69_dynamic_rule.txt

The live rules measure distance in 30-day volatility. Does 'quiet' (weekend, US holiday, calm last 4 or 24 hours) make a nearer level as safe as a
2.25-move level on a normal day, and does the market still sell it at a price that pays?
PART 1 candles since 2020: loss rates by regime, and the distance that carries the SAME risk as 2.25 in each regime.
PART 2 the daily 'hit' rule on logged order books. PART 3 the 4-hour rule on real trades.
Every dynamic rule is CHOSEN with a loss model fitted on 2020-24 and its expected result is JUDGED with one fitted on 2025-26, so a rule cannot
confirm itself. 'quiet ratio' = volatility of the last 24 hours' (or 4 hours') minutes / the 30-day minute volatility.
"""
import contextlib, io, json, os, runpy, sqlite3, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
D = "research/data"; P = lambda n: os.path.join(D, n); NY = ZoneInfo("America/New_York"); FED = set(json.load(open("trader/fed_days.json"))["days"]); FEE = .01; CAP = 50.0; K = {}; A = []; HS = np.array([9, 7, 6, 5, 4, 3, 2])
HOL = {d.date() for d in USFederalHolidayCalendar().holidays("2019-12-01", "2027-02-01")} | {datetime(y, m, d).date() for y in range(2019, 2027) for m, d in ((12, 24), (12, 26), (12, 31))}
def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (y - p) - 1e-2 * b; H = (X * (p * (1 - p))[:, None]).T @ X + 1e-2 * np.eye(X.shape[1]); s = np.linalg.solve(H, g); b += s
        if np.abs(s).max() < 1e-6: break
    return b
prob = lambda X, b: 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
F = lambda z, r4, r24v, wk, hol, h: np.column_stack([np.ones(len(z)), np.log(z), z, np.log(r4), np.log(r24v), z * np.log(r4), z * np.log(r24v), wk, hol, np.log(h)])
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"): d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); t0 = int(k.open_ts.iloc[0]); n = (int(k.open_ts.iloc[-1]) - t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - t0) // 60; h, l, c = (np.full(n, np.nan) for _ in range(3)); h[i], l[i], c[i] = k.high.values, k.low.values, k.close.values; c = pd.Series(c).ffill(limit=5).values
    r2 = pd.Series(np.diff(np.log(c), prepend=np.nan) ** 2); v = {w: np.sqrt(r2.rolling(w, min_periods=int(w * .5)).mean().values) for w in (240, 1440, 43200)}
    at = lambda t, a=c, t0=t0, n=n: (lambda j: np.where((j >= 0) & (j < n), a[np.clip(j, 0, n - 1)], np.nan))((np.asarray(t, dtype="int64") - t0) // 60 - 1)
    # cm: midnight prices only: when Binance was offline at New York midnight (5 nights in 2020-21) use its last price before the outage; one missing price used to blank the 30-day volatility for a month (fixed 2026-12-27)
    d0 = datetime.fromtimestamp(t0, NY).date() + timedelta(days=1); dl = [d0 + timedelta(days=j) for j in range((datetime.fromtimestamp(t0 + 60 * n, NY).date() - d0).days + 1)]; mid = [int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]; cm = pd.Series(c).ffill(limit=400).values; sig = np.log(pd.Series(at(mid, cm), index=dl)).diff().rolling(30).std() * 100; K[asset] = dict(t0=t0, n=n, h=h, l=l, at=at, sig=sig, r4=v[240] / v[43200], r24=v[1440] / v[43200])
    for x, m in list(zip(dl, mid))[31:-1]:
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp())
        for H in HS:
            t = end - H * 3600; j0, j1 = (t - t0) // 60, (end - t0) // 60; s, s24 = float(at(t)), float(at(t - 86400))
            if j1 > n or not (s > 0 and s24 > 0 and sig[x] > 0): continue
            tm = sig[x] * np.sqrt(H / 24); A.append((asset, x, H, (s / s24 - 1) * 100, (np.nanmax(h[j0:j1]) / s - 1) * 100 / tm, (1 - np.nanmin(l[j0:j1]) / s) * 100 / tm, K[asset]["r4"][j0 - 1], K[asset]["r24"][j0 - 1], x.weekday() >= 5, x in HOL, tm))
A = pd.DataFrame(A, columns=["asset", "day", "H", "mv24", "up", "dn", "r4", "r24", "wk", "hol", "tm"]).dropna(); A = A[(A.r4 > 0) & (A.r24 > 0)]; A["yr"] = [d.year for d in A.day]
SIDE = {True: ("up", A.mv24.between(-4, 2)), False: ("dn", A.mv24 >= -2)}; Z = np.arange(1, 5.01, .25)
def model(up, m):
    col, cond = SIDE[up]; q = A[cond & m]; X = np.vstack([F(np.full(len(q), z), q.r4.values, q.r24.values, q.wk.values.astype(float), q.hol.values.astype(float), q.H.values) for z in Z]); return fit(X, np.concatenate([(q[col].values >= z).astype(float) for z in Z]))
OLD = {u: model(u, A.yr <= 2024) for u in (True, False)}; NEW = {u: model(u, A.yr >= 2025) for u in (True, False)}
q1, q2 = A.r24.quantile([1 / 3, 2 / 3])
REG = {"all days": A.H > 0, "weekend": A.wk, "weekday": ~A.wk, "US holiday (not weekend)": A.hol & ~A.wk, f"last 24h calm (ratio < {q1:.2f})": A.r24 < q1, "last 24h normal": A.r24.between(q1, q2), f"last 24h busy (ratio > {q2:.2f})": A.r24 > q2, "weekend and calm": A.wk & (A.r24 < q1), "weekend, not calm": A.wk & (A.r24 >= q1), "weekday and calm": ~A.wk & (A.r24 < q1), "weekday and busy": ~A.wk & (A.r24 > q2)}
def eqk(up, m, H, p0): col, cond = SIDE[up]; v = A[cond & m & (A.H == H)][col].values; return np.quantile(v, 1 - p0) if len(v) > 100 else np.nan
print(f"##### c69 PART 1: candles {A.day.min()} .. {A.day.max()}, BTC and ETH. % of levels touched, by how quiet the market is. Sell upside 9h left | sell downside 6h left")
rows = []; base = {u: (lambda c_: (A[c_[1] & (A.H == H)][c_[0]] >= 2.25).mean())(SIDE[u]) for u, H in ((True, 9), (False, 6))}
for n_, m in REG.items():
    o = {"regime": n_}
    for u, H, s in ((True, 9, "up"), (False, 6, "down")):
        col, cond = SIDE[u]; q = A[cond & m & (A.H == H)]; o[f"{s} n"] = len(q); o.update({f"{s} {z:g}": round((q[col] >= z).mean() * 100, 1) for z in (1.75, 2, 2.25, 2.75)}); o[f"{s}: same risk as 2.25"] = round(eqk(u, m, H, base[u]), 2)
    rows.append(o)
print(pd.DataFrame(rows).to_string(index=False)); print("\n   'same risk as 2.25' in 2025-26 only: " + "; ".join(f"{n_} up {eqk(True, m & (A.yr >= 2025), 9, base[True]):.2f} / down {eqk(False, m & (A.yr >= 2025), 6, base[False]):.2f}" for n_, m in REG.items() if n_ in ("weekend", "weekday") or "calm (" in n_ or "busy (" in n_))
for u, s in ((True, "up"), (False, "down")):
    col, cond = SIDE[u]; q = A[cond & (A.yr >= 2025)]; X = np.vstack([F(np.full(len(q), z), q.r4.values, q.r24.values, q.wk.values.astype(float), q.hol.values.astype(float), q.H.values) for z in Z]); y = np.concatenate([(q[col].values >= z) for z in Z]); p = prob(X, OLD[u]); g = pd.DataFrame({"p": p, "y": y}).groupby(pd.cut(p, [0, .01, .02, .03, .05, .1, .2]), observed=True); print(f"   2020-24 model on 2025-26, {s}: " + "; ".join(f"predicted {v_.p.mean() * 100:.1f}% actual {v_.y.mean() * 100:.1f}%" for _, v_ in g))
# ------------------------------------------------------------------ PART 2
con = sqlite3.connect(f"file:{P('books.sqlite')}?mode=ro", uri=True); B = pd.read_sql("SELECT ts, asset, event_date, direction, strike, spot, best_bid, bids_json FROM books WHERE family='hit' AND best_bid BETWEEN 0.008 AND 0.4 AND spot IS NOT NULL", con); con.close()
E = {e: int((datetime.fromisoformat(e).replace(tzinfo=NY) + timedelta(days=1)).timestamp()) for e in B.event_date.unique()}; B["end"] = B.event_date.map(E); B["hrs"] = (B.end - B.ts) / 3600; B["up"] = B.direction == "↑"; B["pct"] = np.where(B.up, B.strike / B.spot - 1, 1 - B.strike / B.spot) * 100; B = B[np.where(B.up, B.hrs.between(3, 9), B.hrs.between(2, 6)) & B.pct.between(1, 7)].copy()
for a_, k in K.items():
    m = B.asset == a_; j = np.clip((B.ts[m].values - k["t0"]) // 60 - 1, 0, k["n"] - 1); B.loc[m, "sig"] = B.event_date[m].map(lambda e: k["sig"].get(datetime.fromisoformat(e).date(), np.nan)).values; B.loc[m, "m24"] = (B.spot[m].values / k["at"](B.ts[m].values - 86400) - 1) * 100; B.loc[m, "r4"] = k["r4"][j]; B.loc[m, "r24"] = k["r24"][j]
TT = {}
for a_, e, up, st in B[["asset", "event_date", "up", "strike"]].drop_duplicates().itertuples(index=False):
    k = K[a_]; j0, j1 = (E[e] - 86400 - k["t0"]) // 60, (E[e] - k["t0"]) // 60; w = np.where((k["h"][j0:min(j1, k["n"])] >= st) if up else (k["l"][j0:min(j1, k["n"])] <= st))[0]; TT[(a_, e, up, st)] = (k["t0"] + 60 * (j0 + w[0]) if len(w) else np.inf) if j1 <= k["n"] else np.nan
B["tt"] = [TT[x] for x in zip(B.asset, B.event_date, B.up, B.strike)]; B = B[B.tt.notna() & (B.ts < B.tt) & np.where(B.up, B.m24.between(-4, 2) & ~B.event_date.isin(FED), B.m24 >= -2)].copy(); B["mv"] = B.pct / (B.sig * np.sqrt(B.hrs / 24)); B = B[B.mv >= 1].dropna(subset=["r4", "r24"]); B["no"] = 1 - B.best_bid; ed = pd.to_datetime(B.event_date); B["wk"] = ed.dt.day_of_week >= 5; B["hol"] = [d.date() in HOL for d in ed]
for u in (True, False):
    m = B.up == u; X = F(B.mv[m].values, B.r4[m].values, B.r24[m].values, B.wk[m].values.astype(float), B.hol[m].values.astype(float), B.hrs[m].values); B.loc[m, "p"] = prob(X, OLD[u]); B.loc[m, "pj"] = prob(X, NEW[u])
B = B.sort_values(["ts", "pct"]).reset_index(drop=True); floor = np.where(B.up, B.pct >= 3, B.pct >= 4); low = B.pct >= 1.5; Q = B.wk | B.hol; calm = B.r24 < q1; busy = B.r24 > q2; mv = B.mv.values
def run1(ok, lim=.975):
    lim = np.broadcast_to(np.asarray(lim, dtype=float), len(B)); q = B.assign(lim=lim)[np.asarray(ok) & (B.no.values <= lim + 1e-9)].groupby(["asset", "up", "event_date"], as_index=False).first(); o = []
    for r in q.itertuples():
        st = sh = 0.0
        for b, z in sorted(json.loads(r.bids_json), reverse=True):
            p = 1 - b
            if p > r.lim + 1e-9 or st >= CAP: break
            u = min(p * z, CAP - st); st += u; sh += u / p
        if st < 5: continue
        px = st / sh; f = sh * FEE * px * (1 - px); win = int(r.tt == np.inf); o.append(((r.asset, r.up, r.event_date), r.event_date, px, r.mv, r.pct, st, win, sh * win - st - f, r.pj, sh * (1 - r.pj) - st - f, r.wk or r.hol))
    return pd.DataFrame(o, columns=["key", "day", "px", "mv", "pct", "stake", "win", "net", "p", "ev", "q"])
def line(n, x, b=None):
    if x.empty: return {"rule": n, "trades": 0}
    o = {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "expected lost": round(x.p.sum(), 1), "avg price": round(x.px.mean(), 3), "moves": round(x.mv.median(), 2), "staked $": round(x.stake.sum()), "actual $": round(x.net.sum(), 1), "expected $": round(x.ev.sum(), 1), "per $ %": round(x.ev.sum() / x.stake.sum() * 100, 1)}
    if b is not None: e = x[~x.key.isin(b.key)]; o.update({"extra trades": len(e), "extra lost": int((e.win == 0).sum()), "extra: expected $": round(e.ev.sum(), 1), "dropped": int((~b.key.isin(x.key)).sum())})
    return o
C = {"LIVE: 2.25 always": (floor & (mv >= 2.25), .975),
     "weekend/holiday 2.0": (floor & (mv >= np.where(Q, 2.0, 2.25)), .975), "weekend/holiday 1.75": (floor & (mv >= np.where(Q, 1.75, 2.25)), .975), "weekend/holiday 1.75, % floor 1.5": (np.where(Q, low, floor) & (mv >= np.where(Q, 1.75, 2.25)), .975),
     "calm 24h 1.75": (floor & (mv >= np.where(calm, 1.75, 2.25)), .975), "calm 24h 1.75, % floor 1.5": (np.where(calm, low, floor) & (mv >= np.where(calm, 1.75, 2.25)), .975), "calm 1.75, busy 2.75": (floor & (mv >= np.where(calm, 1.75, np.where(busy, 2.75, 2.25))), .975), "busy 2.75 only (tightens)": (floor & (mv >= np.where(busy, 2.75, 2.25)), .975), "busy 3.0 only (tightens)": (floor & (mv >= np.where(busy, 3.0, 2.25)), .975),
     "weekend/holiday limit 98.5c": (floor & (mv >= 2.25), np.where(Q, .985, .975)), "calm limit 98.5c": (floor & (mv >= 2.25), np.where(calm, .985, .975)), "calm limit 99c": (floor & (mv >= 2.25), np.where(calm, .99, .975)),
     **{f"loss chance <= {x * 100:g}% (model)": (floor & (B.p.values <= x), .975) for x in (.02, .03, .04)}, **{f"loss chance <= {x * 100:g}%, % floor 1.5": (low & (B.p.values <= x), .975) for x in (.02, .03, .04)}, **{f"price pays {x * 100:g}%+ over the model's risk, up to 99c": (floor & (B.p.values <= .06), np.minimum(.99, (1 - B.p.values) / (1 + x))) for x in (.01, .02)}}
X = {n: run1(*a) for n, a in C.items()}; b0 = X["LIVE: 2.25 always"]; print(f"\n##### PART 2: daily 'hit' rule, real order books {B.event_date.min()} .. {B.event_date.max()} ({B.event_date.nunique()} days, {B[Q].event_date.nunique()} of them weekend or holiday), up to ${CAP:g}\n"); print(pd.DataFrame([line(n, x, b0) for n, x in X.items()]).to_string(index=False))
print("\n   the live rule itself, by regime: " + "; ".join(f"{n}: {len(x)} trades, {int((x.win == 0).sum())} lost, expected ${x.ev.sum():.0f}, avg price {x.px.mean():.3f}" for n, x in (("weekend/holiday", b0[b0.q]), ("other days", b0[~b0.q]))))
print("   what No costs for the NEAREST level past 2 moves inside the live % band (median over snapshots): " + "; ".join(f"{n} {B[m & floor & (B.mv >= 2)].groupby(['asset', 'up', 'ts']).no.first().median():.3f}" for n, m in (("weekend/holiday", Q), ("other days", ~Q), ("calm 24h", calm), ("normal", ~calm & ~busy), ("busy", busy))))
for n in ("calm 24h 1.75, % floor 1.5", "loss chance <= 3%, % floor 1.5"): x = X[n]; L = x[x.win == 0]; print(f"   losing trades, {n}: " + ("; ".join(f"{r.key[0]} {'up' if r.key[1] else 'down'} {r.day} at {r.px:.3f}, {r.mv:.2f} moves, {r.pct:.1f}%" for r in L.itertuples()) or "none"))
# ------------------------------------------------------------------ PART 3
sys.argv = ["c61"]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c61_updown_study.py")
S, run, H_, feats, prob2, fit2 = (g[x] for x in ("S", "run", "H", "feats", "prob", "fit")); q = H_[(H_.W == 240) & H_.L.isin([30, 60, 120]) & (H_.yr >= 2025)]; b25 = fit2(feats(q), q.lose.values); W4 = (S.W == 240) & (S.L >= 30); dd = pd.to_datetime(S.day); Q4 = (dd.dt.day_of_week >= 5) | np.array([d.date() in HOL for d in dd]); rt = S.z30 / S.z4; c4, b4 = rt < .8, rt > 1.25; mz = S[["z30", "z4"]].min(axis=1)
def run2(ok, lim=.975):
    T = S[W4 & ok].copy(); L = np.broadcast_to(np.asarray(lim, dtype=float), len(S))[(W4 & ok).values]; T["pxs"] = [np.where(p <= l + 1e-9, p, 9.9) for p, l in zip(T.pxs, L)]; R = run.__globals__; R["S"] = T; x = run(pd.Series(True, index=T.index), .996); R["S"] = S
    x["p"] = prob2(feats(x.assign(wk=pd.to_datetime(x.day).dt.day_of_week >= 5)), b25); x["ev"] = x.stake * ((1 - x.p) / x.px - 1 - FEE * (1 - x.px)); x["key"] = x.cid; x["mv"] = x[["z30", "z4"]].min(axis=1); return x
C4 = {"LIVE: 1.5 on both": (mz >= 1.5, .975), "weekend/holiday 1.25": (mz >= np.where(Q4, 1.25, 1.5), .975), "weekend/holiday 1.0": (mz >= np.where(Q4, 1.0, 1.5), .975), "calm 4h: 1.0 on the 30-day measure": ((S.z4 >= 1.5) & (S.z30 >= np.where(c4, 1.0, 1.5)), .975), "calm 4h: 1.25": ((S.z4 >= 1.5) & (S.z30 >= np.where(c4, 1.25, 1.5)), .975), "busy 4h 2.0 (tightens)": (mz >= np.where(b4, 2.0, 1.5), .975), "weekend/holiday limit 98.5c": (mz >= 1.5, np.where(Q4, .985, .975)), "calm limit 98.5c": (mz >= 1.5, np.where(c4, .985, .975)), **{f"loss chance <= {x * 100:g}% (model)": ((S.p <= x), .975) for x in (.02, .03, .04, .05)}}
Y = {n: run2(*a) for n, a in C4.items()}; print(f"\n##### PART 3: 4-hour rule, BTC and ETH, real trades {S[S.W == 240].day.min()} .. {S[S.W == 240].day.max()}\n"); print(pd.DataFrame([line(n, x, Y["LIVE: 1.5 on both"]) for n, x in Y.items()]).to_string(index=False))
# ------------------------------------------------------------------ PART 4
print("\n##### PART 4: which evening? % of levels at 2.25+ moves touched (cases), by event day. Sell upside 9h left | sell downside 6h left, all years / 2025-26; and the live rule's shadow trades"); r = []
dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; A["dow"] = [d.weekday() for d in A.day]; bd = pd.to_datetime(b0.day).dt.day_of_week
for i, n in enumerate(dn):
    o = {"day": n}
    for u, H in ((True, 9), (False, 6)):
        col, cond = SIDE[u]
        for y, l in ((0, "all"), (2025, "25-26")): q = A[cond & (A.H == H) & (A.dow == i) & (A.yr >= y)]; o[f"{'up' if u else 'down'} {l}"] = f"{(q[col] >= 2.25).mean() * 100:.1f} ({int((q[col] >= 2.25).sum())}/{len(q)})"
    x = b0[bd == i]; o.update({"shadow trades": len(x), "avg price": round(x.px.mean(), 3) if len(x) else None, "expected $": round(x.ev.sum(), 1)}); r.append(o)
print(pd.DataFrame(r).to_string(index=False)); q = A[(A.H == 6)]; print("   typical size of the 18:00-24:00 move against the 30-day measure (1.00 = as assumed): " + "; ".join(f"{n} {np.median(np.maximum(q[q.dow == i].up, q[q.dow == i].dn)) / np.median(np.maximum(q.up, q.dn)):.2f}" for i, n in enumerate(dn)))
