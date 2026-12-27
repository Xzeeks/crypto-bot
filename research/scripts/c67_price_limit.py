#!/usr/bin/env python3
"""c67_price_limit.py — paying more than 97.5c on the two live rules, flat or only for safer bets (asked 2026-12-27).

    python research/scripts/c67_price_limit.py > research/data/c67_price_limit.txt

PART 1 the daily "hit" rule on the logged order books. PART 2 the 4-hour up-or-down rule on real taker trades (c61's fills).
Expected results use loss rates from candles: for a hit trade, how often since 2020 (and in 2025-26) a level the same number of typical moves away with
the same time left was touched, on days that met the rule's 24h condition; for the 4-hour rule c61's loss models. A win at price p pays 1/p - 1.
"""
import contextlib, io, json, os, runpy, sqlite3, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
D = "research/data"; P = lambda n: os.path.join(D, n); NY = ZoneInfo("America/New_York"); FED = set(json.load(open("trader/fed_days.json"))["days"]); FEE = .01; CAP = 50.0; K = {}; A = []
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"): d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); t0 = int(k.open_ts.iloc[0]); n = (int(k.open_ts.iloc[-1]) - t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - t0) // 60; h, l, c = (np.full(n, np.nan) for _ in range(3)); h[i], l[i], c[i] = k.high.values, k.low.values, k.close.values; c = pd.Series(c).ffill(limit=5).values
    at = lambda t, c=c, t0=t0, n=n: (lambda j: np.where((j >= 0) & (j < n), c[np.clip(j, 0, n - 1)], np.nan))((np.asarray(t, dtype="int64") - t0) // 60 - 1)
    # cm: midnight prices only: when Binance was offline at New York midnight (5 nights in 2020-21) use its last price before the outage; one missing price used to blank the 30-day volatility for a month (fixed 2026-12-27)
    d0 = datetime.fromtimestamp(t0, NY).date() + timedelta(days=1); dl = [d0 + timedelta(days=j) for j in range((datetime.fromtimestamp(t0 + 60 * n, NY).date() - d0).days + 1)]; mid = [int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]; cm = pd.Series(c).ffill(limit=400).values; sig = np.log(pd.Series(at(mid, cm), index=dl)).diff().rolling(30).std() * 100; K[asset] = dict(t0=t0, n=n, h=h, l=l, at=at, sig=sig)
    for x, m in list(zip(dl, mid))[31:-1]:
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp())
        for H in (9, 7, 6, 5, 4, 3, 2):
            t = end - H * 3600; j0, j1 = (t - t0) // 60, (end - t0) // 60; s, s24 = float(at(t)), float(at(t - 86400))
            if j1 > n or not (s > 0 and s24 > 0 and sig[x] > 0): continue
            tm = sig[x] * np.sqrt(H / 24); A.append((H, x.year, (s / s24 - 1) * 100, (np.nanmax(h[j0:j1]) / s - 1) * 100 / tm, (1 - np.nanmin(l[j0:j1]) / s) * 100 / tm))
A = pd.DataFrame(A, columns=["H", "yr", "r24", "up", "dn"]); HS = np.array([9, 7, 6, 5, 4, 3, 2]); G = {(H, u, y): np.sort((q.up if u else q.dn).values) for H in HS for u in (True, False) for y in (0, 2025) for q in [A[(A.H == H) & (A.yr >= y) & (A.r24.between(-4, 2) if u else A.r24 >= -2)]]}
def lr(up, hrs, z, y=0): v = G[(HS[np.argmin(np.abs(HS - hrs))], up, y)]; return (len(v) - np.searchsorted(v, z)) / len(v)
print("##### c67 PART 1: daily 'hit' rule. Long-run % of levels touched, by typical moves away (2020 onward | 2025-26), and the price at which that breaks even")
print(pd.DataFrame([{"moves away": z, **{f"{nm} {H}h left": f"{lr(u, H, z) * 100:.1f} | {lr(u, H, z, 2025) * 100:.1f}" for nm, u, Hs in (("up", True, (9, 6, 3)), ("down", False, (6, 4, 2))) for H in Hs}} for z in (2.25, 2.5, 3, 3.5, 4, 5)]).to_string(index=False))
con = sqlite3.connect(f"file:{P('books.sqlite')}?mode=ro", uri=True); B = pd.read_sql("SELECT ts, asset, event_date, direction, strike, spot, best_bid, bids_json FROM books WHERE family='hit' AND best_bid IS NOT NULL AND spot IS NOT NULL", con); con.close()
E = {e: int((datetime.fromisoformat(e).replace(tzinfo=NY) + timedelta(days=1)).timestamp()) for e in B.event_date.unique()}; B["end"] = B.event_date.map(E); B["hrs"] = (B.end - B.ts) / 3600; B = B[B.hrs.between(2, 9)].copy(); B["up"] = B.direction == "↑"; B["pct"] = np.where(B.up, B.strike / B.spot - 1, 1 - B.strike / B.spot) * 100; B = B[np.where(B.up, B.hrs.between(3, 9) & B.pct.between(3, 7), B.hrs.between(2, 6) & B.pct.between(4, 7))].copy()
for a_, k in K.items():
    m = B.asset == a_; B.loc[m, "sig"] = B.event_date[m].map(lambda e: k["sig"].get(datetime.fromisoformat(e).date(), np.nan)).values; B.loc[m, "r24"] = (B.spot[m].values / k["at"](B.ts[m].values - 86400) - 1) * 100
TT = {}
for a_, e, up, st in B[["asset", "event_date", "up", "strike"]].drop_duplicates().itertuples(index=False):
    k = K[a_]; j0, j1 = (E[e] - 86400 - k["t0"]) // 60, (E[e] - k["t0"]) // 60; w = np.where((k["h"][j0:min(j1, k["n"])] >= st) if up else (k["l"][j0:min(j1, k["n"])] <= st))[0]; TT[(a_, e, up, st)] = (k["t0"] + 60 * (j0 + w[0]) if len(w) else np.inf) if j1 <= k["n"] else np.nan
B["tt"] = [TT[x] for x in zip(B.asset, B.event_date, B.up, B.strike)]; B = B[B.tt.notna() & (B.ts < B.tt) & np.where(B.up, B.r24.between(-4, 2) & ~B.event_date.isin(FED), B.r24 >= -2)].copy(); B["mv"] = B.pct / (B.sig * np.sqrt(B.hrs / 24)); B["no"] = 1 - B.best_bid; B = B[B.mv >= 2.25].sort_values(["ts", "pct"]); nd = B.event_date.nunique()
def limit(tiers, mv): r = np.zeros(len(mv)); [r.__setitem__(mv >= z, np.maximum(r[mv >= z], p)) for z, p in tiers]; return r
def run1(tiers):
    q = B.assign(lim=limit(tiers, B.mv.values)); q = q[q.no <= q.lim + 1e-9].groupby(["asset", "up", "event_date"], as_index=False).first(); o = []
    for r in q.itertuples():
        st = sh = 0.0
        for b, z in sorted(json.loads(r.bids_json), reverse=True):
            p = 1 - b
            if p > r.lim + 1e-9 or st >= CAP: break
            u = min(p * z, CAP - st); st += u; sh += u / p
        if st < 5: continue
        px = st / sh; win = int(r.tt == np.inf); f = sh * FEE * px * (1 - px); o.append(((r.asset, r.up, r.event_date), r.event_date, px, r.mv, st, win, sh * win - st - f, sh * (1 - lr(r.up, r.hrs, r.mv)) - st - f, sh * (1 - lr(r.up, r.hrs, r.mv, 2025)) - st - f, lr(r.up, r.hrs, r.mv), lr(r.up, r.hrs, r.mv, 2025)))
    return pd.DataFrame(o, columns=["key", "day", "px", "mv", "stake", "win", "net", "ev", "ev25", "p", "p25"])
def line(n, x):
    if x.empty: return {"limit": n, "trades": 0}
    return {"limit": n, "trades": len(x), "lost": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 4), "wins to cover 1 loss": round(1 / (1 / x.px.mean() - 1)), "break-even loss %": round((1 - x.px.mean()) * 100, 1), "history loss % all": round(x.p.mean() * 100, 1), "25-26": round(x.p25.mean() * 100, 1), "staked $": round(x.stake.sum()), "actual $": round(x.net.sum(), 1), "expected $ all": round(x.ev.sum(), 1), "expected $ 25-26": round(x.ev25.sum(), 1)}
RULES = [("97.5c (live)", [(2.25, .975)]), ("98c", [(2.25, .98)]), ("98.5c", [(2.25, .985)]), ("99c", [(2.25, .99)]), ("99.5c", [(2.25, .995)]), ("97.5c; 98.5c at 3+ moves", [(2.25, .975), (3, .985)]), ("97.5c; 99c at 3.5+ moves", [(2.25, .975), (3.5, .99)]), ("97.5c; 98.5c at 3+; 99c at 4+", [(2.25, .975), (3, .985), (4, .99)]), ("97.5c; 99.5c at 5+", [(2.25, .975), (5, .995)])]
X = {n: run1(t) for n, t in RULES}; print(f"\n=== 1.1 real order books, {B.event_date.min()} .. {B.event_date.max()} ({nd} event-days with a far enough level), up to $50 a trade ==="); print(pd.DataFrame([line(n, x) for n, x in X.items()]).to_string(index=False))
b0 = X["97.5c (live)"]; print("\n=== 1.2 only the EXTRA trades (asset, side and day the live limit did not trade) | what happened to the trades both take ==="); r = []
for n, x in list(X.items())[1:]:
    e = x[~x.key.isin(b0.key)]; s = x[x.key.isin(b0.key)]; d = line(n, e); d["shared trades: expected $ change"] = round(s.ev25.sum() - b0[b0.key.isin(s.key)].ev25.sum(), 1); r.append(d)
print(pd.DataFrame(r).to_string(index=False))
# ------------------------------------------------------------------ PART 2
sys.argv = ["c61"]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c61_updown_study.py")
S, run, H_, feats, prob, fit = (g[x] for x in ("S", "run", "H", "feats", "prob", "fit")); q = H_[(H_.W == 240) & H_.L.isin([30, 60, 120]) & (H_.yr >= 2025)]; b25 = fit(feats(q), q.lose.values); S["mz"] = S[["z30", "z4"]].min(axis=1); base = (S.W == 240) & (S.L >= 30) & (S.mz >= 1.5)
def run2(tiers):
    # one limit per minute: first minute at which the price is within the limit its lead allows
    out = []; lim = limit(tiers, S.mz.values); keep = {x: S.pxs[x] for x in S.index[base]}
    T = S[base].copy(); T["lim"] = lim[base.values]; T["pxs"] = [np.where(p <= l + 1e-9, p, 9.9) for p, l in zip(T.pxs, T.lim)]; g["run"].__globals__["S"] = T; x = run(pd.Series(True, index=T.index), .996); g["run"].__globals__["S"] = S
    if x.empty: return x
    x["p25"] = prob(feats(x.assign(wk=pd.to_datetime(x.day).dt.day_of_week >= 5)), b25); x["key"] = x.cid; x["ev25"] = x.stake * ((1 - x.p25) / x.px - 1 - FEE * (1 - x.px)); return x
R2 = [("97.5c (live)", [(1.5, .975)]), ("98c", [(1.5, .98)]), ("98.5c", [(1.5, .985)]), ("99c", [(1.5, .99)]), ("99.5c", [(1.5, .995)]), ("97.5c; 98.5c at 2+ moves", [(1.5, .975), (2, .985)]), ("97.5c; 99c at 2+", [(1.5, .975), (2, .99)]), ("97.5c; 99c at 2.5+", [(1.5, .975), (2.5, .99)]), ("97.5c; 98.5c at 2+; 99c at 2.5+; 99.5c at 3+", [(1.5, .975), (2, .985), (2.5, .99), (3, .995)])]
Y = {n: run2(t) for n, t in R2}; print(f"\n##### PART 2: 4-hour up-or-down, BTC and ETH, real trades {S[S.W == 240].day.min()} .. {S[S.W == 240].day.max()}, up to $50 a window ({S[S.W == 240].cid.nunique()} windows)"); print(pd.DataFrame([line(n, x) for n, x in Y.items()]).to_string(index=False))
b0 = Y["97.5c (live)"]; print("\n=== 2.2 only the EXTRA windows | the shared ones ==="); r = []
for n, x in list(Y.items())[1:]: e = x[~x.key.isin(b0.key)]; s = x[x.key.isin(b0.key)]; d = line(n, e); d["shared trades: expected $ change"] = round(s.ev25.sum() - b0[b0.key.isin(s.key)].ev25.sum(), 1); r.append(d)
print(pd.DataFrame(r).to_string(index=False))
# quiet days
print("\n##### PART 3: quiet days. Nights (hit) / days (4-hour) on which the live limit found NOTHING: how many would each limit have filled?")
dn = set(B.event_date) - set(X["97.5c (live)"].day); d4 = set(S[S.W == 240].day) - set(Y["97.5c (live)"].day); print(f"hit: {len(dn)} of {nd} nights empty -> " + "; ".join(f"{n}: {len(set(x.day) & dn)}" for n, x in list(X.items())[1:])); print(f"4-hour: {len(d4)} of {S[S.W == 240].day.nunique()} days empty -> " + "; ".join(f"{n}: {len(set(x.day) & d4)}" for n, x in list(Y.items())[1:]))
