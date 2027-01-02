#!/usr/bin/env python3
"""c86_next_live_candidates.py — which paper strategy, if any, is ready for real money? (asked 2027-01-02)
    python research/scripts/c86_next_live_candidates.py > research/data/c86_next_live_candidates.txt
PART 1  the live 'hit' rule on Solana and XRP with the order books logged since 22 December (books_alts.sqlite), through trader/core.py itself, next to BTC and ETH on the same days:
        what was really on offer, at $25 and $50 a trade.
PART 2  the monthly Solana / XRP rule (c49): how often would its bets have been hit since 2020, from hourly candles? For every month, coin and direction, one bet at the first hour with
        1-15 days left at which a level exactly k moves away qualifies (7-day move under +3% toward it); break-even is about 5% at the prices paid. How badly do bets lose together?"""
import json, math, os, sqlite3, sys
from datetime import date, datetime, timedelta
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd()); import trader.core as core
from trader.core import Engine, NY, load_day_moves, load_fed_days, load_min_moves, midnight
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200); D = "research/data/"; PRE = {"solana": "sol", "xrp": "xrp", "bitcoin": "btc", "ethereum": "eth"}; core.SHORT.update(solana="SOL", xrp="XRP"); FEE = .01
class Hist:
    def __init__(s):
        s.k, s.r = {}, {}
        for a, p in PRE.items():
            d = duckdb.connect(D + f"{p}_hit.duckdb", read_only=True); k = d.execute("SELECT open_ts, high, low, close FROM klines ORDER BY 1").df(); d.close(); t = k.open_ts.values.astype("int64"); s.k[a] = (t, k.high.values, k.low.values, dict(zip(t, k.close.values))); f0, f1 = (datetime.fromtimestamp(x, NY).date() for x in (t[0], t[-1])); dl = [f0 + timedelta(days=i + 1) for i in range((f1 - f0).days)]; dc = pd.Series({x: s.k[a][3].get(midnight(x.isoformat()), np.nan) for x in dl}).ffill(); s.r[a] = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100
    def close_at(s, a, m): return s.k[a][3].get(int(m))
    def touched(s, a, d, k, ws, ts): t, h, l, _ = s.k[a]; i, j = np.searchsorted(t, int(ws)), np.searchsorted(t, int(ts) - 60, side="right"); return j > i and bool((h[i:j] >= k).any() if d == "↑" else (l[i:j] <= k).any())
    def above_avg(s, a, d): return None
    def rv(s, a, d): v = s.r[a].get(d, np.nan); return None if v != v else float(v)
H = Hist(); out = []
for a, db in (("solana", "books_alts.sqlite"), ("xrp", "books_alts.sqlite"), ("bitcoin", "books.sqlite"), ("ethereum", "books.sqlite")):
    c = sqlite3.connect(f"file:{D + db}?mode=ro", uri=True); ws = {(e, d, float(k)): max(midnight(e), cr or 0) for e, d, k, cr in c.execute("SELECT event_date, direction, strike, created_ts FROM markets WHERE asset=? AND family='hit'", (a,))}; b = pd.read_sql("SELECT ts, family, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json FROM books WHERE asset=? AND family='hit' AND event_date BETWEEN '2026-12-22' AND '2027-01-01' ORDER BY ts", c, params=(a,)); c.close()
    b = b[pd.to_datetime(b.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.hour >= 14]; b["best_bid"] = b.best_bid.astype(object).where(b.best_bid.notna(), None); b["best_ask"] = b.best_ask.astype(object).where(b.best_ask.notna(), None)
    for cap in (25., 50.):
        e = Engine(H, cap, 5.0, load_fed_days(), {"sellDn", "sellUp"}, load_min_moves(), load_day_moves()); done = set()
        for ts, g in b.groupby("ts"):
            rows = g.to_dict("records")
            for r in rows: r["window_start"] = ws.get((r["event_date"], r["direction"], float(r["strike"])), midnight(r["event_date"]))
            for i in e.candidates(a, rows, int(ts)):
                if i["cap_key"] in done: continue
                done.add(i["cap_key"]); m0, m1 = midnight(i["event_date"]), midnight((date.fromisoformat(i["event_date"]) + timedelta(days=1)).isoformat()); i["win"] = float(not H.touched(a, i["direction"], i["strike"], m0, m1 + 60)); i["cap"] = cap; i["full"] = i["cost"] >= cap * .99; out.append(i)
T = pd.DataFrame(out); T["net"] = T.cost * (T.win / T.vwap - 1) - T.shares * FEE * T.vwap * (1 - T.vwap); print("##### c86 PART 1: the live 'hit' rule on real order books, 22 December - 1 January (11 evenings)"); rows = []
for (a, cap), q in T.groupby(["asset", "cap"]): rows.append({"coin": a, "$ a trade": cap, "trades": len(q), "lost": int((q.win == 0).sum()), "avg price": round(q.vwap.mean(), 3), "filled in full": f"{q.full.sum()}/{len(q)}", "average fill $": round(q.cost.mean(), 1), "net $": round(q.net.sum(), 2), "per $ %": round(q.net.sum() / q.cost.sum() * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False)); q = T[(T.cap == 50) & T.asset.isin(["solana", "xrp"])].copy(); q["at"] = [datetime.fromtimestamp(x, NY).strftime("%m-%d %H:%M") for x in q.ts]; print("\nSOL and XRP trades at $50:"); print(q[["cell", "at", "direction", "strike", "pct", "moves", "hours", "best_px", "vwap", "cost", "win", "net"]].round(3).to_string(index=False))
print("\n##### PART 2: the monthly rule's bets since 2020, hourly candles"); R = []
for a, p in PRE.items():
    d = duckdb.connect(D + f"{p}_hourly.duckdb", read_only=True); k = d.execute("SELECT open_ts, high, low, close FROM klines ORDER BY 1").df(); d.close(); t = k.open_ts.values.astype("int64"); lo0 = t[0]; n = (t[-1] - t[0]) // 3600 + 1; h, l, c = (np.full(n, np.nan) for _ in range(3)); i = (t - lo0) // 3600; h[i], l[i], c[i] = k.high, k.low, k.close; c = pd.Series(c).ffill().values; dl = [datetime.fromtimestamp(lo0, NY).date() + timedelta(days=j + 1) for j in range(n // 24 - 1)]; mid = np.array([midnight(x.isoformat()) for x in dl]); sg = (np.log(pd.Series(c[(mid - lo0) // 3600 - 1], index=dl)).diff().rolling(30).std() * 100).to_dict()
    for y in range(2020, 2027):
        for mo in range(1, 13):
            end = midnight(date(y + mo // 12, mo % 12 + 1, 1).isoformat()); e1 = (end - lo0) // 3600
            if e1 > n or end - 15 * 86400 < lo0 + 40 * 86400: continue
            for up in (True, False):
                for K in (2.0, 2.25, 2.5, 3.0):
                    for T_ in range(int(end - 15 * 86400), int(end - 86400) + 1, 3600):
                        j = (T_ - lo0) // 3600; s = c[j - 1]; v = sg.get(datetime.fromtimestamp(T_, NY).date(), np.nan); w = (s / c[j - 1 - 168] - 1) * 100 * (1 if up else -1)
                        if not v > 0 or w >= 3: continue
                        f = K * v * math.sqrt((end - T_) / 86400) / 100; x = s * (1 + f) if up else s * (1 - f); hit = (np.nanmax(h[j:e1]) >= x) if up else (np.nanmin(l[j:e1]) <= x); R.append((a, y, mo, up, K, (end - T_) / 86400, hit)); break
R = pd.DataFrame(R, columns="coin y mo up K left hit".split()); z = R.pivot_table(index=["coin", "up"], columns="K", values="hit", aggfunc=["mean", "sum", "size"]); rows = []
for a in PRE:
    for u, nm in ((True, "won't reach"), (False, "won't dip"), (None, "both")):
        o = {"coin": a, "side": nm}
        for K in (2.0, 2.25, 2.5, 3.0): q = R[(R.coin == a) & (R.K == K) & ((R.up == u) if u is not None else True)]; o[f"{K:g} moves"] = f"{q.hit.mean() * 100:.1f}% ({int(q.hit.sum())}/{len(q)})"
        rows.append(o)
print("% of bets hit before the month ended (one bet per month, coin and direction; about 5% is break-even):"); print(pd.DataFrame(rows).to_string(index=False)); q = R[(R.K == 2) & R.coin.isin(["solana", "xrp"])]; print("\nSOL and XRP, 2 moves, by year: " + "; ".join(f"{y}: {v.hit.mean() * 100:.0f}% ({int(v.hit.sum())}/{len(v)})" for y, v in q.groupby("y"))); m = q.groupby(["y", "mo"]).hit.agg(["sum", "size"]); print("months by how many of the 4 bets were hit: " + ", ".join(f"{k} hit: {v} months" for k, v in m["sum"].value_counts().sort_index().items())); pv = q.pivot_table(index=["y", "mo", "up"], columns="coin", values="hit", aggfunc="first").dropna(); print(f"when one coin's bet was hit, the other's in the same direction was too: {((pv.solana == 1) & (pv.xrp == 1)).sum()} of {((pv.solana == 1) | (pv.xrp == 1)).sum()} cases"); print("SOL+XRP together by distance: " + "; ".join(f"{K:g} moves {v.hit.mean() * 100:.1f}%" for K, v in R[R.coin.isin(["solana", "xrp"])].groupby("K")))
