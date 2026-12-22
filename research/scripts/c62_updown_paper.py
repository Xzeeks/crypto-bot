#!/usr/bin/env python3
"""c62_updown_paper.py — PAPER candidate on the 4-hour "Up or Down" markets (BTC, ETH), frozen 2026-12-23 after c61_updown_study.py.

    python research/scripts/c62_updown_paper.py [--data-dir research/data] > research/data/c62_updown_paper.txt

THE RULE (do not edit after the freeze; a changed rule is a new candidate): with 30-120 minutes left in a 4-hour window, buy the side that is
leading when its lead is at least 1.5 typical moves for the time left on BOTH the 30-day and the last-240-minutes volatility, at 0.975 or less.
One trade per window, the first minute that qualifies, up to $50, held to the end. No orders are placed.
Lead = the last finished Binance minute against the opening price ((high+low+close)/3 of the minute before the window opened, the stand-in for the
60-second Chainlink average the market settles on; c61: it matched 99-100% of results).
BOOK 1 fills at real taker BUYS of the leading side printed 15-75 seconds after the minute mark (updown.duckdb, c59), never more than printed.
BOOK 2 (once the droplet's updown_logger has data) fills by walking the logged order book, one snapshot after the signal: this one shows the size on offer.
Expected losses come from c61's loss model (fitted on 2020-24 candles, frozen here).
"""
import argparse, json, math, os, sqlite3
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
R = dict(left=(30, 120), k=1.5, limit=0.975, cap=50.0, delay=15, span=60, fee=0.01, frozen="2026-12-23", coef=[-1.582734, -0.291154, -0.283241, -0.167624, -1.170186, -0.170716, -0.339977, 0.278742, -0.019051])
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n)
def loss(z30, z4, wk, eve, L):
    z30, z4 = min(max(z30, .02), 12), min(max(z4, .02), 12); v = (1, math.log(z30), math.log(z4), z30, z4, wk, eve, math.log(L), math.log(L) ** 2); return 1 / (1 + math.exp(-sum(c * x for c, x in zip(R["coef"], v))))
class Px:
    """Minute candles of one asset on a full grid."""
    def __init__(s, pre):
        parts = []
        for n in (f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
        k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60
        c = np.full(s.n, np.nan); c[i] = k.close.values; ty = np.full(s.n, np.nan); ty[i] = (k.high.values + k.low.values + k.close.values) / 3; s.c = pd.Series(c).ffill(limit=2).values; s.ty = pd.Series(ty).ffill(limit=2).values
        r2 = pd.Series(np.diff(np.log(s.c), prepend=np.nan) ** 2); s.s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s.s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values)
    def signal(s, w0, w1, t):
        """(leading side is Up, z30, z4, minutes left, lead %) from candles finished by t, or None."""
        i0, j = (int(w0) - s.t0) // 60 - 1, (int(t) - s.t0) // 60 - 1; L = (w1 - t) / 60
        if i0 < 0 or j >= s.n or L <= 0: return None
        mv = math.log(s.c[j] / s.ty[i0]) if s.c[j] > 0 and s.ty[i0] > 0 else 0.0
        if mv == 0 or not (s.s30[j] > 0 and s.s4[j] > 0): return None
        return mv > 0, abs(mv) / (s.s30[j] * math.sqrt(L)), abs(mv) / (s.s4[j] * math.sqrt(L)), L, abs(mv) * 100
ok = lambda g: g is not None and R["left"][0] <= g[3] <= R["left"][1] and g[1] >= R["k"] and g[2] >= R["k"]
K = {x: Px(x) for x in ("btc", "eth")}
def row(m, g, px, stake, shares, **kw):
    ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); p = loss(g[1], g[2], float(ny.day_of_week >= 5), float(ny.hour == 20), g[3]); fee = shares * R["fee"] * px * (1 - px); win = None if m.outcome is None or m.outcome != m.outcome else int(m.outcome == g[0])
    return dict(asset=m.asset.upper(), day=ny.strftime("%Y-%m-%d"), window=ny.strftime("%H:00"), side="Up" if g[0] else "Down", left=round(g[3]), lead_pct=round(g[4], 2), mv30=round(g[1], 2), mv4=round(g[2], 2), price=round(px, 4), stake=stake, exp_loss=p, win=win, net=None if win is None else shares * win - stake - fee, exp_net=shares * (1 - p) - stake - fee, **kw)
def take(levels):
    st = sh = 0.0
    for p, z in levels:
        if p > R["limit"] + 1e-9 or p <= 0: continue
        u = min(p * z, R["cap"] - st)
        if u <= 1e-9: break
        st += u; sh += u / p
    return st, sh
con = duckdb.connect(P("updown.duckdb"), read_only=True); M = con.execute("SELECT * FROM markets WHERE win_min = 240 AND outcome IS NOT NULL ORDER BY t0, asset").df(); F = con.execute("SELECT f.condition_id, f.ts, f.price, f.size, f.label FROM fills f JOIN markets m USING (condition_id) WHERE f.side = 'BUY' AND m.win_min = 240 ORDER BY f.condition_id, f.ts").df(); con.close()
FG = {c: (g.ts.values, g.price.values, g["size"].values, (g.label == "Up").values) for c, g in F.groupby("condition_id")}; T1, nocandle = [], 0
for m in M.itertuples():
    if (int(m.t1) - K[m.asset].t0) // 60 > K[m.asset].n: nocandle += 1; continue
    if m.condition_id not in FG: continue
    ts, px, sz, up = FG[m.condition_id]
    for L in range(R["left"][1], R["left"][0] - 1, -1):
        t = m.t1 - L * 60; g = K[m.asset].signal(m.t0, m.t1, t)
        if not ok(g): continue
        i, j = np.searchsorted(ts, t + R["delay"]), np.searchsorted(ts, t + R["delay"] + R["span"]); w = up[i:j] == g[0]; st, sh = take(zip(px[i:j][w], sz[i:j][w]))
        if st >= 5: T1.append(row(m, g, st / sh, st, sh)); break
def summary(T):
    fw = T.day > R["frozen"]; rows = []
    for lab, q in (("before the freeze (used to pick the rule)", T[~fw]), (f"FORWARD (after {R['frozen']})", T[fw]), ("  forward, 08:00 window", T[fw & (T.window == "08:00")]), ("  forward, all other windows", T[fw & (T.window != "08:00")]), ("  forward, BTC", T[fw & (T.asset == "BTC")]), ("  forward, ETH", T[fw & (T.asset == "ETH")])):
        q = q[q.net.notna()]
        if q.empty: rows.append({"book": lab, "trades": 0}); continue
        d = q.groupby("day").net.sum(); rows.append({"book": lab, "trades": len(q), "lost": int((q.win == 0).sum()), "expected lost": round(q.exp_loss.sum(), 1), "avg price": round(q.price.mean(), 4), "avg stake $": round(q.stake.mean()), "net $": round(q.net.sum(), 2), "net/$ %": round(q.net.sum() / q.stake.sum() * 100, 2), "expected net $": round(q.exp_net.sum(), 2), "days": len(d), "worst day $": round(d.min(), 2)})
    return pd.DataFrame(rows).to_string(index=False)
print(f"##### c62 4-hour up-or-down PAPER candidate, frozen {R['frozen']}. No orders are placed.")
print(f"rule: {R['left'][0]}-{R['left'][1]} min left, leading side {R['k']:g}+ typical moves ahead on both measures, {R['limit']} or less, ${R['cap']:g} a window. Break-even is about one loss in 21. The 08:00 New York window is the risky one (c61).")
print(f"\n=== BOOK 1: filled at real trades printed {R['delay']}-{R['delay'] + R['span']} seconds after the signal. {len(M)} windows, {pd.Timestamp(int(M.t0.min()), unit='s').date()} .. {pd.Timestamp(int(M.t1.max()), unit='s').date()}" + (f"; {nocandle} newest left out until their candles are in" if nocandle else "") + " ===")
T1 = pd.DataFrame(T1); print(summary(T1)); SHOW = ["asset", "day", "window", "side", "left", "lead_pct", "mv30", "mv4", "price", "stake", "exp_loss", "win", "net"]
fw = T1[T1.day > R["frozen"]]; print("\nforward trades:"); print(fw[SHOW].tail(60).round(3).to_string(index=False) if len(fw) else "none yet"); T1.to_pickle(P("c62_updown_paper.pkl"))
b = P("books_updown.sqlite"); print("\n=== BOOK 2: the same rule on logged order books (what was on offer one snapshot after the signal) ===")
if not os.path.exists(b): print("no logged books on this machine yet")
else:
    c = sqlite3.connect(f"file:{b}?mode=ro", uri=True); Bk = pd.read_sql("SELECT ts, asset, t0, t1, condition_id, bids_json, asks_json FROM books ORDER BY asset, t0, ts", c); c.close(); oc = dict(zip(M.condition_id, M.outcome)); T2 = []; dep = []
    for (asset, t0, t1, cid), g_ in Bk.groupby(["asset", "t0", "t1", "condition_id"]):
        m = type("m", (), dict(asset=asset, t0=t0, t1=t1, outcome=oc.get(cid))); rs = list(g_.itertuples()); traded = False
        if (int(t1) - K[asset].t0) // 60 > K[asset].n: continue
        for r, nx in zip(rs, rs[1:]):
            g = K[asset].signal(t0, t1, r.ts // 60 * 60)
            if not ok(g) or nx.ts - r.ts > 150: continue
            lv = sorted(json.loads(nx.asks_json)) if g[0] else [(1 - p, z) for p, z in sorted(json.loads(nx.bids_json), reverse=True)]; dep.append((cid, r.ts, sum(p * z for p, z in lv if p <= R["limit"] + 1e-9), lv[0][0] if lv else np.nan)); st, sh = take(lv)
            if st >= 5 and not traded: traded = True; T2.append(row(m, g, st / sh, st, sh, offered=round(dep[-1][2])))
    print(f"{Bk.condition_id.nunique()} windows logged, {len(Bk):,} snapshots, to {pd.Timestamp(int(Bk.ts.max()), unit='s')} UTC")
    if dep: D = pd.DataFrame(dep, columns=["cid", "ts", "usd", "ask"]); q = D[D.usd > 0]; print(f"minutes in which the distance condition held: {len(D)} in {D.cid.nunique()} windows; the leading side was on offer at {R['limit']} or less in {len(q)} of them ({q.cid.nunique()} windows), median ${q.usd.median() if len(q) else 0:.0f} on offer; median best price over all those minutes {D.ask.median():.3f}")
    if T2: T2 = pd.DataFrame(T2); print(summary(T2)); print("\ntrades (offered = $ at the limit or better):"); print(T2[SHOW + ["offered"]].tail(60).round(3).to_string(index=False)); T2.to_pickle(P("c62_updown_books.pkl"))
    else: print("no trades on the logged books yet")
