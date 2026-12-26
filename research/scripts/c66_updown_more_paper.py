#!/usr/bin/env python3
"""c66_updown_more_paper.py — two PAPER candidates, both frozen 2026-12-26 after c65_updown_other_markets.py. No orders are placed.

    python research/scripts/c66_updown_more_paper.py [--data-dir research/data] > research/data/c66_updown_more_paper.txt

THE RULE is c62's, unchanged: 30-120 minutes left, the leading side 1.5+ typical moves ahead on BOTH the 30-day and the last-240-minutes volatility, at
0.975 or less; one trade per window, the first minute that qualifies, up to $50, held to the end.
  A  4-hour Up or Down on SOL and XRP.      B  daily Up or Down (noon to noon New York) on BTC, ETH, SOL and XRP.
BOOK 1 fills at real taker buys printed 15-75 s after the minute mark (updown_more.duckdb). BOOK 2 (droplet logger books_updown_more.sqlite) buys only when
lead and price qualify in the SAME snapshot, as trader/updown_trader.py does. 'expected lost' is c61's model, fitted on BTC and ETH 4-hour windows: a stand-in here.
"""
import argparse, json, math, os, sqlite3
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
R = dict(left=(30, 120), k=1.5, limit=0.975, cap=50.0, delay=15, span=60, fee=0.01, frozen="2026-12-26", coef=[-1.582734, -0.291154, -0.283241, -0.167624, -1.170186, -0.170716, -0.339977, 0.278742, -0.019051])
CAND = {"A  4-hour, Solana and XRP": (240, "updown4h", ("sol", "xrp")), "B  daily, noon to noon, all four coins": (1440, "updown1d", ("btc", "eth", "sol", "xrp"))}
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n)
def loss(z30, z4, wk, eve, L):
    z30, z4 = min(max(z30, .02), 12), min(max(z4, .02), 12); return 1 / (1 + math.exp(-sum(c * x for c, x in zip(R["coef"], (1, math.log(z30), math.log(z4), z30, z4, wk, eve, math.log(L), math.log(L) ** 2)))))
class Px:
    def __init__(s, pre):
        parts = []
        for n in (f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
            if os.path.exists(P(n)): d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
        k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60; c = np.full(s.n, np.nan); ty = c.copy(); c[i] = k.close.values; ty[i] = (k.high.values + k.low.values + k.close.values) / 3
        s.c, s.ty = (pd.Series(v).ffill(limit=2).values for v in (c, ty)); r2 = pd.Series(np.diff(np.log(s.c), prepend=np.nan) ** 2); s.s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s.s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values)
    def has(s, t1): return (int(t1) - s.t0) // 60 <= s.n
    def signal(s, w0, w1, t):
        i0, j = (int(w0) - s.t0) // 60 - 1, (int(t) - s.t0) // 60 - 1; L = (w1 - t) / 60
        if i0 < 0 or not 0 <= j < s.n or L <= 0 or not (s.c[j] > 0 and s.ty[i0] > 0 and s.s30[j] > 0 and s.s4[j] > 0): return None
        mv = math.log(s.c[j] / s.ty[i0]); return None if mv == 0 else (mv > 0, abs(mv) / (s.s30[j] * math.sqrt(L)), abs(mv) / (s.s4[j] * math.sqrt(L)), L, abs(mv) * 100)
ok = lambda g: g is not None and R["left"][0] <= g[3] <= R["left"][1] and g[1] >= R["k"] and g[2] >= R["k"]
def take(lv):
    st = sh = 0.0
    for p, z in lv:
        if not 0 < p <= R["limit"] + 1e-9: continue
        u = min(p * z, R["cap"] - st)
        if u <= 1e-9: break
        st += u; sh += u / p
    return st, sh
def row(asset, t0, out, g, st, sh, **kw):
    ny = pd.Timestamp(int(t0), unit="s", tz="UTC").tz_convert("America/New_York"); px = st / sh; p = loss(g[1], g[2], float(ny.day_of_week >= 5), float(ny.hour == 20), g[3]); fee = sh * R["fee"] * px * (1 - px); win = None if out is None or out != out else int(out == g[0])
    return dict(asset=asset.upper(), day=ny.strftime("%Y-%m-%d"), window=ny.strftime("%H:00"), side="Up" if g[0] else "Down", left=round(g[3]), lead_pct=round(g[4], 2), mv30=round(g[1], 2), mv4=round(g[2], 2), price=round(px, 4), stake=round(st, 2), exp_loss=p, win=win, net=None if win is None else sh * win - st - fee, exp_net=sh * (1 - p) - st - fee, **kw)
def summary(T, coins):
    fw = T.day > R["frozen"]; rows = []
    for lab, q in [("before the freeze", T[~fw]), (f"FORWARD (after {R['frozen']})", T[fw])] + [(f"  forward, {c.upper()}", T[fw & (T.asset == c.upper())]) for c in coins]:
        q = q[q.net.notna()]
        if q.empty: rows.append({"book": lab, "trades": 0}); continue
        rows.append({"book": lab, "trades": len(q), "lost": int((q.win == 0).sum()), "expected lost": round(q.exp_loss.sum(), 1), "avg price": round(q.price.mean(), 4), "avg stake $": round(q.stake.mean()), "net $": round(q.net.sum(), 2), "net/$ %": round(q.net.sum() / q.stake.sum() * 100, 2), "worst day $": round(q.groupby("day").net.sum().min(), 2)})
    return pd.DataFrame(rows).to_string(index=False)
SHOW = ["asset", "day", "window", "side", "left", "lead_pct", "mv30", "mv4", "price", "stake", "exp_loss", "win", "net"]; K = {x: Px(x) for x in ("btc", "eth", "sol", "xrp")}
print(f"##### c66 the up-or-down rule on other markets, PAPER, frozen {R['frozen']}. {R['left'][0]}-{R['left'][1]} min left, {R['k']:g}+ typical moves ahead on both measures, {R['limit']} or less, ${R['cap']:g} a window. No orders are placed.")
bk = None
if os.path.exists(P("books_updown_more.sqlite")): c = sqlite3.connect(f"file:{P('books_updown_more.sqlite')}?mode=ro", uri=True); bk = pd.read_sql("SELECT ts, family, asset, t0, t1, condition_id, bids_json, asks_json FROM books ORDER BY family, asset, t0, ts", c); c.close()
for nm, (W, fam, coins) in CAND.items():
    con = duckdb.connect(P("updown_more.duckdb"), read_only=True); M = con.execute("SELECT * FROM markets WHERE win_min = ? AND outcome IS NOT NULL ORDER BY t0, asset", [W]).df(); M = M[M.asset.isin(coins)]; F = con.execute("SELECT f.condition_id, f.ts, f.price, f.size, f.label FROM fills f JOIN markets m USING (condition_id) WHERE f.side = 'BUY' AND m.win_min = ? AND f.ts > m.t1 - 7500 ORDER BY 1, 2", [W]).df(); con.close()
    FG = {x: (g.ts.values, g.price.values, g["size"].values, (g.label == "Up").values) for x, g in F.groupby("condition_id")}; T, late = [], 0
    for m in M.itertuples():
        if not K[m.asset].has(m.t1): late += 1; continue
        if m.condition_id not in FG: continue
        ts, px, sz, up = FG[m.condition_id]
        for L in range(R["left"][1], R["left"][0] - 1, -1):
            t = m.t1 - L * 60; g = K[m.asset].signal(m.t0, m.t1, t)
            if not ok(g): continue
            i, j = np.searchsorted(ts, t + R["delay"]), np.searchsorted(ts, t + R["delay"] + R["span"]); w = up[i:j] == g[0]; st, sh = take(zip(px[i:j][w], sz[i:j][w]))
            if st >= 5: T.append(row(m.asset, m.t0, m.outcome, g, st, sh)); break
    print(f"\n\n================ {nm} ================\n=== BOOK 1: real trades. {len(M)} windows to {pd.Timestamp(int(M.t1.max()), unit='s').date()}" + (f"; {late} left out until their minute prices are in" if late else "") + " ==="); T = pd.DataFrame(T); print(summary(T, coins)); f = T[T.day > R["frozen"]]; print("\nforward trades:"); print(f[SHOW].tail(60).round(3).to_string(index=False) if len(f) else "none yet"); T.to_pickle(P(f"c66_{fam}.pkl"))
    print("\n=== BOOK 2: logged order books ==="); b = bk[(bk.family == fam) & bk.asset.isin(coins)] if bk is not None else None
    if b is None or b.empty: print("no logged books on this machine yet"); continue
    oc = dict(zip(M.condition_id, M.outcome)); T2, dep, led = [], [], set()
    for (asset, t0, t1, cid), g_ in b.groupby(["asset", "t0", "t1", "condition_id"]):
        if not K[asset].has(t1): continue
        done = False
        for r in g_.itertuples():
            g = K[asset].signal(t0, t1, r.ts // 60 * 60)
            if not ok(g): continue
            led.add(cid); lv = sorted(json.loads(r.asks_json)) if g[0] else [(1 - p, z) for p, z in sorted(json.loads(r.bids_json), reverse=True)]; usd = sum(p * z for p, z in lv if p <= R["limit"] + 1e-9); dep.append((cid, usd)); st, sh = take(lv)
            if not done and st >= 5 and sh >= 5: done = True; T2.append(row(asset, t0, oc.get(cid), g, st, sh, offered=round(usd)))
    q = [u for _, u in dep if u > 0]; print(f"{b.condition_id.nunique()} windows logged, {len(b):,} snapshots; a big enough lead in {len(led)}; on offer at {R['limit']} or less in {len(q)} of {len(dep)} such minutes" + (f", median ${np.median(q):.0f}" if q else ""))
    if T2: T2 = pd.DataFrame(T2); print(summary(T2, coins)); print(T2[SHOW + ["offered"]].tail(60).round(3).to_string(index=False))
    else: print("no trades on the logged books yet")
