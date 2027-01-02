#!/usr/bin/env python3
"""c87_price_rule_sol_xrp.py — the live 4-hour price rule on Solana and XRP (and on daily windows), unchanged (asked 2027-01-02).
    python research/scripts/c87_price_rule_sol_xrp.py > research/data/c87_price_rule_sol_xrp.txt
The rule is c78's P as the bot trades it (c83): pay up to 1 - 2 x risk, checked again one minute later at 1 - 1.75 x risk, trades printed 60-105 s after the signal (no look-ahead), up to $50.
The risk model is the one fitted on BTC and ETH in 2020-24: it has never seen SOL or XRP, so this is a test of the model as much as of the prices. Data: updown_more.duckdb (real trades
since November) and the logged books (books_updown_more.sqlite), where the bot's own view is used: the snapshot and the newest finished minute. BTC and ETH on the same days for comparison."""
import contextlib, io, json, math, os, runpy, sqlite3, sys
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200); D = "research/data/"; sys.argv = ["c78"]
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path("research/scripts/c78_updown_two_paper.py")
gl = G["at"].__globals__; c62 = gl["g"]; loss, take = c62["loss"], G["take"]; P0 = c62["K"]["btc"].__class__; K = {}
for x in ("btc", "eth", "sol", "xrp"):
    parts = []
    for n in (f"{x}_hit.duckdb", f"{x}_above.duckdb"):
        if os.path.exists(D + n): d = duckdb.connect(D + n, read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); s = P0.__new__(P0); s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60; c = np.full(s.n, np.nan); c[i] = k.close.values; ty = np.full(s.n, np.nan); ty[i] = (k.high.values + k.low.values + k.close.values) / 3
    s.c, s.ty = pd.Series(c).ffill(limit=2).values, pd.Series(ty).ffill(limit=2).values; r2 = pd.Series(np.diff(np.log(s.c), prepend=np.nan) ** 2); s.s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s.s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values); K[x] = s
rng = np.random.default_rng(4)
def load(db, where): c = duckdb.connect(D + db, read_only=True); m = c.execute(f"SELECT * FROM markets WHERE outcome IS NOT NULL AND {where} ORDER BY t0").df(); f = c.execute(f"SELECT f.condition_id c, f.ts, f.price, f.size, f.side, f.label FROM fills f JOIN markets m USING (condition_id) WHERE {where} AND f.ts BETWEEN m.t1 - 7300 AND m.t1 - 1600 ORDER BY f.ts").df(); c.close(); return m, f
m1, f1 = load("updown_more.duckdb", "win_min IN (240, 1440)"); t_min = int(m1[m1.win_min == 240].t0.min()); m2, f2 = load("updown_history.duckdb", f"win_min = 240 AND t0 >= {t_min}"); m3, f3 = load("updown.duckdb", "win_min = 240"); m3 = m3[~m3.condition_id.isin(m2.condition_id)]; f3 = f3[f3.c.isin(m3.condition_id)]; M = pd.concat([m1, m2, m3]); F = pd.concat([f1, f2, f3]).sort_values("ts"); F = F.drop_duplicates(); F["b"] = (F.side == "BUY") == (F.label == "Up"); F["p"] = np.where(F.label == "Up", F.price, 1 - F.price); FG = {c: x[["ts", "p", "size", "b"]].to_numpy(float) for c, x in F.groupby("c")}
def sg(m, t):
    s = K[m.asset].signal(m.t0, m.t1, t)
    if not s: return None
    ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); return (*s, loss(s[1], s[2], float(ny.day_of_week >= 5), float(ny.hour == 20 and m.win_min == 240), s[3]))
T, C = [], []
for m in M.itertuples():
    k = K[m.asset]; e = (int(m.t1) - k.t0) // 60
    if e > k.n or m.condition_id not in FG: continue
    f = FG[m.condition_id]; ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); match = float((k.ty[e - 1] >= k.ty[(int(m.t0) - k.t0) // 60 - 1]) == (m.outcome == 1)); got = False; seen = False
    for L in range(120, 29, -1):
        t = m.t1 - L * 60; s = sg(m, t)
        if s is None or min(s[1], s[2]) < .3: continue
        x = min(.99, 1 - 2 * s[5])
        if x < .6: continue
        if not seen: seen = True; C.append((m.asset, m.win_min, match, s[5], float((m.outcome == 1) != s[0])))
        if got: continue
        n = sg(m, t + 60)
        if n is None or n[0] != s[0] or min(n[1], n[2]) < .3: continue
        lim = min(x, 1 - 1.75 * n[5]); w = f[np.searchsorted(f[:, 0], t + 60):np.searchsorted(f[:, 0], t + 105)]; w = w[w[:, 3] == s[0]]; P = [(q if s[0] else 1 - q, z) for q, z in w[:, 1:3]]
        if not P or P[0][0] < .6: continue
        st, sh = take(P, lim)
        if st < 5: continue
        got = True; px = st / sh; win = float((m.outcome == 1) == s[0]); T.append(dict(asset=m.asset, mins=m.win_min, day=ny.strftime("%Y-%m-%d"), window=ny.strftime("%H:00"), side="Up" if s[0] else "Down", left=L, risk=s[5], price=px, stake=st, win=win, net=st * (win / px - 1) - st * .01 * (1 - px)))
T = pd.DataFrame(T); C = pd.DataFrame(C, columns="asset mins match risk lost".split()); first = pd.Timestamp(t_min, unit="s").date()
def line(n, q, nd):
    if q.empty: return {"market": n, "trades": 0}
    v = q.groupby("day").net.sum(); z = np.r_[v.values, np.zeros(max(0, nd - len(v)))]; b = z[rng.integers(0, len(z), (4000, len(z)))].sum(1); c = q.stake * (q.win / (q.price + .01) - 1 - .01 * (1 - q.price)); return {"market": n, "trades": len(q), "a day": round(len(q) / nd, 1), "lost": int((q.win == 0).sum()), "expected lost": round(q.risk.sum(), 1), "break-even lost": round((1 - q.price).sum(), 1), "avg price": round(q.price.mean(), 3), "avg stake $": round(q.stake.mean()), "net $": round(q.net.sum()), "90% range": f"{np.quantile(b, .05):+.0f} to {np.quantile(b, .95):+.0f}", "per $ %": round(q.net.sum() / q.stake.sum() * 100, 1), "1c worse $": round(c.sum()), "2c worse $": round((q.stake * (q.win / (q.price + .02) - 1)).sum())}
nd = len(pd.unique(pd.to_datetime(M[M.win_min == 240].t0, unit="s").dt.date)); print(f"##### c87 the price rule on other markets, real trades, {first} on ({nd} days), up to $50"); rows = []
for n, q in (("SOL 4-hour", T[(T.asset == "sol") & (T.mins == 240)]), ("XRP 4-hour", T[(T.asset == "xrp") & (T.mins == 240)]), ("SOL + XRP 4-hour", T[T.asset.isin(["sol", "xrp"]) & (T.mins == 240)]), ("BTC + ETH 4-hour, same days", T[T.asset.isin(["btc", "eth"]) & (T.mins == 240)]), ("daily, all four", T[T.mins == 1440])): rows.append(line(n, q, nd))
print(pd.DataFrame(rows).to_string(index=False)); q = T[T.asset.isin(["sol", "xrp"]) & (T.mins == 240)]; print("   SOL + XRP by half-month: " + "; ".join(f"{k}: {len(v)}/{int((v.win == 0).sum())} lost/{v.net.sum():+.0f}" for k, v in q.groupby(q.day.map(lambda d: d[5:7] + ("a" if int(d[8:]) <= 15 else "b")))))
print("\n=== the risk model on coins it never saw: first look per window ==="); print(pd.DataFrame([{"market": f"{a} {w // 60}h", "windows": len(v), "Binance agrees with the result %": round(v.match.mean() * 100, 1), "estimated to lose %": round(v.risk.mean() * 100, 1), "lost %": round(v.lost.mean() * 100, 1)} for (w, a), v in C.groupby(["mins", "asset"])]).to_string(index=False))
l = T[T.mins == 240].groupby(["day", "window"]).win.agg(["size", lambda s: int((s == 0).sum())]); l.columns = ["n", "l"]; print(f"\nwindows by how many of the four coins lost together: " + ", ".join(f"{k} lost: {v}" for k, v in l.l.value_counts().sort_index().items()) + f"; worst window ${T[T.mins == 240].groupby(['day', 'window']).net.sum().min():.0f}, worst day ${T[T.mins == 240].groupby('day').net.sum().min():.0f} at up to $50 a trade")
b = sqlite3.connect(f"file:{D}books_updown_more.sqlite?mode=ro", uri=True); B = pd.read_sql("SELECT ts, family, asset, t0, t1, condition_id, bids_json, asks_json FROM books WHERE t1 - ts BETWEEN 1700 AND 7300 ORDER BY asset, t0, ts", b); b.close(); oc = dict(zip(M.condition_id, M.outcome)); R = []
for (a, t0, t1, cid), g in B.groupby(["asset", "t0", "t1", "condition_id"]):
    m = type("m", (), dict(asset=a, t0=t0, t1=t1, win_min=(t1 - t0) // 60, outcome=oc.get(cid))); depth = []
    for r in g.itertuples():
        s = sg(m, (r.ts + 3) // 60 * 60) if (r.ts + 3 - K[a].t0) // 60 < K[a].n else None
        if s is None or not 30 <= s[3] <= 120 or min(s[1], s[2]) < .3: continue
        x = min(.99, 1 - 2 * s[5]); lv = sorted(json.loads(r.asks_json)) if s[0] else [(round(1 - p, 4), z) for p, z in sorted(json.loads(r.bids_json), reverse=True)]
        if x < .6 or not lv or lv[0][0] < .6: continue
        u = sum(p * z for p, z in lv if p <= x + 1e-9); st, sh = take(lv, x)
        if sh >= 5: ny = pd.Timestamp(int(t0), unit="s", tz="UTC").tz_convert("America/New_York"); w = np.nan if m.outcome is None or m.outcome != m.outcome else float((m.outcome == 1) == s[0]); R.append(dict(market=f"{a} {m.win_min // 60}h", day=ny.strftime("%m-%d %H:00"), side="Up" if s[0] else "Down", left=round(s[3]), risk=round(s[5], 3), price=round(st / sh, 3), stake=round(st, 1), offered=round(u), win=w, net=round(st * (w / (st / sh) - 1), 2))); break
R = pd.DataFrame(R); print(f"\n=== on the logged order books, as the bot would see them: {B.condition_id.nunique()} windows since {pd.Timestamp(int(B.t0.min()), unit='s').date()} ==="); print(R.to_string(index=False) if len(R) else "no trades")
