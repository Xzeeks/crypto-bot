#!/usr/bin/env python3
"""c89_price_rule_alts_7m.py — the live 4-hour price rule on Solana and XRP over seven months, unchanged, and the $40 stop with four coins (asked 2027-01-02).
    python research/scripts/c89_price_rule_alts_7m.py > research/data/c89_price_rule_alts_7m.txt
Same way of trading as c83's strictest line: buy at up to 1 - 2 x risk, checked again a minute later at 1 - 1.75 x risk, no fall of more than 3c, only trades printed 60-105 s after the signal.
Nothing here was fitted on SOL or XRP: the risk model is the BTC/ETH one of 2020-24, and no number of the rule is changed. Data: c88's updown_alts_history.duckdb + alts_candles.duckdb."""
import contextlib, io, os, runpy, sys
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200); D = "research/data/"
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path("research/scripts/c81_updown_history.py")
G = h["G"]; gl = G["at"].__globals__; take, loss = G["take"], gl["loss"]; K = dict(h["K"]); P0 = K["btc"].__class__; FG = dict(gl["FG"])
for x in ("sol", "xrp"):
    c = duckdb.connect(D + "alts_candles.duckdb", read_only=True); a = c.execute("SELECT open_ts, high, low, close FROM klines WHERE asset = ?", [x]).df(); c.close(); c = duckdb.connect(D + f"{x}_hit.duckdb", read_only=True); b = c.execute("SELECT open_ts, high, low, close FROM klines").df(); c.close(); k = pd.concat([a, b]).drop_duplicates("open_ts").sort_values("open_ts"); s = P0.__new__(P0); s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60
    cl, ty = np.full(s.n, np.nan), np.full(s.n, np.nan); cl[i] = k.close.values; ty[i] = (k.high.values + k.low.values + k.close.values) / 3; s.c, s.ty = pd.Series(cl).ffill(limit=2).values, pd.Series(ty).ffill(limit=2).values; r2 = pd.Series(np.diff(np.log(s.c), prepend=np.nan) ** 2); s.s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s.s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values); K[x] = s; print(f"{x}: candles {s.n:,} minutes, {np.isnan(cl).sum()} missing", file=sys.stderr)
c = duckdb.connect(D + "updown_alts_history.duckdb", read_only=True); t_0 = 1780286400; M2 = c.execute(f"SELECT * FROM markets WHERE outcome IS NOT NULL AND win_min = 240 AND t0 >= {t_0}").df(); f = c.execute("SELECT DISTINCT f.condition_id c, f.ts, f.price, f.size, f.side, f.label, f.tx, f.wallet FROM fills f JOIN markets m USING (condition_id) WHERE m.win_min = 240 AND f.ts BETWEEN m.t1 - 7300 AND m.t1 - 1500 ORDER BY f.ts").df(); c.close()
f["b"] = (f.side == "BUY") == (f.label == "Up"); f["p"] = np.where(f.label == "Up", f.price, 1 - f.price); FG.update({k: v[["ts", "p", "size", "b"]].to_numpy(float) for k, v in f.groupby("c")}); M = pd.concat([h["M"], M2]); M = M[M.win_min == 240].drop_duplicates("condition_id"); ny = lambda t: pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert("America/New_York"); rng = np.random.default_rng(7)
def sg(m, d, t):
    s = K[m.asset].signal(m.t0, m.t1, t); return (*s, loss(s[1], s[2], float(d.day_of_week >= 5), float(d.hour == 20), s[3])) if s else None
def pr(c, t, up, a, b): f = FG[c]; w = f[np.searchsorted(f[:, 0], t + a):np.searchsorted(f[:, 0], t + b)]; w = w[w[:, 3] == up]; return [(q if up else 1 - q, z) for q, z in w[:, 1:3]]
T, C = [], []
for m in M.itertuples():
    k = K[m.asset]; e = (int(m.t1) - k.t0) // 60; o = (int(m.t0) - k.t0) // 60
    if e > k.n or o < 1 or m.condition_id not in FG: continue
    d = ny(m.t0); got = set(); seen = False; S = {L: sg(m, d, m.t1 - L * 60) for L in range(120, 28, -1)}
    for L in range(120, 29, -1):
        s, n, t = S[L], S[L - 1], m.t1 - L * 60
        if s is None or min(s[1], s[2]) < .3: continue
        x = min(.99, 1 - 2 * s[5])
        if x < .6: continue
        if not seen: seen = True; C.append((m.asset, d.strftime("%Y-%m"), float((k.ty[e - 1] >= k.ty[o - 1]) == (m.outcome == 1)), s[5], float((m.outcome == 1) != s[0])))
        if len(got) == 2: break
        if n is None or n[0] != s[0] or min(n[1], n[2]) < .3: continue
        lim = min(x, 1 - 1.75 * n[5]); P = pr(m.condition_id, t, s[0], 60, 105); b = pr(m.condition_id, t, s[0], -45, 15)
        if not P or P[0][0] < .6 or (b and min(p for p, _ in P[:3]) < min(p for p, _ in b) - .03): continue
        for cap in (10, 50):
            if cap in got: continue
            left, st, sh = cap, 0., 0.
            for p, z in sorted(P) if False else P:
                if p > lim + 1e-9 or left <= 0: continue
                q = min(z, left / p); st += q * p; sh += q; left -= q * p
            if st < 5 or sh < 5: continue
            got.add(cap); px = st / sh; w = float((m.outcome == 1) == s[0]); T.append(dict(cap=cap, asset=m.asset, t1=int(m.t1), day=d.strftime("%Y-%m-%d"), left=L, risk=s[5], price=px, stake=st, win=w, net=st * (w / px - 1) - st * .01 * (1 - px)))
T = pd.DataFrame(T); C = pd.DataFrame(C, columns="asset mo match risk lost".split()); days = sorted({ny(x).strftime("%Y-%m-%d") for x in M2.t0}); nd = len(days); A = T.asset.isin(["sol", "xrp"]); NOV = "2026-11-11"
def line(n, q, ds):
    q = q[q.day.isin(ds)]; v = q.groupby("day").net.sum().reindex(ds).fillna(0).values; b = v[rng.integers(0, len(v), (4000, len(v)))].sum(1); c = q.stake * (q.win / (q.price + .01) - 1 - .01 * (1 - q.price)); c2 = q.stake * (q.win / (q.price + .02) - 1 - .01 * (1 - q.price))
    return {"market": n, "trades": len(q), "a day": round(len(q) / len(ds), 1), "lost": int((q.win == 0).sum()), "lost %": round((q.win == 0).mean() * 100, 1), "model %": round(q.risk.mean() * 100, 1), "break-even %": round((1 - q.price.mean()) * 100, 1), "avg price": round(q.price.mean(), 3), "avg stake": round(q.stake.mean(), 1), "net $": round(q.net.sum()), "90% range": f"{np.quantile(b, .05):+.0f} to {np.quantile(b, .95):+.0f}", "per $ %": round(q.net.sum() / q.stake.sum() * 100, 1), "1c worse": round(c.sum()), "2c worse": round(c2.sum()), "a month": round(q.net.sum() / len(ds) * 30)}
for cap in (10, 50):
    t = T[T.cap == cap]; print(f"##### c89 the live price rule, {days[0]} .. {days[-1]} ({nd} days), up to ${cap} a trade"); rows = []
    for lab, ds in (("all", days), ("before 11 Nov (new)", [x for x in days if x < NOV]), ("from 11 Nov (c87)", [x for x in days if x >= NOV])): rows += [line(f"{n}, {lab}", t[t.asset.isin(a)], ds) for n, a in (("SOL", ["sol"]), ("XRP", ["xrp"]), ("SOL+XRP", ["sol", "xrp"]), ("BTC+ETH", ["btc", "eth"]))]
    print(pd.DataFrame(rows).to_string(index=False)); q = t[t.asset.isin(["sol", "xrp"])]; print("   SOL+XRP by month (trades/lost/net): " + "; ".join(f"{k} {len(v)}/{int((v.win == 0).sum())}/{v.net.sum():+.0f}" for k, v in q.groupby(q.day.str[:7]))); print("   SOL+XRP by price paid: " + "; ".join(f"{a:.2f}-{b:.2f} {len(v)}/{int((v.win == 0).sum())} lost/{v.net.sum():+.0f}" for a, b in ((.6, .75), (.75, .85), (.85, .92), (.92, .96), (.96, 1)) for v in [q[(q.price >= a) & (q.price < b)]])); print()
print("=== risk model on each coin, first look in a window ==="); print(pd.DataFrame([{"coin": a, "windows": len(v), "Binance agrees %": round(v.match.mean() * 100, 1), "estimated to lose %": round(v.risk.mean() * 100, 1), "lost %": round(v.lost.mean() * 100, 1), **{f"{lo}-{hi}%: est/real": f"{z.risk.mean() * 100:.1f}/{z.lost.mean() * 100:.1f} ({len(z)})" for lo, hi in ((0, 5), (5, 10), (10, 21)) for z in [v[(v.risk * 100 >= lo) & (v.risk * 100 < hi)]]}} for a, v in C.groupby("asset")]).to_string(index=False))
print("\n=== four coins together at $10: windows, falls and the stop ==="); t = T[T.cap == 10].sort_values("t1")
for n, a in (("BTC+ETH (today)", ["btc", "eth"]), ("SOL+XRP", ["sol", "xrp"]), ("all four", ["btc", "eth", "sol", "xrp"])):
    q = t[t.asset.isin(a)]; w = q.groupby("t1").agg(net=("net", "sum"), n=("net", "size"), lost=("win", lambda s: int((s == 0).sum())), stake=("stake", "sum")); c = w.net.cumsum(); dd = (c - np.maximum(c.cummax(), 0)).min(); o = []
    for stop in (40, 60, 80):
        hi = cur = 0.; k = 0
        for x in w.net:
            cur += x; hi = max(hi, cur)
            if cur <= hi - stop: k += 1; hi = cur = 0.
        o.append(f"${stop}: {k}x")
    print(f"{n}: {len(q)} trades, net ${q.net.sum():+.0f}, deepest fall ${dd:.0f}, worst window ${w.net.min():.0f}, worst day ${q.groupby('day').net.sum().min():.0f}; losing trades in one window: " + ", ".join(f"{k}: {v}" for k, v in w.lost.value_counts().sort_index().items()) + f"; most money in one window ${w.stake.max():.0f}; stop hit (resumed at once) " + ", ".join(o))
p = t.pivot_table(index="t1", columns="asset", values="win"); print("when both traded the same window, SOL+XRP: " + str({k: int(v) for k, v in (p[["sol", "xrp"]].dropna() == 0).sum(axis=1).value_counts().items()}) + " windows by number lost")
