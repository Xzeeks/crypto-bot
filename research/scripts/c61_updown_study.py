#!/usr/bin/env python3
"""c61_updown_study.py — hourly and 4-hour "Up or Down" markets: buy the leading side late in the window (asked 2026-12-23).

    python research/scripts/c61_updown_study.py [--data-dir research/data] > research/data/c61_updown_study.txt

Needs updown.duckdb (c59: every taker trade of 30 days of BTC and ETH windows) and the stored minute candles.
Settlement: Up wins if the 60-second average price at the window's end >= the 60-second average at its start (Chainlink). Rebuilt from Binance
minutes as (high+low+close)/3 of the window's last minute against the minute before the window opened.
Signal at each minute t: the last finished candle against the opening price, in typical moves for the time left ('30d' = 30-day minute
volatility, '4h' = the last 240 minutes). Fill: prices of real taker BUYS of the leading side printed 15-75 seconds after t (the bot needs about
15 s), up to $50 and no more than what printed. The signal is not re-checked before the fill, so a sudden reversal in that gap is suffered.
PART A: candles since 2020, loss rates and a loss model (fitted 2020-24, checked 2025-26). PART B: what the market charges. PART C: rules.
"""
import argparse, os
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--delay", type=int, default=15); a = ap.parse_args()
P = lambda n: os.path.join(a.data_dir, n); LEFTS = {60: (30, 20, 15, 10, 5, 3, 2), 240: (120, 60, 30, 15, 10, 5)}; K = {}; H = []
for asset in ("btc", "eth"):
    parts = []
    for n in (f"census_{asset}.duckdb", f"{asset}_hit.duckdb", f"{asset}_above.duckdb"):
        d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); t0 = int(k.open_ts.iloc[0]); n = (int(k.open_ts.iloc[-1]) - t0) // 60 + 1; i = ((k.open_ts.values.astype("int64") - t0) // 60)
    c = np.full(n, np.nan); c[i] = k.close.values; ty = np.full(n, np.nan); ty[i] = (k.high.values + k.low.values + k.close.values) / 3; c = pd.Series(c).ffill(limit=2).values; ty = pd.Series(ty).ffill(limit=2).values
    r2 = pd.Series(np.diff(np.log(c), prepend=np.nan) ** 2); s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values); K[asset] = dict(t0=t0, n=n, c=c, ty=ty, s30=s30, s4=s4)
    for W, ls in LEFTS.items():
        st = np.arange((-(t0 // 60)) % 60, n - W - 1, 60); st = st[st > 0]; T = t0 + 60 * st; ny = pd.to_datetime(T, unit="s", utc=True).tz_convert("America/New_York"); h, wd, yr = ny.hour.values, ny.dayofweek.values, ny.year.values
        if W == 240: m = h % 4 == 0; st, h, wd, yr = st[m], h[m], wd[m], yr[m]
        op = ty[st - 1]; en = ty[st + W - 1]
        for L in ls:
            j = st + W - L - 1; mv = np.log(c[j] / op); H.append(pd.DataFrame(dict(asset=asset, W=W, L=L, h=h, wk=wd >= 5, yr=yr, z30=np.abs(mv) / (s30[j] * np.sqrt(L)), z4=np.abs(mv) / (s4[j] * np.sqrt(L)), lose=np.where(mv > 0, en < op, en >= op).astype(float), ok=np.isfinite(mv) & np.isfinite(en) & (mv != 0) & (s4[j] > 0) & (s30[j] > 0))))
H = pd.concat(H, ignore_index=True); H = H[H.ok].drop(columns="ok"); H["eve"] = H.h >= 18

H.loc[H.W == 240, "eve"] = H.h == 20                                     # 4-hour windows start at 0, 4, 8, 12, 16, 20 New York: the 20:00 one is the evening one
def feats(q): e = np.asarray(q.eve, dtype=float); w = np.asarray(q.wk, dtype=float); lz, l4 = np.log(np.clip(q.z30, .02, 12)), np.log(np.clip(q.z4, .02, 12)); return np.column_stack([np.ones(len(q)), lz, l4, np.clip(q.z30, 0, 12), np.clip(q.z4, 0, 12), w, e, np.log(q.L), np.log(q.L) ** 2])
def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (y - p) - 1e-2 * b; Hs = (X * (p * (1 - p))[:, None]).T @ X + 1e-2 * np.eye(X.shape[1]); s = np.linalg.solve(Hs, g); b += s
        if np.abs(s).max() < 1e-6: break
    return b
prob = lambda X, b: 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
print(f"##### c61 PART A: windows since 2020, BTC and ETH. How often the side leading with L minutes to go LOST, by lead in typical moves (4-hour-volatility measure)")
H["b"] = pd.cut(H.z4, [0, .5, 1, 1.5, 2, 2.5, 3, 4, 99]); print((H.pivot_table(index=["W", "L"], columns="b", values="lose", aggfunc="mean", observed=True) * 100).round(2).to_string())
print("\nthe same, evening windows only (start 18:00-23:00 New York; 4-hour: 20:00):"); print((H[H.eve].pivot_table(index=["W", "L"], columns="b", values="lose", aggfunc="mean", observed=True) * 100).round(2).to_string())
BM = {}
for W in (60, 240):
    q = H[(H.W == W) & (H.z4 > .3)]; BM[W] = fit(feats(q[q.yr <= 2024]), q[q.yr <= 2024].lose.values); t = q[q.yr >= 2025]; p = prob(feats(t), BM[W]); g = pd.DataFrame({"p": p, "y": t.lose.values}).groupby(pd.cut(p, [0, .003, .007, .015, .03, .06, .12, .25, .6]), observed=True)
    print(f"\nloss model, {W}-minute windows, fitted 2020-24, checked on 2025-26: " + "; ".join(f"{len(v)} at predicted {v.p.mean() * 100:.2f}% actual {v.y.mean() * 100:.2f}%" for _, v in g))

# ------------------------------------------------------------------ real trades
con = duckdb.connect(P("updown.duckdb"), read_only=True); M = con.execute("SELECT * FROM markets WHERE outcome IS NOT NULL").df(); F = con.execute("SELECT condition_id, ts, price, size, label FROM fills WHERE side = 'BUY' ORDER BY condition_id, ts").df(); con.close(); FG = {k_: (g.ts.values, g.price.values, g["size"].values, g.label.values == "Up") for k_, g in F.groupby("condition_id")}
S = []
for m in M.itertuples():
    k = K[m.asset]; i0 = (int(m.t0) - k["t0"]) // 60; W = int(m.win_min)
    if i0 + W - 1 >= k["n"] or m.condition_id not in FG: continue
    ts, px, sz, up = FG[m.condition_id]; op = k["ty"][i0 - 1]; ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York")
    for L in range(W // 2, 1, -1):
        j = i0 + W - L - 1; mv = np.log(k["c"][j] / op)
        if not np.isfinite(mv) or mv == 0: continue
        t = m.t1 - L * 60; u = mv > 0; x0, x1 = np.searchsorted(ts, t + a.delay), np.searchsorted(ts, min(t + a.delay + 60, m.t1 - 5)); w = up[x0:x1] == u
        S.append((m.condition_id, m.asset, W, L, m.t0, ny.strftime("%Y-%m-%d"), ny.hour, ny.dayofweek >= 5, u, abs(mv) * 100, abs(mv) / (k["s30"][j] * np.sqrt(L)), abs(mv) / (k["s4"][j] * np.sqrt(L)), int(m.outcome == u), px[x0:x1][w], sz[x0:x1][w]))
S = pd.DataFrame(S, columns=["cid", "asset", "W", "L", "t0", "day", "h", "wk", "u", "pct", "z30", "z4", "win", "pxs", "szs"]); S["eve"] = np.where(S.W == 60, S.h >= 18, S.h == 20)
for W in (60, 240): m = S.W == W; S.loc[m, "p"] = prob(feats(S[m]), BM[W])
S["n"] = [len(x) for x in S.pxs]; S["vw"] = [np.average(x, weights=y) if len(x) else np.nan for x, y in zip(S.pxs, S.szs)]; S["usd"] = [float((x * y).sum()) for x, y in zip(S.pxs, S.szs)]
print(f"\n##### PART B: {M.condition_id.nunique()} windows, {S.day.min()} .. {S.day.max()}. What buyers of the leading side really paid 15-75 seconds after each minute mark, against the loss model and the results (one row per window and minute)")
B = S[(S.n > 0) & (S.z4 > .3)].copy(); B["band"] = pd.cut(B.vw, [0, .7, .8, .9, .95, .975, .985, .99, .995, 1])
def tab(q): return q.groupby("band", observed=True).apply(lambda v: pd.Series({"minutes": len(v), "windows": v.cid.nunique(), "avg paid": round(v.vw.mean(), 4), "market loss %": round((1 - v.vw.mean()) * 100, 2), "model loss %": round(v.p.mean() * 100, 2), "actual loss %": round((1 - v.win.mean()) * 100, 2), "median $ printed a minute": round(v.usd.median()), "lead, 4h moves": round(v.z4.median(), 2)}), include_groups=False)
for lab, q in (("hourly, last 30 minutes", B[B.W == 60]), ("hourly, evening only", B[(B.W == 60) & B.eve]), ("4-hour, last 2 hours", B[B.W == 240])): print(f"\n=== B. {lab} ==="); print(tab(q).to_string())

def run(ok, lim, hurdle=None, slip=0.0):
    out, done = [], set(); q = S[ok & (S.n > 0)].sort_values(["t0", "asset", "L"], ascending=[True, True, False])
    for r in q.itertuples():
        if r.cid in done: continue
        l = lim if hurdle is None else min(lim, (1 - r.p) / (1 + hurdle)); m = r.pxs + slip <= l
        if not m.any(): continue
        p, s = r.pxs[m] + slip, r.szs[m]; cum = np.cumsum(p * s); tk = np.minimum(p * s, np.maximum(0, a.cap - (cum - p * s))); st = tk.sum()
        if st < 5: continue
        sh = (tk / p).sum(); vw = st / sh; done.add(r.cid); fee = sh * a.fee_rate * vw * (1 - vw); out.append((r.cid, r.asset, r.W, r.day, r.h, r.L, r.z30, r.z4, r.pct, r.p, vw, st, r.win, sh * r.win - st - fee, sh * (1 - r.p) - st - fee, r.eve))
    return pd.DataFrame(out, columns=["cid", "asset", "W", "day", "h", "L", "z30", "z4", "pct", "p", "px", "stake", "win", "net", "ev", "eve"])
half = sorted(S.day.unique())[S.day.nunique() // 2]
def line(n, x):
    if x.empty: return {"rule": n, "trades": 0}
    d = x.groupby("day").net.sum(); return {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "expected lost": round(x.p.sum(), 1), "avg price": round(x.px.mean(), 4), "min left": round(x.L.median()), "avg stake": round(x.stake.mean()), "net $": round(x.net.sum(), 1), "net/$ %": round(x.net.sum() / x.stake.sum() * 100, 2), "model net $": round(x.ev.sum(), 1), "1st half $": round(x[x.day < half].net.sum(), 1), "2nd half $": round(x[x.day >= half].net.sum(), 1), "worst day $": round(d.min(), 1)}
print(f"\n##### PART C: rules, ${a.cap:g} a trade, one trade per window (the first minute that qualifies)")
rows = []
for W, Ls in ((60, ((2, 10), (2, 20), (5, 30))), (240, ((2, 30), (10, 60), (30, 120)))):
    for lo, hi in Ls:
        for z in (1.5, 2.0, 2.5, 3.0):
            for ev in (False, True): rows.append(line(f"{'hourly' if W == 60 else '4-hour'}, {lo}-{hi} min left, {z:g}+ moves on both, <=0.975{', evening' if ev else ''}", run((S.W == W) & (S.L >= lo) & (S.L <= hi) & (S.z4 >= z) & (S.z30 >= z) & (S.eve | (not ev)), .975)))
print("\n=== C1. distance rules ==="); print(pd.DataFrame(rows).to_string(index=False))
rows = []
for W, nm, L1 in ((60, "hourly", 30), (240, "4-hour", 120)):
    for hd in (0.005, 0.01, 0.02, 0.03, 0.05):
        for lim, s in ((.99, 0), (.99, .005)): rows.append(line(f"{nm}, expected {hd * 100:g}%+{', price +0.5c' if s else ''}", run((S.W == W) & (S.L <= L1) & (S.z4 > .5), lim, hd, s)))
    rows.append(line(f"{nm}, expected 1%+, loss chance under 5%", run((S.W == W) & (S.p < .05), .99, .01))); rows.append(line(f"{nm}, expected 1%+, evening", run((S.W == W) & S.eve & (S.z4 > .5), .99, .01)))
print("\n=== C2. buy when the price is below what the loss model says it is worth ==="); print(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ PART D: stress on the one group that held up, and why the hourly one failed
def sampled(d0, d1):
    """The same minute marks with fills taken d0..d1 seconds after the mark (S's own lists hold delay..delay+60)."""
    out = S.copy(); P_, Z_ = [], []
    for r in S.itertuples():
        ts, px, sz, up = FG[r.cid]; t = r.t0 + r.W * 60 - r.L * 60; x0, x1 = np.searchsorted(ts, t + d0), np.searchsorted(ts, t + d1); w = up[x0:x1] == r.u; P_.append(px[x0:x1][w]); Z_.append(sz[x0:x1][w])
    out["pxs"], out["szs"] = P_, Z_; out["n"] = [len(v) for v in P_]; return out
S0 = S; rows = []
R4 = lambda s, z=1.5: (s.W == 240) & (s.L >= 30) & (s.z4 >= z) & (s.z30 >= z); R1 = lambda s, z=1.5: (s.W == 60) & (s.L >= 2) & (s.L <= 20) & (s.z4 >= z) & (s.z30 >= z)
for d0, d1 in ((1, 6), (5, 15), (15, 30), (15, 75), (30, 90)):
    S = sampled(d0, d1); rows += [line(f"4-hour, 30-120 min, 1.5+, filled {d0}-{d1}s after the mark", run(R4(S), .975)), line(f"hourly, 2-20 min, 1.5+, filled {d0}-{d1}s after the mark", run(R1(S), .975))]
S = S0; print("\n##### PART D\n=== D1. does speed matter? ==="); print(pd.DataFrame(rows).sort_values("rule").to_string(index=False))
rows = [line(f"4-hour, 30-120 min, {z:g}+ moves, <= {lim}, price +{s * 100:g}c", run(R4(S, z), lim, None, s)) for z in (1.25, 1.5, 1.75, 2) for lim, s in ((.975, 0), (.975, .005), (.975, .01), (.985, 0), (.96, 0))]
print("\n=== D2. 4-hour rule, worse prices and other limits ==="); print(pd.DataFrame(rows).to_string(index=False))
x = run(R4(S), .975); rng = np.random.default_rng(3); al = sorted(S.day.unique()); d = x.groupby("day").net.sum().reindex(al, fill_value=0).values; bs = rng.choice(d, (10000, len(d))).sum(1)
print(f"\n=== D3. the 4-hour rule (30-120 min left, 1.5+ moves on both, 0.975 or less): {len(x)} trades ===\n   resampling days: net ${d.sum():.0f}, 90% range ${np.percentile(bs, 5):.0f} .. ${np.percentile(bs, 95):.0f}")
h0 = H[(H.W == 240) & (H.L == 120) & (H.z4 >= 1.5) & (H.z30 >= 1.5)]; h1 = H[(H.W == 240) & (H.L == 60) & (H.z4 >= 1.5) & (H.z30 >= 1.5)]
print("   by window start (New York hour): trades / lost / net $ / avg price || long-run loss % at 1.5+ moves with 2h left, all years | 2025-26 || with 1h left, all | 2025-26")
for h in (0, 4, 8, 12, 16, 20):
    g = x[x.h == h]; f = lambda q: f"{q.lose.mean() * 100:.1f} (n {len(q)})"; print(f"     {h:02d}:00  {len(g)} / {int((g.win == 0).sum())} / {g.net.sum():+.0f} / {g.px.mean():.3f} || {f(h0[h0.h == h])} | {f(h0[(h0.h == h) & (h0.yr >= 2025)])} || {f(h1[h1.h == h])} | {f(h1[(h1.h == h) & (h1.yr >= 2025)])}")
print("   by asset: " + "; ".join(f"{k_} {len(g)} / {int((g.win == 0).sum())} / {g.net.sum():+.0f}" for k_, g in x.groupby("asset")) + "; by price: " + "; ".join(f"{k_} {len(g)} / {int((g.win == 0).sum())} / {g.net.sum():+.0f}" for k_, g in x.groupby(pd.cut(x.px, [0, .9, .94, .96, .976]), observed=True)))
q = H[(H.W == 240) & H.L.isin([30, 60, 120]) & (H.yr >= 2025)]; b25 = fit(feats(q), q.lose.values); xx = x.assign(wk=pd.to_datetime(x.day).dt.dayofweek >= 5); p25 = prob(feats(xx), b25); print(f"   expected losses with the 2020-24 model {x.p.sum():.1f}; with a model fitted on 2025-26 candles only {p25.sum():.1f}, expected net ${(x.stake * ((1 - p25) / x.px - 1 - a.fee_rate * (1 - x.px))).sum():.0f}")
print("   the overall market check for the same minutes: 1.5+ moves, 30-120 min left, ALL prices printed: " + "; ".join(f"{k_}: {len(g)} minutes, paid {g.vw.mean():.3f}, model loss {g.p.mean() * 100:.1f}%, actual {100 - g.win.mean() * 100:.1f}%" for k_, g in B[R4(B)].groupby(pd.cut(B[R4(B)].vw, [0, .95, .975, .99, 1]), observed=True)))
print(f"   money printed at 0.975 or less on the leading side in the minute traded: median ${np.median([S[(S.cid == r.cid) & (S.L == r.L)].usd.iloc[0] for r in x.itertuples()]):.0f}; windows with any qualifying minute: {S[R4(S)].cid.nunique()} of {S[S.W == 240].cid.nunique()}")
