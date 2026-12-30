#!/usr/bin/env python3
"""c81_updown_history.py — the 4-hour rules on months they have never seen, June to December 2026 (asked 2026-12-30).
    python research/scripts/c81_updown_history.py > research/data/c81_updown_history.txt        (needs updown_history.duckdb from c80)
Three frozen rules, nothing changed: today's live rule (c62), P price rule and R resting order (c78). They were picked on 22 Nov - 30 Dec, so everything before 22 November is a real
out-of-sample test. Fills are real trades printed 15-75 s after the signal, as in c62 and c78 BOOK 1. Loss model: c62's, fitted on 2020-24 candles. Up to $50 a window.
Also: loose and tight spells since June, whether they line up with the 'hit' ladders (c79), and whether the last week's prices tell which spell the next week will be."""
import contextlib, io, math, runpy, sys
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300); D = "research/data/"; NEWDAY = "2026-11-22"; rng = np.random.default_rng(5)
sys.argv = ["c78"]
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path("research/scripts/c78_updown_two_paper.py")
gl = G["at"].__globals__; c62 = gl["g"]; ok, take62 = c62["ok"], c62["take"]; at, limP, bidR, prints, take, through, row, Q = (G[k] for k in ("at", "limP", "bidR", "prints", "take", "through", "row", "Q"))
for x in ("btc", "eth"):                                     # the same price class on a longer candle history
    parts = []
    for n in (f"census_{x}.duckdb", f"{x}_hit.duckdb", f"{x}_above.duckdb"): d = duckdb.connect(D + n, read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines WHERE open_ts >= 1776000000").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); s = gl["K"][x]; s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60; c = np.full(s.n, np.nan); c[i] = k.close.values; ty = np.full(s.n, np.nan); ty[i] = (k.high.values + k.low.values + k.close.values) / 3
    s.c, s.ty = pd.Series(c).ffill(limit=2).values, pd.Series(ty).ffill(limit=2).values; r2 = pd.Series(np.diff(np.log(s.c), prepend=np.nan) ** 2); s.s30 = np.sqrt(r2.rolling(43200, min_periods=20000).mean().values); s.s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values)
K = gl["K"]; con = duckdb.connect(D + "updown_history.duckdb", read_only=True); M = con.execute("SELECT * FROM markets WHERE win_min = 240 AND outcome IS NOT NULL ORDER BY t0, asset").df(); F = con.execute("SELECT f.condition_id c, f.ts, f.price, f.size, f.side, f.label FROM fills f JOIN markets m USING (condition_id) WHERE f.ts BETWEEN m.t1 - 7300 AND m.t1 - 1700 ORDER BY f.ts").df(); nall = con.execute("SELECT condition_id c, count(*) n, sum(price * size) usd FROM fills GROUP BY 1").df().set_index("c"); con.close()
F["buyup"] = ((F.side == "BUY") == (F.label == "Up")).astype(float); F["pu"] = np.where(F.label == "Up", F.price, 1 - F.price); gl["FG"] = {c: x[["ts", "pu", "size", "buyup"]].to_numpy(float) for c, x in F.groupby("c")}
T, W, X = {"today": [], "price": [], "resting": []}, [], []
for m in M.itertuples():
    k = K[m.asset]; e = (int(m.t1) - k.t0) // 60
    if e > k.n: continue
    ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); day = ny.strftime("%Y-%m-%d"); a0, a1 = k.ty[(int(m.t0) - k.t0) // 60 - 1], k.ty[e - 1]; got = {q: False for q in T}; lead = trad = False
    for L in range(120, 29, -1):
        t = m.t1 - L * 60; s = at(m, t)
        if s is None: continue
        pr = None
        if min(s[1], s[2]) >= .75:
            pr = prints(m.condition_id, t, s[0], True)
            if pr: z = sum(b for _, b in pr); X.append((m.condition_id, day, L, s[1], s[2], sum(a * b for a, b in pr) / z, s[5], float((m.outcome == 1) == s[0])))
        if ok(s[:5]):
            lead = True
            if not got["today"]:
                st, sh = take62(pr if pr is not None else prints(m.condition_id, t, s[0], True))
                if st >= 5: T["today"].append(row(m, s, st / sh, st, True)); got["today"] = True
        if not got["price"] and (x := limP(s)) is not None:
            st, sh = take(pr if pr is not None else prints(m.condition_id, t, s[0], True), x)
            if st >= 5: T["price"].append(row(m, s, st / sh, st, True)); got["price"] = True
        if not got["resting"] and (x := bidR(s)) is not None:
            st = through(m.condition_id, t, s[0], x)
            if st >= 5: T["resting"].append(row(m, s, x, st, False)); got["resting"] = True
    W.append((m.condition_id, day, m.asset, lead, float((a1 >= a0) == (m.outcome == 1)), k.s30[e - 121] * math.sqrt(1440) * 100, k.s4[e - 121] / k.s30[e - 121], nall.n.get(m.condition_id, 0), nall.usd.get(m.condition_id, 0.)))
W = pd.DataFrame(W, columns="c day a lead match s30 ratio n usd".split()); X = pd.DataFrame(X, columns="c day L z30 z4 px risk win".split()); T = {k: pd.DataFrame(v) for k, v in T.items()}; per = lambda d: f"{d[5:7]}-{'a' if int(d[8:]) <= 15 else 'b'}"
for q in (W, X, *T.values()): q["per"] = q.day.map(per)
o = sorted(W.per.unique()); days = sorted(W.day.unique()); nd = W.groupby("per").day.nunique()
Y = X[(X.z30 >= 1) & (X.z4 >= 1) & (X.px > .5)].groupby(["c", "day", "per"], as_index=False).agg(px=("px", "mean"), z30=("z30", "mean"), z4=("z4", "mean"), L=("L", "mean")); y = np.log(1.001 - Y.px).values; C = np.column_stack([np.ones(len(Y)), np.log(Y.z30), np.log(Y.z4), np.log(Y.L)]); E = np.column_stack([(Y.per == p).astype(float) for p in o]); Z = np.column_stack([C, (E - E.mean(0))[:, 1:]]); bb, *_ = np.linalg.lstsq(Z, y, rcond=None); e = y - Z @ bb; Pi = np.linalg.pinv(Z.T @ Z); S = np.zeros_like(Pi)
for d in Y.day.unique(): q = (Y.day == d).values; v = Z[q].T @ e[q]; S += np.outer(v, v)
V = Pi @ S @ Pi; w = E.mean(0); ef = np.r_[0, bb[4:]]; Lm = np.zeros((len(o), Z.shape[1])); [Lm.__setitem__((i, 3 + i), 1) for i in range(1, len(o))]; Lm[:, 4:] -= w[1:]; ctr = ef @ w; se = np.sqrt(np.einsum("ij,jk,ik->i", Lm, V, Lm)); gap = pd.Series(np.exp(ef - ctr), o)
def cel(q): return f"{len(q)} / {int((q.win == 0).sum())} / {q.net.sum():+.0f}"
print(f"##### c81 4-hour markets, {days[0]} .. {days[-1]}, {len(W):,} windows. Half-months: a = days 1-15, b = 16 on. The rules were picked on days from {NEWDAY}"); g = W.groupby("per"); H = pd.DataFrame({"windows": g.size(), "typical day's move %": g.s30.median().round(2), "recent/30-day": g.ratio.median().round(2), "Binance agrees with result %": (g.match.mean() * 100).round(1), "trades a window": g.n.median().round(), "$ a window": g.usd.median().round(), "big lead %": (g.lead.mean() * 100).round(), "gap to $1 vs average": [f"x{v:.2f} [{v * np.exp(-1.64 * q):.2f}-{v * np.exp(1.64 * q):.2f}]" for v, q in zip(gap, se)]}).reindex(o)
for n, q in T.items(): H[f"{n}: trades/lost/net"] = [cel(q[q.per == p]) for p in o]
print(H.to_string())
def boot(q, ds): v = q.groupby("day").net.sum().reindex(ds).fillna(0).values; r = v[rng.integers(0, len(v), (4000, len(v)))].sum(1); return f"{np.quantile(r, .05):+.0f} to {np.quantile(r, .95):+.0f}"
rows = []
for n, q in T.items():
    for lab, ds in (("UNSEEN: 1 Jun - 21 Nov", [d for d in days if d < NEWDAY]), ("picked on: 22 Nov on", [d for d in days if d >= NEWDAY])):
        z = q[q.day.isin(ds)]; rows.append({"rule": n, "period": lab, "days": len(ds), "trades": len(z), "a day": round(len(z) / len(ds), 1), "lost": int((z.win == 0).sum()), "expected lost": round(z.risk.sum(), 1), "avg price": round(z.price.mean(), 3), "break-even lost": round((z.stake * (1 - z.price)).sum() / z.stake.mean(), 1), "staked $": round(z.stake.sum()), "net $": round(z.net.sum()), "90% range": boot(z, ds), "net per $ %": round(z.net.sum() / z.stake.sum() * 100, 1), "worst day": round(z.groupby("day").net.sum().min())})
print("\n=== the three rules, unseen months against the days they were picked on ==="); print(pd.DataFrame(rows).to_string(index=False)); lo = set(gap.sort_values().index[:len(o) // 2]); rows = []
for n, q in T.items():
    for lab, z, dd in (("tighter half", q[q.per.isin(lo) & (q.day < NEWDAY)], [d for d in days if per(d) in lo and d < NEWDAY]), ("looser half", q[~q.per.isin(lo) & (q.day < NEWDAY)], [d for d in days if per(d) not in lo and d < NEWDAY])): rows.append({"rule": n, "unseen months": lab, "days": len(dd), "trades": len(z), "lost": int((z.win == 0).sum()), "expected lost": round(z.risk.sum(), 1), "net $": round(z.net.sum()), "90% range": boot(z, dd), "net per $ %": round(z.net.sum() / z.stake.sum() * 100, 1)})
print("\n=== the same by loose and tight half-months, unseen only ==="); print(pd.DataFrame(rows).to_string(index=False))
print("\n=== by window (New York start), all months: trades / lost / net ==="); print(pd.DataFrame({n: q.groupby("window").apply(cel) for n, q in T.items()}).to_string())
print("\n=== the loss model against what happened, all minutes' first look per window, lead 1.5+ on both ==="); z = X[(X.z30 >= 1.5) & (X.z4 >= 1.5)].sort_values("L", ascending=False).groupby("c").first(); z["mo"] = z.day.str[5:7]; print("   " + "; ".join(f"{q}: est {v.risk.mean() * 100:.1f}%, lost {(v.win == 0).mean() * 100:.1f}% of {len(v)}" for q, v in z.groupby("mo")) + f"; all: est {z.risk.mean() * 100:.1f}%, lost {(z.win == 0).mean() * 100:.1f}%")
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path("research/scripts/c79_hit_price_history.py")
hg = pd.Series(h["gap"], h["o"]); j = pd.DataFrame({"hit": hg, "4-hour": gap}).dropna(); print(f"\n=== do the 4-hour and 'hit' markets loosen and tighten together? half-months since 18 August ===\n{j.round(2).T.to_string()}\n   correlation of the logs {np.corrcoef(np.log(j.hit), np.log(j['4-hour']))[0, 1]:+.2f} ({len(j)} half-months)")
Y["res"] = y - C @ bb[:4]; dg = Y.groupby("day").res.agg(["sum", "size"]).reindex(days).fillna(0); wk = dg.rolling(7, min_periods=5).sum(); tr = (wk["sum"] / wk["size"].clip(lower=1)).shift(1); fw = (wk["sum"] / wk["size"].clip(lower=1)).shift(-7); q = pd.DataFrame({"past": tr, "next": fw}).dropna(); print(f"\n=== can the last 7 days' prices tell the next 7 days'? correlation {q.past.corr(q.next):+.2f} (overlapping days)"); med = tr.expanding(30).median(); rows = []
for n, z in T.items():
    z = z.assign(past=z.day.map(tr), m=z.day.map(med)).dropna(subset=["past", "m"]); z = z[z.day < NEWDAY]
    for lab, v in (("last week looser than usual", z[z.past >= z.m]), ("last week tighter than usual", z[z.past < z.m])): rows.append({"rule": n, "unseen months": lab, "trades": len(v), "lost": int((v.win == 0).sum()), "expected lost": round(v.risk.sum(), 1), "net $": round(v.net.sum()), "net per $ %": round(v.net.sum() / max(v.stake.sum(), 1) * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False)); print("\nlosing trades of today's rule:"); print(T["today"][T["today"].win == 0][["asset", "day", "window", "side", "left", "lead30", "lead4", "price", "stake", "risk", "net"]].to_string(index=False))
print("\n=== stress, unseen months (1 Jun - 21 Nov): net $ | per $ staked ==="); rows = []; ud = [d for d in days if d < NEWDAY]
for n, q in T.items():
    q = q[q.day < NEWDAY]; f = lambda x, c=0.0: x.stake * (x.win / (x.price + c) - 1 - (0.01 * (1 - x.price) if n != "resting" else 0)); s = lambda v, x: f"{v.sum():+.0f} | {v.sum() / x.stake.sum() * 100:.1f}%"; b = q.sort_values("net").iloc[:-10]; mo = q.groupby(q.day.str[5:7]).net.sum()
    rows.append({"rule": n, "as is": s(q.net, q), "1c worse": s(f(q, .01), q), "2c worse": s(f(q, .02), q), "without the 10 best trades": s(b.net, b), "only bought at 90c+": s(q.net[q.price >= .9], q[q.price >= .9]), "only under 90c": s(q.net[q.price < .9], q[q.price < .9]) if (q.price < .9).any() else "-", "BTC": s(q.net[q.asset == "BTC"], q[q.asset == "BTC"]), "ETH": s(q.net[q.asset == "ETH"], q[q.asset == "ETH"]), "months up/down": f"{(mo > 0).sum()}/{(mo <= 0).sum()}", "deepest fall $": round((q.sort_values(["day", "window"]).net.cumsum() - q.sort_values(["day", "window"]).net.cumsum().cummax()).min())})
print(pd.DataFrame(rows).T.to_string(header=False)); z = T["today"]; z = z[(z.day >= "2026-06-16") & (z.day <= "2026-08-15")]; print(f"   today's rule 16 Jun - 15 Aug: {cel(z)}; at $10 a trade, unseen months: net ${(np.minimum(10, T['today'].stake) / T['today'].stake * T['today'].net)[T['today'].day < NEWDAY].sum():+.0f} in {len(ud)} days")
