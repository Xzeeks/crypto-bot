#!/usr/bin/env python3
"""c60_above_second_dimension.py — the close ("above") ladder's last hours: a looser distance plus a second condition (asked 2026-12-23).

    python research/scripts/c60_above_second_dimension.py [--data-dir research/data] > research/data/c60_above_second_dimension.txt

c57 found the last hour before the noon-ET close roughly break-even at 2.5-3+ typical moves. Here: does a second condition separate safe
from unsafe days well enough to allow a nearer level? Conditions are judged on 2020-2026 minute candles FIRST (thousands of days), and only
then priced on the logged order books (weeks), so the books are not used to choose the rule.
A 'move' = the 30-day daily sigma scaled to the time left (as in the live rule). 'recent' = the same built from the last 4 hours' minutes.
PART A: loss rates by distance and by each second condition.   PART B: a loss-probability model (fitted to 2024, checked on 2025-26).
PART C: real books: the simple rules, and 'buy only when the model says the price is cheap'.
"""
import argparse, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01); a = ap.parse_args()
NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; LEFT = (180, 120, 60, 45, 30, 15); ZG = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0])
K = {}; R = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); t0 = int(k.open_ts.iloc[0]); n = (int(k.open_ts.iloc[-1]) - t0) // 60 + 1
    c = np.full(n, np.nan); c[(k.open_ts.values.astype("int64") - t0) // 60] = k.close.values; c = pd.Series(c).ffill(limit=3).values
    r2 = pd.Series(np.diff(np.log(c), prepend=np.nan) ** 2); s4 = np.sqrt(r2.rolling(240, min_periods=200).mean().values); s1 = np.sqrt(r2.rolling(60, min_periods=50).mean().values)
    px = lambda t, c=c, t0=t0, n=n: (lambda i: np.where((i >= 0) & (i < n), c[np.clip(i, 0, n - 1)], np.nan))((np.asarray(t, dtype="int64") - t0) // 60 - 1)       # price known at time t = close of the minute that just ended
    d0 = datetime.fromtimestamp(t0, NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(int(k.open_ts.iloc[-1]), NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    # cm: midnight prices only: when Binance was offline at New York midnight (5 nights in 2020-21) use its last price before the outage; one missing price used to blank the 30-day volatility for a month (fixed 2026-12-27)
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); cm = pd.Series(c).ffill(limit=400).values; sig = pd.Series(np.log(pd.Series(px(mid, cm), index=dl)).diff().rolling(30).std())
    K[asset] = dict(px=px, s4=s4, s1=s1, t0=t0, n=n, sig=sig)
    for x in dl[31:]:
        noon = int(datetime(x.year, x.month, x.day, 12, tzinfo=NY).timestamp()); fin = float(px(noon + 60))                                                             # the 12:00 candle's close settles the ladder
        if not (fin > 0 and sig[x] > 0): continue
        for L in LEFT:
            t = noon - L * 60; i = (t - t0) // 60 - 1; s = c[i]; s24 = float(px(t - 86400)); s0 = float(px(noon - 6 * 3600))
            if s > 0 and s24 > 0 and s4[i] > 0: R.append((asset, x, L, s, sig[x], s4[i] * np.sqrt(1440), s1[i] * np.sqrt(1440), (s / s24 - 1) * 100, (s / s0 - 1) * 100, np.log(fin / s)))
R = pd.DataFrame(R, columns=["asset", "day", "L", "s", "sig", "sig4", "sig1", "r24", "am", "fin"]); R["yr"] = [d.year for d in R.day]; R["wkend"] = [d.weekday() >= 5 for d in R.day]; R["dow"] = [d.strftime("%a") for d in R.day]
R["ratio"] = R.sig4 / R.sig; R["vol"] = R.sig * np.sqrt(365) * 100
def lr(q, z, s="sig"):            # both sides pooled: a level z moves below and one z moves above
    m = q[s] * np.sqrt(q.L / 1440); return ((q.fin <= -z * m).sum() + (q.fin >= z * m).sum()) / (2 * max(len(q), 1)) * 100
print(f"##### c60 PART A: minute candles {R.day.min()} .. {R.day.max()}, ETH and BTC, both sides pooled. % of levels that ended on the WRONG side at noon New York. Break-even for a price p is 1 - p: 95c = 5%, 97c = 3%, 99c = 1%.")
print("\n=== A1. by distance, in moves built from the 30-day volatility | from the last 4 hours' volatility ===")
print(pd.DataFrame([{"min left": L, **{f"{z:g}": round(lr(R[R.L == L], z), 1) for z in ZG}, "|": "|", **{f"{z:g} recent": round(lr(R[R.L == L], z, "sig4"), 1) for z in ZG}} for L in LEFT]).to_string(index=False))
q0 = R[R.L == 60]; tq = q0.ratio.quantile([1 / 3, 2 / 3]).values
CON = {"all days": q0.L > 0, "weekend": q0.wkend, "weekday": ~q0.wkend, "30-day vol under 40": q0.vol < 40, "30-day vol 40-60": q0.vol.between(40, 60), "30-day vol over 60": q0.vol > 60, f"last 4h calm (ratio < {tq[0]:.2f})": q0.ratio < tq[0], "last 4h normal": q0.ratio.between(*tq), f"last 4h busy (ratio > {tq[1]:.2f})": q0.ratio > tq[1],
       "24h move under 2%": q0.r24.abs() < 2, "24h move over 4%": q0.r24.abs() > 4, "morning move under 0.5%": q0.am.abs() < 0.5, "morning move over 2%": q0.am.abs() > 2, "weekend and calm 4h": q0.wkend & (q0.ratio < tq[0]), "weekday and calm 4h": ~q0.wkend & (q0.ratio < tq[0]), "2025-26 all": q0.yr >= 2025, "2025-26 weekend": (q0.yr >= 2025) & q0.wkend, "2025-26 weekday": (q0.yr >= 2025) & ~q0.wkend, "2025-26 calm 4h": (q0.yr >= 2025) & (q0.ratio < tq[0])}
print("\n=== A2. one hour left, by a second condition (30-day moves) ==="); print(pd.DataFrame([{"days": n, "n": int(m.sum()), **{f"{z:g} moves": round(lr(q0[m], z), 1) for z in ZG}} for n, m in CON.items()]).to_string(index=False))
print("\n=== A3. one hour left, distance in RECENT moves, by the same conditions ==="); print(pd.DataFrame([{"days": n, "n": int(m.sum()), **{f"{z:g} recent": round(lr(q0[m], z, "sig4"), 1) for z in ZG}} for n, m in CON.items() if "calm" not in n or "weekend" in n]).to_string(index=False))

# ------------------------------------------------------------------ PART B: P(wrong side) as a smooth function
def feats(z30, z4, wk, L): return np.column_stack([np.ones(len(z30)), np.log(z30), np.log(z4), z30, z4, wk.astype(float), np.log(L / 60)])
def rows(q):
    X, y = [], []
    for z in np.arange(0.75, 4.01, 0.25):
        m = z * q.sig * np.sqrt(q.L / 1440)
        for sg in (-1, 1): X.append(feats(np.full(len(q), z), (m / (q.sig4 * np.sqrt(q.L / 1440))).values, q.wkend.values, q.L.values)); y.append(((q.fin * sg) >= m).values.astype(float))
    return np.vstack(X), np.concatenate(y)
def fit(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); g = X.T @ (y - p) - 1e-3 * b; H = (X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(X.shape[1]); st = np.linalg.solve(H, g); b += st
        if np.abs(st).max() < 1e-6: break
    return b
prob = lambda X, b: 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
fitq = R[R.L <= 120]; b24 = fit(*rows(fitq[fitq.yr <= 2024])); Xt, yt = rows(fitq[fitq.yr >= 2025]); pt = prob(Xt, b24); bk = pd.cut(pt, [0, .005, .01, .02, .03, .05, .08, .15, 1])
print("\n##### PART B: loss model fitted on 2020-24 (distance in 30-day and in recent moves, weekend, time left), checked on 2025-26")
print(pd.DataFrame({"p": pt, "y": yt}).groupby(bk, observed=True).agg(levels=("y", "size"), predicted_pct=("p", lambda v: round(v.mean() * 100, 2)), actual_pct=("y", lambda v: round(v.mean() * 100, 2))).to_string())
bb = b24                                            # the books use the 2020-24 fit, so nothing from the traded weeks is in it

# ------------------------------------------------------------------ PART C: books
c_ = sqlite3.connect(f"file:{P('books.sqlite')}?mode=ro", uri=True); B = pd.read_sql("SELECT ts, asset, event_date, strike, resolve_ts, spot, best_bid, best_bid_sz, best_ask, best_ask_sz FROM books WHERE family='above' AND resolve_ts - ts BETWEEN 120 AND 7200", c_); c_.close()
B = B[(B.spot > 0) & B.best_bid.notna() & B.best_ask.notna()].copy(); out = {}
for asset, k in K.items():
    for ev, rs in B[B.asset == asset][["event_date", "resolve_ts"]].drop_duplicates().itertuples(index=False):
        out[(asset, ev)] = float(k["px"](rs + 60)); 
B["fin"] = [out[x] for x in zip(B.asset, B.event_date)]; B = B[B.fin > 0].copy()
for asset, k in K.items():
    m = B.asset == asset; i = (B.ts[m].values - k["t0"]) // 60 - 1; i = np.clip(i, 0, k["n"] - 1); B.loc[m, "sig4"] = k["s4"][i] * np.sqrt(1440); B.loc[m, "sig"] = pd.to_datetime(B.event_date[m]).dt.date.map(k["sig"]).values; B.loc[m, "r24"] = (B.spot[m] / k["px"](B.ts[m].values - 86400) - 1) * 100
B = B[(B.sig > 0) & (B.sig4 > 0)].copy(); B["L"] = (B.resolve_ts - B.ts) / 60; B["below"] = B.strike < B.spot; B["d"] = np.log(B.strike / B.spot).abs(); q_ = np.sqrt(B.L / 1440); B["z"] = B.d / (B.sig * q_); B["z4"] = B.d / (B.sig4 * q_); B["ratio"] = B.sig4 / B.sig; B["vol"] = B.sig * np.sqrt(365) * 100
B["wk"] = pd.to_datetime(B.event_date).dt.day_of_week >= 5; B["px"] = np.where(B.below, B.best_ask, 1 - B.best_bid); B["sz"] = np.where(B.below, B.best_ask_sz, B.best_bid_sz); B["win"] = np.where(B.below, B.fin > B.strike, B.fin <= B.strike).astype(int); B["pct"] = B.d * 100
B = B[(B.px > 0.5) & (B.px <= 0.99) & (B.z > 0.3)].sort_values(["ts", "pct"]).reset_index(drop=True); B["p"] = prob(feats(B.z.values, B.z4.values, B.wk.values, B.L.values), bb); B["ev"] = (1 - B.p) / B.px - 1 - a.fee_rate * (1 - B.px)
nd = B.event_date.nunique();
def run(ok):
    x = B[ok.values].groupby(["asset", "below", "event_date"], as_index=False).first(); x["stake"] = np.minimum(a.cap, x.sz * x.px); x = x[x.stake >= 5].copy(); x["net"] = x.stake * (np.where(x.win == 1, 1 / x.px - 1, -1.0) - a.fee_rate * (1 - x.px)); return x
def line(n, x):
    if x.empty: return {"rule": n, "trades": 0}
    h = x.event_date < sorted(B.event_date.unique())[nd // 2]
    return {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "expected lost": round(x.p.sum(), 1), "avg price": round(x.px.mean(), 3), "moves": round(x.z.median(), 1), "% away": round(x.pct.median(), 1), "avg stake": round(x.stake.mean()), "net $": round(x.net.sum(), 1), "net/$ %": round(x.net.sum() / x.stake.sum() * 100, 1), "model net $": round((x.stake * x.ev).sum(), 1), "1st half $": round(x[h].net.sum(), 1), "2nd half $": round(x[~h].net.sum(), 1)}
H1 = B.L <= 60; calm = B.ratio < tq[0]; C = {}
for lim in (0.975,):
    for z in (1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0): C[f"last hour, {z:g}+ moves"] = H1 & (B.z >= z) & (B.px <= lim)
    for z in (1.5, 2.0, 2.5): C[f"last hour, {z:g}+ moves, calm last 4h"] = H1 & (B.z >= z) & (B.px <= lim) & calm; C[f"last hour, {z:g}+ moves, NOT calm"] = H1 & (B.z >= z) & (B.px <= lim) & ~calm
    for z in (1.5, 2.0, 2.5): C[f"last hour, {z:g}+ moves, weekend"] = H1 & (B.z >= z) & (B.px <= lim) & B.wk; C[f"last hour, {z:g}+ moves, weekday"] = H1 & (B.z >= z) & (B.px <= lim) & ~B.wk
    for z in (1.5, 2.0, 2.5): C[f"last hour, {z:g}+ RECENT moves"] = H1 & (B.z4 >= z) & (B.px <= lim); C[f"last hour, {z:g}+ in BOTH measures"] = H1 & (B.z4 >= z) & (B.z >= z) & (B.px <= lim)
    C["last hour, 2+ moves, vol under 60"] = H1 & (B.z >= 2) & (B.px <= lim) & (B.vol < 60); C["last hour, 2+ moves, vol over 60"] = H1 & (B.z >= 2) & (B.px <= lim) & (B.vol >= 60); C["last hour, 2+ moves, 24h move under 4%"] = H1 & (B.z >= 2) & (B.px <= lim) & (B.r24.abs() < 4)
print(f"\n##### PART C: logged order books, {nd} event-days ({B.event_date.min()} .. {B.event_date.max()}), ${a.cap:g} a trade or what the best price offers ($5 or more), first qualifying level per asset, side and day. 'expected lost' and 'model net' use the 2020-24 loss model.")
print("\n=== C1. simple rules, price 0.975 or less ==="); print(pd.DataFrame([line(n, run(m)) for n, m in C.items()]).to_string(index=False))
print("\n=== C2. buy when the model says it is cheap (expected return above a hurdle), price 0.80-0.99 ===")
print(pd.DataFrame([line(f"{h[0]}-{h[1]} min left, expected {e * 100:g}%+" + (f", loss chance under {pm * 100:g}%" if pm < 1 else ""), run((B.L > h[0]) & (B.L <= h[1]) & (B.ev >= e) & (B.p <= pm) & (B.px >= 0.8))) for h in ((2, 60), (2, 120)) for pm in (1, 0.03) for e in (0.01, 0.02, 0.03, 0.05)]).to_string(index=False))
print("\n=== C3. what the ladder charges against the model, last hour, every snapshot averaged per level (price band) ===")
g = B[H1].groupby(["asset", "event_date", "strike", "below"]).agg(px=("px", "mean"), p=("p", "mean"), win=("win", "first")).reset_index(); g["band"] = pd.cut(g.px, [.5, .8, .9, .95, .975, .99])
print(g.groupby("band", observed=True).agg(levels=("px", "size"), avg_price=("px", lambda v: round(v.mean(), 3)), market_loss_pct=("px", lambda v: round((1 - v.mean()) * 100, 1)), model_loss_pct=("p", lambda v: round(v.mean() * 100, 1)), actual_loss_pct=("win", lambda v: round((1 - v.mean()) * 100, 1))).to_string())
x = run(H1 & (B.z >= 2) & (B.px <= 0.975)); print("\nlosing trades, last hour, 2+ moves:"); print(x[x.win == 0][["asset", "event_date", "below", "strike", "L", "z", "z4", "ratio", "vol", "wk", "px", "stake", "p"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ C4: stress on 'buy when cheap', 2-120 min left
print("\n=== C4. stress test of 'expected return above a hurdle', 2-120 min left ===")
def pick(e, slip=0.0, b=bb, lo=0.80, L1=120, L0=2):
    B["_px"] = B.px + slip; B["_p"] = prob(feats(B.z.values, B.z4.values, B.wk.values, B.L.values), b); B["_ev"] = (1 - B._p) / B._px - 1 - a.fee_rate * (1 - B._px); keep = B.px.copy(); x = B[(B.L <= L1) & (B.L > L0) & (B._ev >= e) & (B._px <= 0.99) & (B.px >= lo)].groupby(["asset", "below", "event_date"], as_index=False).first()
    x["px"], x["p"], x["ev"] = x._px, x._p, x._ev; x["stake"] = np.minimum(a.cap, x.sz * x.px); x = x[x.stake >= 5].copy(); x["net"] = x.stake * (np.where(x.win == 1, 1 / x.px - 1, -1.0) - a.fee_rate * (1 - x.px)); return x
def fitL(q): return fit(*rows(q))
bw = {"fit 2020-24 (as above)": b24, "fit 2023-24 only": fitL(fitq[fitq.yr.isin([2023, 2024])]), "fit 2025 to Oct 2026": fitL(fitq[(fitq.yr >= 2025) & (fitq.day < datetime(2026, 11, 1).date())]), "fit 2020-24, 90-120 min only": fitL(fitq[(fitq.yr <= 2024) & (fitq.L == 120)])}
print(pd.DataFrame([line(f"{n}, hurdle {e * 100:g}%, price +{s * 100:g}c", pick(e, s, b)) for n, b in bw.items() for e, s in ((0.01, 0), (0.02, 0), (0.01, 0.005), (0.01, 0.01))]).to_string(index=False))
x = pick(0.01); rng = np.random.default_rng(1); d = x.groupby("event_date").net.sum().reindex(sorted(B.event_date.unique()), fill_value=0).values; bs = rng.choice(d, (10000, len(d))).sum(1)
print(f"\n   hurdle 1%: {len(x)} trades; day-by-day resampling: net ${d.sum():.0f}, 90% range ${np.percentile(bs, 5):.0f} .. ${np.percentile(bs, 95):.0f}, below zero in {(bs < 0).mean() * 100:.0f}% of draws; best 3 days ${np.sort(d)[-3:].sum():.0f}, worst day ${d.min():.0f}")
for nm, by in (("minutes left", pd.cut(x.L, [0, 60, 90, 110, 120])), ("price", pd.cut(x.px, [.79, .9, .95, .975, .99])), ("weekend", x.wk), ("asset", x.asset), ("side below", x.below)):
    print(f"   by {nm}: " + "; ".join(f"{k_}: {len(g)} trades, {int((g.win == 0).sum())} lost (expected {g.p.sum():.1f}), {g.net.sum():+.0f}" for k_, g in x.groupby(by, observed=True)))
q = R[(R.L == 120)]; print("\n   is the model right two hours out (10:00 New York)? 2025-26 only, by predicted loss: ", end=""); Xq, yq = rows(q[q.yr >= 2025]); pq = prob(Xq, b24); g = pd.DataFrame({"p": pq, "y": yq}).groupby(pd.cut(pq, [0, .01, .02, .05, .1, .2]), observed=True); print("; ".join(f"{k_}: predicted {v.p.mean() * 100:.1f}%, actual {v.y.mean() * 100:.1f}%" for k_, v in g))
print(f"   at the first look (118-120 min left) {int((x.L >= 118).sum())} of {len(x)} trades are taken; model net on all: ${(x.stake * x.ev).sum():.0f} on ${x.stake.sum():.0f} staked")
print("\n   the strictest check: model fitted ONLY on two-hours-left rows of 2025 to Oct 2026 (the busier recent mornings), trades with 90-120 min left")
bz = fitL(fitq[(fitq.yr >= 2025) & (fitq.day < datetime(2026, 11, 1).date()) & (fitq.L == 120)]); print(pd.DataFrame([line(f"hurdle {e * 100:g}%, price +{s * 100:g}c", pick(e, s, bz, L0=90)) for e, s in ((0.01, 0), (0.02, 0), (0.01, 0.005), (0.01, 0.01))]).to_string(index=False))
x = pick(0.01, L0=90); x["pz"] = prob(feats(x.z.values, x.z4.values, x.wk.values, x.L.values), bz); print(f"   the 2020-24 model's own {len(x)} trades with 90-120 min left, re-priced with that recent-mornings model: expected {x.pz.sum():.1f} losses instead of {x.p.sum():.1f}; expected net ${(x.stake * ((1 - x.pz) / x.px - 1 - a.fee_rate * (1 - x.px))).sum():.0f} instead of ${(x.stake * x.ev).sum():.0f}")
q = R[(R.L == 60) & (R.yr >= 2025)]; Xq, yq = rows(q); pq = prob(Xq, b24); g = pd.DataFrame({"p": pq, "y": yq}).groupby(pd.cut(pq, [0, .01, .02, .05, .1, .2]), observed=True); print("   and one hour out, 2025-26: " + "; ".join(f"{k_}: predicted {v.p.mean() * 100:.1f}%, actual {v.y.mean() * 100:.1f}%" for k_, v in g))
