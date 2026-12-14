#!/usr/bin/env python3
"""c38_vol_scaled_distance.py — a distance rule that moves with volatility, for the two touch-selling rules (asked 2026-12-13).

    python research/scripts/c38_vol_scaled_distance.py [--data-dir research/data] > research/data/c38_vol_scaled.txt

v1 sells levels a fixed % away (upside 3-7%, downside 4-7%). The idea here: require a level to be at least k 'typical moves' away,
where one typical move = the past 30 days' daily move (known at the day's start) scaled to the time left. In a wild market that is
further than v1's floor; in a calm one it is nearer, so it can take trades v1 does not.
PART A: 1-minute Binance candles since 2020, at each rule's standard entry time and inside v1's 24h condition: how often a level k
typical moves away was touched, by volatility band, next to v1's fixed distances. No Polymarket prices.
PART B: Polymarket chart prices (c34, about four months): the rule traded with real prices, next to v1. Taker price = chart midpoint
+ typical half-spread; $50 a trade; one trade per rule per asset per day (first level to qualify, nearest first); fee rate 0.01.
"""
import argparse, json, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"])
VB = [0, 40, 60, 80, np.inf]; VL = ["vol < 40", "40..60", "60..80", "> 80"]; KS = (1.5, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0)
def gap(px):
    e = [0.90, 0.95, 0.975, 0.99]; return np.array([0.005, 0.010, 0.007, 0.0055, 0.0015])[np.searchsorted(e, px)]
K = {}; A = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(m, kts=kts, kcl=kcl):
        m = np.asarray(m, dtype="int64"); i = np.searchsorted(kts, m); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == m), kcl[i2], np.nan)
    d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); dc = pd.Series(close_at(mid), index=dl).ffill(); sig = np.log(dc).diff().rolling(30).std() * 100
    K[asset] = dict(kts=kts, khi=khi, klo=klo, close_at=close_at, sig=sig)
    for x in dl[31:-1]:
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp())
        for H in (9, 6):
            t = end - H * 3600; i0, i1 = np.searchsorted(kts, t), np.searchsorted(kts, end)
            if i1 - i0 < H * 60 * 0.98: continue
            s = close_at([t - 60])[0]; s24 = close_at([t - 86400 - 60])[0]
            if not (s > 0 and s24 > 0 and sig[x] > 0): continue
            A.append((asset, x, H, (s / s24 - 1) * 100, sig[x], (khi[i0:i1].max() / s - 1) * 100, (1 - klo[i0:i1].min() / s) * 100))
A = pd.DataFrame(A, columns=["asset", "day", "H", "r24", "sig", "up", "dn"]); A["yr"] = [d.year for d in A.day]; A["vol"] = A.sig * np.sqrt(365); A["tm"] = A.sig * np.sqrt(A.H / 24); A["vb"] = pd.cut(A.vol, VB, labels=VL)
A = A[~A.day.astype(str).isin(FED) | (A.H != 9)]                                    # the live rule takes no sell-upside on Fed decision days
U = A[(A.H == 9) & (A.r24 >= -4) & (A.r24 <= 2)].copy(); U["exc"] = U.up; D = A[(A.H == 6) & (A.r24 >= -2)].copy(); D["exc"] = D.dn
print(f"##### c38 volatility-scaled distance. PART A: Binance 1m candles {A.day.min()} .. {A.day.max()}; ETH and BTC pooled; days inside v1's 24h condition; sell-upside without Fed days")
print("'typical move' = the past 30 days' daily move scaled to the time left at entry (9h for sell upside, 6h for sell downside). vol = the same 30-day figure, annualised %.\n")
for nm, X, fixed in (("SELL UPSIDE (9h left)", U, (3, 4, 5, 6)), ("SELL DOWNSIDE (6h left)", D, (4, 5, 6, 7))):
    print(f"=== A1. {nm}: % of days a level was touched, by volatility band ===")
    rows = []
    for vb in VL + ["all"]:
        q = X if vb == "all" else X[X.vb == vb]; o = {"band": vb, "days": len(q), "one typical move, %": round(q.tm.median(), 2)}
        for p in fixed: o[f"fixed {p}%"] = round((q.exc >= p).mean() * 100, 1)
        for k_ in KS: o[f"{k_:g} moves"] = round((q.exc >= k_ * q.tm).mean() * 100, 1)
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
    print("   distance in % that each multiple works out to (median per band): " + "; ".join(f"{vb}: " + ", ".join(f"{k_:g}x = {(k_ * X[X.vb == vb].tm).median():.1f}%" for k_ in (2, 2.5, 3, 3.5)) for vb in VL))
    for k_ in (2.25, 2.5, 3.0, 3.5):
        print(f"   {k_:g} moves by year (% touched): " + "; ".join(f"{y}: {(q.exc >= k_ * q.tm).mean() * 100:.1f}" for y, q in X.groupby("yr")) + f";  ETH {(X[X.asset == 'ethereum'].exc >= k_ * X[X.asset == 'ethereum'].tm).mean() * 100:.1f}, BTC {(X[X.asset == 'bitcoin'].exc >= k_ * X[X.asset == 'bitcoin'].tm).mean() * 100:.1f}")
    lo = fixed[0]; L_ = X[np.maximum(lo, 2.25 * X.tm) <= 7]; t_ = L_.exc >= np.maximum(lo, 2.25 * L_.tm)                # added 2026-12-15: the live rule's nearest allowed distance
    print(f"   THE LIVE RULE's nearest allowed level (the further of {lo}% and 2.25 moves, where that is within 7%): touched on {t_.mean() * 100:.1f}% of {len(L_)} days ({int(t_.sum())} days); by year: " + "; ".join(f"{y}: {t_[q.index].mean() * 100:.1f}" for y, q in L_.groupby("yr")) + "; by vol band: " + "; ".join(f"{vb}: {t_[q.index].mean() * 100:.1f}" for vb, q in L_.groupby("vb", observed=True)) + f"; ETH {t_[L_.asset == 'ethereum'].mean() * 100:.1f}, BTC {t_[L_.asset == 'bitcoin'].mean() * 100:.1f}")
    print(f"   v1's nearest level ({lo}%) by year (% touched): " + "; ".join(f"{y}: {(q.exc >= lo).mean() * 100:.1f}" for y, q in X.groupby("yr")))
    print(f"   a floor under the multiple, so a calm market cannot pull the level in too close: 2.5 moves but never nearer than 2%: {(X.exc >= np.maximum(2.5 * X.tm, 2)).mean() * 100:.1f}%; 3 moves, never nearer than 2%: {(X.exc >= np.maximum(3 * X.tm, 2)).mean() * 100:.1f}%;"
          f" calm band only (vol < 40): 2.5 moves {(X[X.vol < 40].exc >= 2.5 * X[X.vol < 40].tm).mean() * 100:.1f}% at a median {(2.5 * X[X.vol < 40].tm).median():.1f}% away, against fixed {lo}% {(X[X.vol < 40].exc >= lo).mean() * 100:.1f}%\n")

# ------------------------------------------------------------------ PART B
pc = duckdb.connect(P("price_history.duckdb"), read_only=True); ROWS = []
for asset, pre in PRE.items():
    k = K[asset]; kts, khi, klo, close_at = k["kts"], k["khi"], k["klo"], k["close_at"]
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets").df(); dd.close(); m["event_date"] = m.event_date.str[:10]
    x = pc.execute("SELECT condition_id, ts, p FROM px WHERE family = 'hit' AND asset = ? AND res BETWEEN 1 AND 1800", [asset]).df().merge(m, on="condition_id")
    x["spot"] = close_at((x.ts.values // 60) * 60 - 60); x = x[x.spot.notna() & x.outcome.notna()].copy(); ta = {}
    for r in m.itertuples():
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we))
        if i1 > i0:
            h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
            if h.any(): ta[r.condition_id] = int(kts[i0:i1][np.argmax(h)]) + 60
    x = x[x.ts < x.condition_id.map(ta).fillna(np.inf)].copy()
    x["hours"] = (x.we - x.ts) / 3600; x["pct"] = np.where(x.direction == "↑", (x.strike - x.spot) / x.spot * 100, (x.spot - x.strike) / x.spot * 100)
    x["r24"] = (x.spot / close_at(((x.ts.values - 86400) // 60) * 60) - 1) * 100
    de = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; x["sig"] = de.map(k["sig"]).values; x["asset"] = asset
    ROWS.append(x[(x.hours > 0) & (x.pct > 0) & x.r24.notna() & (x.sig > 0)])
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True)
Q["no"] = (1 - Q.p) + gap((1 - Q.p).values); Q["z"] = Q.pct / (Q.sig * np.sqrt(Q.hours / 24)); Q["up"] = Q.direction == "↑"; Q["vol"] = Q.sig * np.sqrt(365); Q["vb"] = pd.cut(Q.vol, VB, labels=VL)
Q = Q[(Q.no > 0.5) & (Q.no <= 0.975 + 1e-9)]; days = sorted(Q.event_date.unique())
wu = Q.up & (Q.hours >= 3) & (Q.hours <= 9) & (Q.r24 >= -4) & (Q.r24 <= 2) & ~Q.event_date.isin(FED); wd = ~Q.up & (Q.hours >= 2) & (Q.hours <= 6) & (Q.r24 >= -2)
def run(ok):
    x = Q[ok.values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["win"] = 1 - x.outcome
    x["net"] = a.cap * (np.where(x.win == 1, 1 / x.no - 1, -1.0) - a.fee_rate * (1 - x.no)); return x
def line(n, x):
    if x.empty: return {"book": n, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"book": n, "trades": len(x), "losses": int((x.win == 0).sum()), "avg price": round(x.no.mean(), 4), "median % away": round(x.pct.median(), 2), "median moves away": round(x.z.median(), 2), "net $": round(x.net.sum(), 2), "net/$ %": round(x.net.sum() / (a.cap * len(x)) * 100, 1), "days": len(d), "worst day $": round(d.min(), 2)}
print(f"\n##### PART B: Polymarket chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}); ${a.cap:g} a trade; No at 0.975 or less; v1's windows and 24h conditions; no sell-upside on Fed days.")
print("'moves away' here uses the time left at the snapshot, so a level qualifies later in the window as time runs down.")
B = {}
for nm, w, v1b in (("SELL UPSIDE", wu, (3, 7)), ("SELL DOWNSIDE", wd, (4, 7))):
    rows = [line(f"v1: fixed {v1b[0]}-{v1b[1]}% away", run(w & (Q.pct >= v1b[0]) & (Q.pct <= v1b[1])))]; B[(nm, "v1")] = run(w & (Q.pct >= v1b[0]) & (Q.pct <= v1b[1]))
    for k_ in (2.0, 2.5, 3.0, 3.5):
        B[(nm, k_)] = run(w & (Q.z >= k_) & (Q.pct >= 1.5) & (Q.pct <= 9)); rows.append(line(f"at least {k_:g} moves away (any % from 1.5 to 9)", B[(nm, k_)]))
    for k_ in (2.25, 2.5, 3.0):
        B[(nm, f'in{k_:g}')] = run(w & (Q.z >= k_) & (Q.pct >= v1b[0]) & (Q.pct <= v1b[1]))
        rows.append(line(f"at least {k_:g} moves AND inside v1's {v1b[0]}-{v1b[1]}% band (only tightens)", run(w & (Q.z >= k_) & (Q.pct >= v1b[0]) & (Q.pct <= v1b[1]))))
    print(f"\n=== B1. {nm} ==="); print(pd.DataFrame(rows).to_string(index=False))
    for key, lab in (("v1", "v1"), (2.5, "2.5 moves"), (3.0, "3 moves")):
        x = B[(nm, key)]; print(f"   {lab:9s} by volatility band (trades / losses / median % away / net $): " + "; ".join(f"{vb}: {len(q)} / {int((q.win == 0).sum())} / {q.pct.median():.1f}% / {q.net.sum():+.0f}" for vb, q in x.groupby("vb", observed=True)))
    x, v = B[(nm, 2.5)], B[(nm, "v1")]; kx = set(zip(x.asset, x.event_date)); kv = set(zip(v.asset, v.event_date))
    new = x[[k_ not in kv for k_ in zip(x.asset, x.event_date)]]; gone = v[[k_ not in kx for k_ in zip(v.asset, v.event_date)]]
    print(f"   2.5 moves against v1: {len(new)} asset-days it trades that v1 does not ({int((new.win == 0).sum())} losses, net ${new.net.sum():+.0f}, median {new.pct.median():.1f}% away, avg price {new.no.mean():.3f}); "
          f"{len(gone)} asset-days v1 trades that it skips ({int((gone.win == 0).sum())} losses, net ${gone.net.sum():+.0f}, median {gone.pct.median():.1f}% away)")
    lo_ = pd.concat([B[(nm, k_)][B[(nm, k_)].win == 0].assign(book=str(k_)) for k_ in ("v1", 2.0, 2.5, 3.0, 3.5, "in2.25")])
    if len(lo_): print("   losing trades:"); print(lo_[["book", "asset", "event_date", "strike", "hours", "pct", "z", "vol", "no", "r24"]].round(2).to_string(index=False))
