#!/usr/bin/env python3
"""c39_last_hour.py — selling touch levels in the last hour or two before midnight New York (asked 2026-12-13).

    python research/scripts/c39_last_hour.py research/data/books.sqlite [--data-dir research/data] > research/data/c39_last_hour.txt

The question: a level about 1% away with under an hour left has No on offer near 98c. Is that a better trade than the rules we run?
PART A (odds): 1-minute Binance candles since 2020. With H minutes left, how often is a level k typical moves away touched before
midnight? One typical move = the past 30 days' daily move x sqrt(time left / 24h). Measured directly at each H, not scaled from 6-9h.
PART B (prices): the logged order books. For every level and event-day, the first snapshot inside each time bucket: what No costs
there, next to the seven-year odds for the same distance and time left, and what the bet actually did.
PART C: simple rules traded on the logged books ($50 a trade at the best offer, one trade per asset per direction per day).
No filter on the 24h move unless stated. Never a level already touched. Taker fee rate 0.01.
"""
import argparse, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
MB = [0, 1, 1.5, 2, 2.5, 3, 4, 6, np.inf]; ML = ["under 1", "1-1.5", "1.5-2", "2-2.5", "2.5-3", "3-4", "4-6", "6+"]; HM = (120, 60, 30, 15)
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
        for H in HM + (360, 540):
            t = end - H * 60; i0, i1 = np.searchsorted(kts, t), np.searchsorted(kts, end)
            if i1 - i0 < H * 0.98: continue
            s = close_at([t - 60])[0]; s24 = close_at([t - 86400 - 60])[0]
            if not (s > 0 and s24 > 0 and sig[x] > 0): continue
            A.append((asset, x.year, H, (s / s24 - 1) * 100, sig[x], (khi[i0:i1].max() / s - 1) * 100, (1 - klo[i0:i1].min() / s) * 100))
A = pd.DataFrame(A, columns=["asset", "yr", "H", "r24", "sig", "up", "dn"]); A["tm"] = A.sig * np.sqrt(A.H / 1440); A["vol"] = A.sig * np.sqrt(365)
print(f"##### c39 last hour. PART A: Binance 1m candles since 2020, {len(A[A.H == 60]) // 2:,} days x 2 assets. % of days a level k typical moves away was touched in the time left.")
print("(6h and 9h are the times the current rules open, for comparison. If time scaled perfectly, each column would read the same down the page.)")
for nm, col in (("UP (reach) levels", "up"), ("DOWN (dip) levels", "dn")):
    rows = []
    for H in (540, 360) + HM:
        q = A[A.H == H]; o = {"time left": f"{H // 60}h" if H >= 120 else f"{H} min", "one typical move, % (median)": round(q.tm.median(), 2)}
        for k_ in (1, 1.5, 2, 2.5, 3, 4, 6): o[f"{k_:g} moves"] = round((q[col] >= k_ * q.tm).mean() * 100, 2)
        rows.append(o)
    print(f"-- {nm}"); print(pd.DataFrame(rows).to_string(index=False))
q = A[A.H == 60]; print("\n60 min left, by year (% touched; up | down): " + "; ".join(f"{y}: 1.5 moves {(g.up >= 1.5 * g.tm).mean() * 100:.1f} | {(g.dn >= 1.5 * g.tm).mean() * 100:.1f}, 3 moves {(g.up >= 3 * g.tm).mean() * 100:.2f} | {(g.dn >= 3 * g.tm).mean() * 100:.2f}" for y, g in q.groupby("yr")))
print("60 min left, in plain % distance (% touched; up | down): " + "; ".join(f"{p}%: {(q.up >= p).mean() * 100:.2f} | {(q.dn >= p).mean() * 100:.2f}" for p in (0.5, 0.75, 1, 1.25, 1.5, 2, 3)))
print("   the same when 30-day volatility is above 60: " + "; ".join(f"{p}%: {(q[q.vol > 60].up >= p).mean() * 100:.2f} | {(q[q.vol > 60].dn >= p).mean() * 100:.2f}" for p in (0.5, 0.75, 1, 1.25, 1.5, 2, 3)))
def hist(direction, H, mv):
    q = A[A.H == H]; return float((q["up" if direction == "↑" else "dn"] >= mv * q.tm).mean())

# ------------------------------------------------------------------ PART B / C: logged books
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True); B = []
for asset, pre in PRE.items():
    k = K[asset]; kts, khi, klo, close_at = k["kts"], k["khi"], k["klo"], k["close_at"]
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True); m = dd.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets WHERE outcome IS NOT NULL").df(); dd.close()
    m["event_date"] = m.event_date.str[:10]; ta = []
    for r in m.itertuples():
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we)); h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
        ta.append(int(kts[i0:i1][np.argmax(h)]) + 60 if i1 > i0 and h.any() else np.inf)
    m["touch_ts"] = ta
    b = pd.read_sql("SELECT ts, event_date, direction, strike, spot, best_bid, best_bid_sz FROM books WHERE family='hit' AND asset=? AND spot IS NOT NULL AND best_bid IS NOT NULL", con, params=(asset,)).merge(m, on=["event_date", "direction", "strike"])
    b = b[(b.ts < b.touch_ts) & (b.ts < b.we) & (b.ts >= b.we - 2 * 3600)].copy(); b["mins"] = (b.we - b.ts) / 60
    b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100); b = b[b.pct > 0]
    de = pd.to_datetime(b.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; b["sig"] = de.map(k["sig"]).values; b["mv"] = b.pct / (b.sig * np.sqrt(b.mins / 1440))
    b["r24"] = (b.spot / close_at(((b.ts.values - 86400) // 60) * 60) - 1) * 100; b["no"] = 1 - b.best_bid; b["usd_best"] = b.best_bid_sz * b.no; b["asset"] = asset; B.append(b)
B = pd.concat(B, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True); B["win"] = 1 - B.outcome; days = sorted(B.event_date.unique())
B["net1"] = np.where(B.win == 1, 1 / B.no - 1, -1.0) - a.fee_rate * (1 - B.no)
print(f"\n\n##### PART B: logged order books, {len(days)} event-days ({days[0]} .. {days[-1]}). One row per level, event-day and time bucket: its first snapshot in the bucket.")
print("price = median best offer for No; pays % = 1 - price; hist loss % = seven-year touch rate for the same typical moves and the bucket's starting time; seen = what those bets did.")
TB = [(60, 120, 120, "1-2h"), (30, 60, 60, "30-60 min"), (15, 30, 30, "15-30 min"), (0, 15, 15, "under 15 min")]
for dnm, dsel in (("UP (reach) levels", B.direction == "↑"), ("DOWN (dip) levels", B.direction == "↓")):
    rows = []
    for lo, hi, H, lab in TB:
        x = B[dsel & (B.mins > lo) & (B.mins <= hi) & (B.no < 0.9995) & (B.no > 0.5)].groupby(["asset", "event_date", "strike"], as_index=False).first(); x["mb"] = pd.cut(x.mv, MB, labels=ML)
        for mb, q in x.groupby("mb", observed=True):
            if len(q) < 6: continue
            hl = np.mean([hist(d_, H, v_) for d_, v_ in zip(q.direction, q.mv)]) * 100
            rows.append({"time left": lab, "typical moves away": mb, "level-days": len(q), "median % away": round(q.pct.median(), 2), "price": round(q.no.median(), 4), "pays %": round((1 - q.no).mean() * 100, 2), "hist loss %": round(hl, 2),
                         "margin pts": round((1 - q.no).mean() * 100 - hl, 2), "seen losses": int((q.win == 0).sum()), "seen loss %": round((q.win == 0).mean() * 100, 1), "seen net/$ %": round(q.net1.mean() * 100, 2), "$ at best (median)": round(q.usd_best.median())})
    print(f"\n-- {dnm}"); print(pd.DataFrame(rows).to_string(index=False))
print(f"\n\n##### PART C: simple last-hour rules on the logged books. At the first snapshot with T minutes left, buy No on the NEAREST untouched level at least k typical moves away")
print(f"whose best offer is at or under the price limit. ${a.cap:g} a trade (capped by what is on offer at that price), one trade per asset per direction per day.")
rows = []
for T in (60, 30):
    for k_ in (1.5, 2, 2.5, 3, 4):
        for lim in (0.99, 0.995):
            snap = B[(B.mins <= T) & (B.mins > T - 5)]; first = snap.groupby(["asset", "event_date"]).ts.transform("min"); s = snap[snap.ts == first]
            x = s[(s.mv >= k_) & (s.no <= lim + 1e-9) & (s.no > 0.5)].sort_values("pct").groupby(["asset", "direction", "event_date"], as_index=False).first()
            if x.empty: continue
            x["usd"] = np.minimum(a.cap, x.usd_best); x["net"] = x.usd * x.net1; d = x.groupby("event_date").net.sum(); v = x[((x.direction == "↓") & (x.r24 >= -2)) | ((x.direction == "↑") & (x.r24 >= -4) & (x.r24 <= 2))]
            rows.append({"minutes left": T, "at least k moves": k_, "price limit": lim, "trades": len(x), "losses": int((x.win == 0).sum()), "avg price": round(x.no.mean(), 4), "median % away": round(x.pct.median(), 2), "staked $": round(x.usd.sum()),
                         "net $": round(x.net.sum(), 2), "net/$ %": round(x.net.sum() / x.usd.sum() * 100, 2), "worst day $": round(d.min(), 2), "with v1's 24h rule: trades": len(v), "losses ": int((v.win == 0).sum()), "net $ ": round(v.net.sum(), 2)})
print(pd.DataFrame(rows).to_string(index=False))
x = B[(B.mins <= 60) & (B.mins > 55)]; first = x.groupby(["asset", "event_date"]).ts.transform("min"); s = x[(x.ts == first) & (x.mv >= 1.5) & (x.no <= 0.99) & (x.no > 0.5)].sort_values("pct").groupby(["asset", "direction", "event_date"], as_index=False).first(); lo_ = s[s.win == 0]
if len(lo_): print("\nlosing trades of '60 minutes left, at least 1.5 moves, 0.99':"); print(lo_[["asset", "event_date", "direction", "strike", "mins", "pct", "mv", "no", "r24"]].round(3).to_string(index=False))
