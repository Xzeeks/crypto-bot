#!/usr/bin/env python3
"""c56_carry_revisit.py — the close ("above") ladder again, with what the touch ladder taught us (asked 2026-12-22).

    python research/scripts/c56_carry_revisit.py [--data-dir research/data] > research/data/c56_carry_revisit.txt

The old carry rule bought Yes on a strike 4-8% below the price 12-24h before the noon-ET close, and lost money. The live touch rule works
because it enters late and asks for 2.25+ typical moves of distance. Here the same idea on the close ladder, both sides:
  below: buy YES on a strike below the price (wins if the noon close is above it)
  above: buy NO  on a strike above the price (wins if the noon close is below it)
PART A: Binance 1m candles since 2020: how often the noon close ends beyond a level k typical moves away, by hours left; next to the
        touch rate for the same level over the same hours. No Polymarket prices.
PART B: Polymarket chart prices (c34): rules traded with real prices. Taker price = midpoint + typical half-spread; $50 a trade; one trade
        per asset, side and day (first level to qualify, nearest first); fee rate 0.01.
"""
import argparse, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}
VB = [0, 40, 60, 80, np.inf]; VL = ["vol < 40", "40..60", "60..80", "> 80"]; HS = (24, 18, 12, 9, 6, 4, 3, 2, 1); KS = (1.0, 1.5, 2.0, 2.25, 2.5, 3.0, 3.5)
def gap(px):
    e = [0.90, 0.95, 0.975, 0.99]; return np.array([0.005, 0.010, 0.007, 0.0055, 0.0015])[np.searchsorted(e, px)]
K = {}; A = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values; del parts, k
    def close_at(m, kts=kts, kcl=kcl):
        m = np.asarray(m, dtype="int64"); i = np.searchsorted(kts, m); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == m), kcl[i2], np.nan)
    d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); dc = pd.Series(close_at(mid), index=dl).ffill(); sig = np.log(dc).diff().rolling(30).std() * 100; ma30 = dc.rolling(30).mean()
    K[asset] = dict(kts=kts, khi=khi, klo=klo, close_at=close_at, sig=sig, ma30=ma30)
    for x in dl[32:-1]:
        end = int(datetime(x.year, x.month, x.day, 12, tzinfo=NY).timestamp()); fin = close_at([end])[0]          # the 12:00 ET one-minute candle's close
        sg = sig[x - timedelta(days=1)]                                                                           # known before any entry (entries can start the day before)
        if not (fin > 0 and sg > 0): continue
        for H in HS:
            t = end - H * 3600; i0, i1 = np.searchsorted(kts, t), np.searchsorted(kts, end + 60)
            s = close_at([t - 60])[0]; s24 = close_at([t - 86400 - 60])[0]
            if i1 - i0 < H * 60 * 0.98 or not (s > 0 and s24 > 0): continue
            A.append((asset, x, H, sg, (s / s24 - 1) * 100, (fin / s - 1) * 100, (khi[i0:i1].max() / s - 1) * 100, (1 - klo[i0:i1].min() / s) * 100, s > ma30[x - timedelta(days=1)]))
A = pd.DataFrame(A, columns=["asset", "day", "H", "sig", "r24", "fin", "up", "dn", "above_ma"]); A["yr"] = [d.year for d in A.day]; A["vol"] = A.sig * np.sqrt(365); A["vb"] = pd.cut(A.vol, VB, labels=VL); A["tm"] = A.sig * np.sqrt(A.H / 24)
print(f"##### c56 the close ladder again. PART A: Binance 1m candles {A.day.min()} .. {A.day.max()}, ETH and BTC pooled. The close is the 12:00 New York one-minute candle. No Polymarket prices.")
print("'typical move' = the past 30 days' daily move scaled to the hours left. A bet loses when the noon close ends beyond the level. Break-even price for a bet that loses x% of the time is about 1 - x/100.\n")
print("=== A1. % of days the noon close ended BEYOND a level k typical moves away (below / above the entry price) ===")
rows = []
for H in HS:
    q = A[A.H == H]; o = {"hours left": H, "days": len(q), "one typical move %": round(q.tm.median(), 2)}
    for k_ in KS: o[f"{k_:g} moves"] = f"{(q.fin <= -k_ * q.tm).mean() * 100:.1f} / {(q.fin >= k_ * q.tm).mean() * 100:.1f}"
    rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== A2. the same levels: % TOUCHED at any minute before noon (what a touch market on that level would pay on), below / above ===")
rows = []
for H in HS:
    q = A[A.H == H]; o = {"hours left": H}
    for k_ in KS: o[f"{k_:g} moves"] = f"{(q.dn >= k_ * q.tm).mean() * 100:.1f} / {(q.up >= k_ * q.tm).mean() * 100:.1f}"
    rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== A3. 2 and 2.5 moves away, % of days the close ended beyond: by volatility, by the past 24h move, by year (below / above) ===")
rows = []
for H in (24, 12, 6, 3):
    q0 = A[A.H == H]
    for lab, q in [("all", q0)] + [(v, q0[q0.vb == v]) for v in VL] + [("24h move < -2%", q0[q0.r24 < -2]), ("24h move -2..+2%", q0[(q0.r24 >= -2) & (q0.r24 <= 2)]), ("24h move > +2%", q0[q0.r24 > 2]), ("price above 30-day avg", q0[q0.above_ma]), ("price below 30-day avg", q0[~q0.above_ma])] + [(str(y), g) for y, g in q0.groupby("yr")]:
        rows.append({"hours left": H, "days": lab, "n": len(q), "2 moves": f"{(q.fin <= -2 * q.tm).mean() * 100:.1f} / {(q.fin >= 2 * q.tm).mean() * 100:.1f}", "2.5 moves": f"{(q.fin <= -2.5 * q.tm).mean() * 100:.1f} / {(q.fin >= 2.5 * q.tm).mean() * 100:.1f}",
                     "old carry level (5% below)": f"{(q.fin <= -5).mean() * 100:.1f}"})
print(pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ PART B
pc = duckdb.connect(P("price_history.duckdb"), read_only=True); ROWS = []
for asset, pre in PRE.items():
    k = K[asset]; close_at = k["close_at"]
    dd = duckdb.connect(P(f"{pre}_above.duckdb"), read_only=True)
    m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, strike, outcome, resolve_ts AS we FROM markets WHERE outcome IS NOT NULL").df(); dd.close(); m["event_date"] = m.event_date.str[:10]
    x = pc.execute("SELECT condition_id, ts, p FROM px WHERE family = 'above' AND asset = ? AND res BETWEEN 1 AND 1800", [asset]).df().merge(m, on="condition_id")
    x["spot"] = close_at((x.ts.values // 60) * 60 - 60); x = x[x.spot.notna()].copy()
    x["hours"] = (x.we - x.ts) / 3600; x["below"] = x.strike < x.spot; x["pct"] = (x.strike / x.spot - 1).abs() * 100
    x["r24"] = (x.spot / close_at(((x.ts.values - 86400) // 60) * 60) - 1) * 100
    de = (pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date - timedelta(days=1)); x["sig"] = de.map(k["sig"]).values; x["ma"] = de.map(k["ma30"]).values; x["asset"] = asset
    ROWS.append(x[(x.hours > 0) & (x.pct > 0) & x.r24.notna() & (x.sig > 0)])
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True); del ROWS
Q["raw"] = np.where(Q.below, Q.p, 1 - Q.p); Q["px"] = Q.raw + gap(Q.raw.values); Q["win"] = np.where(Q.below, Q.outcome, 1 - Q.outcome).astype(int)
Q["z"] = Q.pct / (Q.sig * np.sqrt(Q.hours / 24)); Q["vol"] = Q.sig * np.sqrt(365); Q["toward"] = np.where(Q.below, -Q.r24, Q.r24)      # 24h move toward the level, %
days = sorted(Q.event_date.unique())
def run(ok):
    x = Q[ok.values].groupby(["asset", "below", "event_date"], as_index=False).first()
    x["net"] = a.cap * (np.where(x.win == 1, 1 / x.px - 1, -1.0) - a.fee_rate * (1 - x.px)); return x
def line(n, x):
    if x.empty: return {"rule": n, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 4), "median % away": round(x.pct.median(), 2), "median moves": round(x.z.median(), 2), "net $": round(x.net.sum()), "net/$ %": round(x.net.sum() / (a.cap * len(x)) * 100, 1), "days": len(d), "worst day $": round(d.min())}
print(f"\n##### PART B: Polymarket chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}); ${a.cap:g} a trade; price paid 0.975 or less unless said.")
lim = (Q.px > 0.5) & (Q.px <= 0.975 + 1e-9)
old = lim & Q.below & (Q.hours >= 12) & (Q.hours <= 24) & (((Q.asset == "ethereum") & (Q.pct >= 5)) | ((Q.asset == "bitcoin") & (Q.pct >= 4))) & (Q.pct <= 8)
print("\n=== B1. the old carry rule (buy Yes on a strike 4/5-8% below, 12-24h left) ===")
print(pd.DataFrame([line("old carry, no filter", run(old)), line("old carry with v1's filter (24h move >= -2%, price above its 30-day average)", run(old & (Q.r24 >= -2) & (Q.spot > Q.ma))),
                    line("old carry, 2.25+ moves away as well", run(old & (Q.z >= 2.25)))]).to_string(index=False))
WIN = ((12, 24), (6, 12), (3, 6), (1, 3), (0.25, 1))
for side, sl in (("BELOW the price (buy Yes)", Q.below), ("ABOVE the price (buy No)", ~Q.below)):
    print(f"\n=== B2. strikes {side}: hours left x distance in typical moves. Each cell: trades / lost / avg price / net $ ===")
    rows = []
    for h0, h1 in WIN:
        o = {"hours left": f"{h0:g}-{h1:g}"}
        for k_ in (1.5, 2.0, 2.25, 2.5, 3.0, 3.5):
            x = run(lim & sl & (Q.hours >= h0) & (Q.hours <= h1) & (Q.z >= k_)); o[f"{k_:g}+ moves"] = "-" if x.empty else f"{len(x)} / {int((x.win == 0).sum())} / {x.px.mean():.3f} / {x.net.sum():+.0f}"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
print("\n=== B3. candidate rules, both sides together ===")
C = {}
for h0, h1 in ((3, 9), (2, 6), (3, 6), (1, 3), (6, 12)):
    for k_ in (2.0, 2.25, 2.5, 3.0):
        C[f"{h0}-{h1}h left, {k_:g}+ moves"] = lim & (Q.hours >= h0) & (Q.hours <= h1) & (Q.z >= k_)
C["3-9h left, 2.25+ moves, 24h move toward the level under 2%"] = lim & (Q.hours >= 3) & (Q.hours <= 9) & (Q.z >= 2.25) & (Q.toward <= 2)
C["3-9h left, 2.25+ moves, at least 2% away"] = lim & (Q.hours >= 3) & (Q.hours <= 9) & (Q.z >= 2.25) & (Q.pct >= 2)
C["3-9h left, 2.25+ moves, price limit 0.99"] = (Q.px > 0.5) & (Q.px <= 0.99) & (Q.hours >= 3) & (Q.hours <= 9) & (Q.z >= 2.25)
C["3-9h left, 2.25+ moves, price limit 0.96"] = (Q.px > 0.5) & (Q.px <= 0.96) & (Q.hours >= 3) & (Q.hours <= 9) & (Q.z >= 2.25)
print(pd.DataFrame([line(n, run(ok)) for n, ok in C.items()]).to_string(index=False))
for n in ("3-9h left, 2.25+ moves", "3-9h left, 2+ moves", "2-6h left, 2.25+ moves"):
    x = run(C[n]); print(f"\n   {n}: below {len(x[x.below])} trades / {int((x[x.below].win == 0).sum())} lost / {x[x.below].net.sum():+.0f}; above {len(x[~x.below])} / {int((x[~x.below].win == 0).sum())} / {x[~x.below].net.sum():+.0f}; "
          + "ETH {} / {} / {:+.0f}; BTC {} / {} / {:+.0f}; ".format(*sum(([len(g), int((g.win == 0).sum()), g.net.sum()] for g in (x[x.asset == "ethereum"], x[x.asset == "bitcoin"])), [])) + "by month: " + "; ".join(f"{mm}: {len(g)} / {int((g.win == 0).sum())} / {g.net.sum():+.0f}" for mm, g in x.groupby(x.event_date.str[:7])))
    L = x[x.win == 0]
    if len(L): print("   losing trades:"); print(L[["asset", "event_date", "strike", "below", "hours", "pct", "z", "vol", "px", "r24"]].round(2).to_string(index=False))
    fair = []
    for r in x.itertuples():
        H = min(HS, key=lambda h: abs(h - r.hours)); q = A[A.H == H]; fair.append(((q.fin <= -r.z * q.tm) if r.below else (q.fin >= r.z * q.tm)).mean())
    x["lossrate"] = fair; print(f"   price paid {x.px.mean():.4f} (pays {(1 / x.px - 1).mean() * 100:.2f}% a win); long-run loss rate for the same moves and hours {x.lossrate.mean() * 100:.2f}%; expected net per $ {((1 - x.lossrate) / x.px - 1).mean() * 100 - a.fee_rate * (1 - x.px.mean()) * 100:+.2f}%; price by distance: "
          + "; ".join(f"{lab}: {len(g)} at {g.px.mean():.3f}" for lab, g in x.groupby(pd.cut(x.z, [0, 2.5, 3, 4, 99]), observed=True)))
print("\n   how many snapshots per market the chart gives in the last 9 hours (coverage check): median " + f"{Q[Q.hours <= 9].groupby('condition_id').size().median():.0f}, at 1-minute spacing on {(Q[Q.hours <= 9].groupby('condition_id').size() >= 300).mean() * 100:.0f}% of markets")
