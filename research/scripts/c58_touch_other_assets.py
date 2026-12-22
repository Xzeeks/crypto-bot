#!/usr/bin/env python3
"""c58_touch_other_assets.py — the live touch rule on the Solana and XRP daily touch ladders (asked 2026-12-22).

    python research/scripts/c58_touch_other_assets.py [--assets solana,xrp,bitcoin,ethereum] [--data-dir research/data] > research/data/c58_touch_other_assets.txt

Needs, per asset: <pre>_hit.duckdb (c7_hit_pull.py: markets + 1m candles), <pre>_hourly.duckdb (c48: hourly candles since 2020) and
chart prices in price_history.duckdb (c34). Bitcoin and Ethereum run alongside as the yardstick.
PART A: hourly candles since 2020: how often the live rule's nearest allowed level was touched, per asset (the long-run loss rate).
PART B: Polymarket chart prices: the live rule and near variants traded with real prices. Taker price = chart midpoint + the half-spread
        measured on BITCOIN AND ETHEREUM books (Solana and XRP books are thinner, so a second column adds one more cent).
        $50 a trade; one trade per rule, asset and day (first level to qualify, nearest first); fee rate 0.01.
Live rule: sell upside = No on a ↑ level 3-7% away, 3-9h left, 24h move -4%..+2%, not on Fed days; sell downside = No on a ↓ level
4-7% away, 2-6h left, 24h move >= -2%; both 2.25+ typical moves away for the time left, No at 0.975 or less.
"""
import argparse, json, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--assets", default="solana,xrp,bitcoin,ethereum")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); ALLPRE = {"ethereum": "eth", "bitcoin": "btc", "solana": "sol", "xrp": "xrp"}; SH = {"ethereum": "ETH", "bitcoin": "BTC", "solana": "SOL", "xrp": "XRP"}
PRE = {k: ALLPRE[k] for k in a.assets.split(",") if os.path.exists(P(f"{ALLPRE[k]}_hit.duckdb")) and os.path.exists(P(f"{ALLPRE[k]}_hourly.duckdb"))}
FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"])
def gap(px):
    e = [0.90, 0.95, 0.975, 0.99]; return np.array([0.005, 0.010, 0.007, 0.0055, 0.0015])[np.searchsorted(e, px)]
SIG = {}; A = []
for asset, pre in PRE.items():
    d = duckdb.connect(P(f"{pre}_hourly.duckdb"), read_only=True); h = d.execute("SELECT open_ts, high, low, close FROM klines ORDER BY 1").df(); d.close()
    ht, hh, hl, hc = h.open_ts.values.astype("int64"), h.high.values, h.low.values, h.close.values
    def hclose(t, ht=ht, hc=hc):                                         # the price at an exact hour t = the close of the candle that opened an hour before
        i = np.searchsorted(ht, t - 3600); return hc[i] if i < len(ht) and ht[i] == t - 3600 else np.nan
    d0 = datetime.fromtimestamp(ht[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(ht[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = [int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]; dc = pd.Series([hclose(m) for m in mid], index=dl).ffill(); sig = np.log(dc).diff().rolling(30).std() * 100; SIG[asset] = sig
    for x in dl[31:-1]:
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp())
        for H in (9, 6):
            t = end - H * 3600; i0, i1 = np.searchsorted(ht, t), np.searchsorted(ht, end); s = hclose(t); s24 = hclose(t - 86400)
            if i1 - i0 < H or not (s > 0 and s24 > 0 and sig[x] > 0): continue
            A.append((asset, x, H, (s / s24 - 1) * 100, sig[x], (hh[i0:i1].max() / s - 1) * 100, (1 - hl[i0:i1].min() / s) * 100))
A = pd.DataFrame(A, columns=["asset", "day", "H", "r24", "sig", "up", "dn"]); A["yr"] = [d.year for d in A.day]; A["vol"] = A.sig * np.sqrt(365); A["tm"] = A.sig * np.sqrt(A.H / 24)
A = A[~A.day.astype(str).isin(FED) | (A.H != 9)]
print(f"##### c58 the live touch rule on other assets. PART A: hourly Binance candles {A.day.min()} .. {A.day.max()}. No Polymarket prices.")
print("The live rule's nearest allowed level = the further of the minimum % (3 up, 4 down) and 2.25 typical moves, where that is within the band. 'traded' = days the 24h condition held and such a level existed.\n")
rows = []
for asset in PRE:
    for nm, H, lo, cond, col in (("sell upside (9h left)", 9, 3, lambda q: (q.r24 >= -4) & (q.r24 <= 2), "up"), ("sell downside (6h left)", 6, 4, lambda q: q.r24 >= -2, "dn")):
        q = A[(A.asset == asset) & (A.H == H)]; q = q[cond(q)]; L = np.maximum(lo, 2.25 * q.tm)
        for band in (7, 12):
            ok = L <= band; t = q[col][ok] >= L[ok]; q25 = q[ok & (q.yr >= 2025)]; t25 = t[q25.index]
            rows.append({"asset": SH[asset], "rule": nm, "band to": f"{band}%", "days in condition": len(q), "days a level existed": int(ok.sum()), "% of days": round(ok.mean() * 100), "touched": int(t.sum()), "loss rate %": round(t.mean() * 100, 2),
                         "2025-26 loss rate %": round(t25.mean() * 100, 2) if len(t25) else np.nan, "median level % away": round(L[ok].median(), 2), "median vol": round(q.vol.median()), "one typical move % (median)": round(q.tm.median(), 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("\n   loss rate by year, band to 7% (sell upside / sell downside): " + "; ".join(SH[asset] + " " + ", ".join(f"{y}: " + " / ".join(f"{(g[c] >= np.maximum(lo, 2.25 * g.tm))[np.maximum(lo, 2.25 * g.tm) <= 7].mean() * 100:.1f}" for H, lo, c, g in ((9, 3, "up", A[(A.asset == asset) & (A.yr == y) & (A.H == 9) & (A.r24 >= -4) & (A.r24 <= 2)]), (6, 4, "dn", A[(A.asset == asset) & (A.yr == y) & (A.H == 6) & (A.r24 >= -2)]))) for y in sorted(A.yr.unique())) for asset in PRE))

# ------------------------------------------------------------------ PART B
pc = duckdb.connect(P("price_history.duckdb"), read_only=True); ROWS = []; LAD = []
for asset, pre in PRE.items():
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True); k = dd.execute("SELECT open_ts, high, low, close FROM klines ORDER BY 1").df()
    m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome, window_start AS ws, window_end AS we, volume FROM markets").df(); dd.close(); m["event_date"] = m.event_date.str[:10]
    kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(mm, kts=kts, kcl=kcl):
        mm = np.asarray(mm, dtype="int64"); i = np.searchsorted(kts, mm); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == mm), kcl[i2], np.nan)
    x = pc.execute("SELECT condition_id, ts, p FROM px WHERE family = 'hit' AND asset = ? AND res BETWEEN 1 AND 1800", [asset]).df().merge(m, on="condition_id")
    if x.empty: print(f"\n(no chart prices stored for {asset})"); continue
    x["spot"] = close_at((x.ts.values // 60) * 60 - 60); x = x[x.spot.notna() & x.outcome.notna()].copy(); ta = {}
    for r in m.itertuples():
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we))
        if i1 > i0:
            h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
            if h.any(): ta[r.condition_id] = int(kts[i0:i1][np.argmax(h)]) + 60
    x = x[x.ts < x.condition_id.map(ta).fillna(np.inf)].copy()
    x["hours"] = (x.we - x.ts) / 3600; x["pct"] = np.where(x.direction == "↑", (x.strike - x.spot) / x.spot * 100, (x.spot - x.strike) / x.spot * 100)
    x["r24"] = (x.spot / close_at(((x.ts.values - 86400) // 60) * 60) - 1) * 100
    de = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; x["sig"] = de.map(SIG[asset]).values; x["asset"] = asset
    ROWS.append(x[(x.hours > 0) & (x.pct > 0) & x.r24.notna() & (x.sig > 0)])
    mm = m[m.outcome.notna()]; st = mm.groupby("event_date").strike.apply(lambda v: np.median(np.diff(np.sort(v.unique()))) if v.nunique() > 1 else np.nan)
    LAD.append({"asset": SH[asset], "event-days": mm.event_date.nunique(), "first": mm.event_date.min(), "last": mm.event_date.max(), "levels a day (median)": mm.groupby("event_date").size().median(), "step between levels, % of price (median)": round((st / mm.groupby("event_date").strike.median()).median() * 100, 1),
                "volume a day $ (median, all levels)": round(mm.groupby("event_date").volume.sum().median()), "levels touched %": round(mm.outcome.mean() * 100, 1)})
print("\n##### PART B: Polymarket chart prices"); print(pd.DataFrame(LAD).to_string(index=False))
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True); del ROWS
Q["no"] = (1 - Q.p) + gap((1 - Q.p).values); Q["z"] = Q.pct / (Q.sig * np.sqrt(Q.hours / 24)); Q["up"] = Q.direction == "↑"; Q["vol"] = Q.sig * np.sqrt(365)
cu = Q.up & (Q.hours >= 3) & (Q.hours <= 9) & (Q.r24 >= -4) & (Q.r24 <= 2) & ~Q.event_date.isin(FED); cd = ~Q.up & (Q.hours >= 2) & (Q.hours <= 6) & (Q.r24 >= -2)
def run(ok, extra=0.0, lim=0.975):
    q = Q.assign(no=Q.no + extra); q = q[ok.values & (q.no > 0.5) & (q.no <= lim + 1e-9)]; x = q.groupby(["asset", "direction", "event_date"], as_index=False).first(); x["win"] = 1 - x.outcome
    x["net"] = a.cap * (np.where(x.win == 1, 1 / x.no - 1, -1.0) - a.fee_rate * (1 - x.no)); return x
def band(lo_u, hi, lo_d, k_): return (cu & (Q.pct >= lo_u) | cd & (Q.pct >= lo_d)) & (Q.pct <= hi) & (Q.z >= k_)
RULES = {"LIVE RULE (3/4-7% away, 2.25+ moves)": band(3, 7, 4, 2.25), "band widened to 12%": band(3, 12, 4, 2.25), "band to 12%, 2.5+ moves": band(3, 12, 4, 2.5), "band to 12%, 3+ moves": band(3, 12, 4, 3.0),
         "no minimum % (1.5-12%), 2.25+ moves": band(1.5, 12, 1.5, 2.25), "v1 (3/4-7% away, no moves rule)": band(3, 7, 4, 0)}
def cell(x): return "-" if x.empty else f"{len(x)} / {int((x.win == 0).sum())} / {x.no.mean():.3f} / {x.net.sum():+.0f}"
rows = []
for n, ok in RULES.items():
    x = run(ok); x1 = run(ok, 0.01); o = {"rule": n}
    for asset in PRE: o[SH[asset]] = cell(x[x.asset == asset]); o[SH[asset] + " +1c"] = cell(x1[x1.asset == asset])
    rows.append(o)
print(f"\n=== B1. each cell: trades / lost / avg No price / net $ at ${a.cap:g} a trade. '+1c' = every price one cent worse (thin books) ==="); print(pd.DataFrame(rows).to_string(index=False))
for asset in PRE:
    x = run(RULES["LIVE RULE (3/4-7% away, 2.25+ moves)"]); x = x[x.asset == asset]
    if x.empty: print(f"\n   {SH[asset]}: the live rule found no trades."); continue
    dys = Q[Q.asset == asset].event_date.nunique(); d = x.groupby("event_date").net.sum()
    print(f"\n   {SH[asset]} live rule: {len(x)} trades on {len(d)} of {dys} event-days ({Q[Q.asset == asset].event_date.min()} .. {Q[Q.asset == asset].event_date.max()}); sell upside {len(x[x.direction == '↑'])} / {int((x[x.direction == '↑'].win == 0).sum())} lost / {x[x.direction == '↑'].net.sum():+.0f}; sell downside {len(x[x.direction == '↓'])} / {int((x[x.direction == '↓'].win == 0).sum())} / {x[x.direction == '↓'].net.sum():+.0f};"
          f" median {x.pct.median():.1f}% and {x.z.median():.2f} moves away, {x.hours.median():.1f}h left; by month: " + "; ".join(f"{mth}: {len(g)} / {int((g.win == 0).sum())} / {g.net.sum():+.0f}" for mth, g in x.groupby(x.event_date.str[:7])) + f"; worst day ${d.min():+.0f}")
    L = x[x.win == 0]
    if len(L): print("   losing trades:"); print(L[["event_date", "direction", "strike", "hours", "pct", "z", "vol", "no", "r24"]].round(2).to_string(index=False))
ov = run(RULES["LIVE RULE (3/4-7% away, 2.25+ moves)"]); nights = ov.groupby("event_date").asset.nunique()
print(f"\n   overlap: nights with a live-rule trade on Bitcoin or Ethereum {ov[ov.asset.isin(['bitcoin', 'ethereum'])].event_date.nunique()}; on Solana or XRP {ov[ov.asset.isin(['solana', 'xrp'])].event_date.nunique()}; trades a night across all assets: median {ov.groupby('event_date').size().median():.0f}, most {ov.groupby('event_date').size().max()}; "
      f"losing trades falling on the same night in two or more assets: {int((ov[ov.win == 0].groupby('event_date').asset.nunique() >= 2).sum())} nights")
