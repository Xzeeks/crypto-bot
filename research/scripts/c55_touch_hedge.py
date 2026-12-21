#!/usr/bin/env python3
"""c55_touch_hedge.py — buying cheap Yes on the touch ladder as a hedge for the live selling rule (asked 2026-12-21).

    python research/scripts/c55_touch_hedge.py [--data-dir research/data] > research/data/c55_touch_hedge.txt

The shadow's buyT leg buys Yes at 0.13 or less on a level 3-5% away with 12-18h left. It pays on sharp days, which are the days the
live rule (sell No 2.25+ typical moves away, late in the day) loses. Question: does a small stake on it offset those losses?
PART A: Binance 1m candles since 2020. How often a level 3/4/5% away at 18h/15h/12h left is touched (= what a Yes is worth), by
        volatility and by the past 24h move; and on the days the live rule's nearest allowed level was touched, how often a hedge
        level bought that morning was touched too. No Polymarket prices.
PART B: Polymarket chart prices (c34): the hedge and the live rule traded together with real prices. Taker price = midpoint + typical
        half-spread. Sells $50 a trade; hedge stake as shown. One hedge per asset, direction and day (first level to qualify).
"""
import argparse, json, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}
FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"])
VB = [0, 40, 60, 80, np.inf]; VL = ["vol < 40", "40..60", "60..80", "> 80"]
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
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); dc = pd.Series(close_at(mid), index=dl).ffill(); sig = np.log(dc).diff().rolling(30).std() * 100
    K[asset] = dict(kts=kts, khi=khi, klo=klo, close_at=close_at, sig=sig)
    for x in dl[31:-1]:
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp()); o = {"asset": asset, "day": x, "sig": sig[x]}; ok = sig[x] > 0
        for H in (18, 15, 12, 9, 6):
            t = end - H * 3600; i0, i1 = np.searchsorted(kts, t), np.searchsorted(kts, end)
            s = close_at([t - 60])[0]; s24 = close_at([t - 86400 - 60])[0]
            if i1 - i0 < H * 60 * 0.98 or not (s > 0 and s24 > 0): ok = False; break
            o[f"s{H}"] = s; o[f"r{H}"] = (s / s24 - 1) * 100; o[f"hi{H}"] = khi[i0:i1].max(); o[f"lo{H}"] = klo[i0:i1].min()
        if ok: A.append(o)
A = pd.DataFrame(A); A["yr"] = [d.year for d in A.day]; A["vol"] = A.sig * np.sqrt(365); A["vb"] = pd.cut(A.vol, VB, labels=VL)
for H in (18, 15, 12, 9, 6): A[f"up{H}"] = (A[f"hi{H}"] / A[f"s{H}"] - 1) * 100; A[f"dn{H}"] = (1 - A[f"lo{H}"] / A[f"s{H}"]) * 100
print(f"##### c55 cheap Yes as a hedge. PART A: Binance 1m candles {A.day.min()} .. {A.day.max()}, ETH and BTC pooled, {len(A)} asset-days. No Polymarket prices.")
print("A Yes bought at price q breaks even when the touch rate equals q (plus about 0.1 point of fee). The shadow's buys averaged 0.105-0.117.\n")
print("=== A1. % of days a level this far away was touched before midnight NY (either direction counted separately, both pooled) ===")
rows = []
for H in (18, 15, 12):
    for lab, q in [("all days", A)] + [(v, A[A.vb == v]) for v in VL] + [("|24h move| > 4%", A[A[f"r{H}"].abs() > 4]), ("|24h move| <= 4%", A[A[f"r{H}"].abs() <= 4])]:
        o = {"hours left": H, "days": lab, "n": len(q)}
        for p in (3, 4, 5): o[f"{p}% away"] = round(((q[f"up{H}"] >= p).mean() + (q[f"dn{H}"] >= p).mean()) / 2 * 100, 1)
        tm = q.sig * np.sqrt(H / 24)
        for z in (1.5, 2.0, 2.5): o[f"{z:g} moves"] = round(((q[f"up{H}"] >= z * tm).mean() + (q[f"dn{H}"] >= z * tm).mean()) / 2 * 100, 1)
        rows.append(o)
print(pd.DataFrame(rows).to_string(index=False))
print("\n   4% away at 18h, by year (% touched, up / down): " + "; ".join(f"{y}: {(q.up18 >= 4).mean() * 100:.1f} / {(q.dn18 >= 4).mean() * 100:.1f}" for y, q in A.groupby("yr")))
print("   with the move continuing or reversing (18h left, 4% away): after a 24h rise > 4%: up " + f"{(A[A.r18 > 4].up18 >= 4).mean() * 100:.1f}%, down {(A[A.r18 > 4].dn18 >= 4).mean() * 100:.1f}% ({(A.r18 > 4).sum()} days); "
      f"after a 24h fall > 4%: up {(A[A.r18 < -4].up18 >= 4).mean() * 100:.1f}%, down {(A[A.r18 < -4].dn18 >= 4).mean() * 100:.1f}% ({(A.r18 < -4).sum()} days)")

# the live rule's nearest allowed level, and whether it was touched
A["tm9"] = A.sig * np.sqrt(9 / 24); A["tm6"] = A.sig * np.sqrt(6 / 24)
A["Lu"] = np.maximum(3, 2.25 * A.tm9); A["Ld"] = np.maximum(4, 2.25 * A.tm6)
A["su"] = (A.r9 >= -4) & (A.r9 <= 2) & (A.Lu <= 7) & ~A.day.astype(str).isin(FED); A["sd"] = (A.r6 >= -2) & (A.Ld <= 7)
A["lu"] = A.su & (A.up9 >= A.Lu); A["ld"] = A.sd & (A.dn6 >= A.Ld)
# the sold level as a price, and where it sat against the morning's spot
A["Ku"] = A.s9 * (1 + A.Lu / 100); A["Kd"] = A.s6 * (1 - A.Ld / 100)
print(f"\n=== A2. the live rule over the same days: sell upside traded {int(A.su.sum())} days, lost {int(A.lu.sum())} ({A.lu.sum() / A.su.sum() * 100:.1f}%); sell downside traded {int(A.sd.sum())}, lost {int(A.ld.sum())} ({A.ld.sum() / A.sd.sum() * 100:.1f}%) ===")
rows = []
for H in (18, 15, 12):
    for p in (3, 4, 5):
        hu = A[f"up{H}"] >= p; hd = A[f"dn{H}"] >= p
        rows.append({"hedge bought at": f"{H}h left", "hedge level": f"{p}% away", "sell-upside losses also paid by the up hedge": f"{int((A.lu & hu).sum())} of {int(A.lu.sum())}", "sell-downside losses also paid by the down hedge": f"{int((A.ld & hd).sum())} of {int(A.ld.sum())}",
                     "up hedge touch rate, all days %": round(hu.mean() * 100, 1), "on sell-upside losing days %": round(hu[A.lu].mean() * 100, 1), "down hedge, all days %": round(hd.mean() * 100, 1), "on sell-downside losing days %": round(hd[A.ld].mean() * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False))
lu = A[A.lu]; ldn = A[A.ld]
print(f"   where the sold level sat against the morning (18h-left) price: sell-upside losing days, median {((lu.Ku / lu.s18 - 1) * 100).median():.1f}% above (quartiles {((lu.Ku / lu.s18 - 1) * 100).quantile(.25):.1f} .. {((lu.Ku / lu.s18 - 1) * 100).quantile(.75):.1f}); "
      f"sell-downside losing days, median {((1 - ldn.Kd / ldn.s18) * 100).median():.1f}% below (quartiles {((1 - ldn.Kd / ldn.s18) * 100).quantile(.25):.1f} .. {((1 - ldn.Kd / ldn.s18) * 100).quantile(.75):.1f})")
print("   (a hedge 3-5% from the morning price does not pay when the market drifts the other way first and the sold level ends up nearer than that to the morning price, or when the level is hit without the hedge level being reached)")

print("\n=== A3. the two together over 2020 onward, per day both assets, $50 a sell. Sells are priced at the shadow's average (No 0.957, so +$2.2 a win, -$50 a loss). ===")
print("The hedge buys $h of Yes each morning on the level 4% away, on BOTH sides, both assets, at the price shown. Net is per year on average.")
yrs = (A.day.max() - A.day.min()).days / 365.25; win = a.cap * (1 / 0.957 - 1) - a.cap * a.fee_rate * (1 - 0.957)
sell = (A.su & ~A.lu).sum() * win + (A.sd & ~A.ld).sum() * win - (A.lu.sum() + A.ld.sum()) * a.cap
A["selld"] = (A.su & ~A.lu) * win + (A.sd & ~A.ld) * win - (A.lu.astype(int) + A.ld.astype(int)) * a.cap
dsell = A.groupby("day").selld.sum(); rows = [{"book": "sells only", "net $ a year": round(sell / yrs), "worst day $": round(dsell.min()), "worst month $": round(dsell.groupby([d.strftime("%Y-%m") for d in dsell.index]).sum().min()), "losing months %": round((dsell.groupby([d.strftime("%Y-%m") for d in dsell.index]).sum() < 0).mean() * 100)}]
for H, p in ((18, 4), (12, 4), (18, 5)):
    for q in (0.08, 0.10, 0.115, 0.13):
        for h in (2.5, 5):
            for cond, lab in ((np.ones(len(A), bool), "every day"), ((A[f"r{H}"].abs() > 4).values, "after a 4%+ day"), ((A.vol >= 60).values, "vol 60+")):
                pay = lambda hit: np.where(hit, h / q - h, -h) - a.fee_rate * h * (1 - q)
                A["hd_"] = np.where(cond, pay(A[f"up{H}"] >= p) + pay(A[f"dn{H}"] >= p), 0.0); dd = (A.selld + A.hd_).groupby(A.day).sum(); mm = dd.groupby([d.strftime("%Y-%m") for d in dd.index]).sum()
                rows.append({"book": f"sells + ${h:g} hedges at {H}h, {p}% away, Yes {q:g}, {lab}", "net $ a year": round(dd.sum() / yrs), "hedge alone $ a year": round(A.hd_.sum() / yrs), "worst day $": round(dd.min()), "worst month $": round(mm.min()), "losing months %": round((mm < 0).mean() * 100)})
R = pd.DataFrame(rows); print(R[R.book.str.contains("sells only|18h, 4% away")].to_string(index=False))
print("\n   other hedge choices at Yes 0.115, $5:"); print(R[R.book.str.contains("0.115") & R.book.str.contains(r"\$5 ") & ~R.book.str.contains("18h, 4% away")].to_string(index=False))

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
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True); del ROWS
Q["no"] = (1 - Q.p) + gap((1 - Q.p).values); Q["yes"] = Q.p + gap((1 - Q.p).values); Q["z"] = Q.pct / (Q.sig * np.sqrt(Q.hours / 24)); Q["up"] = Q.direction == "↑"; Q["vol"] = Q.sig * np.sqrt(365)
days = sorted(Q.event_date.unique())
S = Q[(Q.no > 0.5) & (Q.no <= 0.975 + 1e-9)]
wu = S.up & (S.hours >= 3) & (S.hours <= 9) & (S.r24 >= -4) & (S.r24 <= 2) & ~S.event_date.isin(FED) & (S.pct >= 3) & (S.pct <= 7); wd = ~S.up & (S.hours >= 2) & (S.hours <= 6) & (S.r24 >= -2) & (S.pct >= 4) & (S.pct <= 7)
def sells(ok):
    x = S[ok.values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["win"] = 1 - x.outcome
    x["net"] = a.cap * (np.where(x.win == 1, 1 / x.no - 1, -1.0) - a.fee_rate * (1 - x.no)); return x
LIVE = sells((wu | wd) & (S.z >= 2.25)); V1 = sells(wu | wd)
def hedge(ok, h):
    x = Q[ok.values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["win"] = x.outcome
    x["net"] = h * (np.where(x.win == 1, 1 / x.yes - 1, -1.0) - a.fee_rate * (1 - x.yes)); return x
base = (Q.yes > 0.01) & (Q.yes <= 0.13 + 1e-9) & (Q.hours >= 12) & (Q.hours <= 18) & (Q.pct >= 3) & (Q.pct <= 5)
print(f"\n##### PART B: Polymarket chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}). Sells ${a.cap:g} a trade. Hedge = Yes at 0.13 or less, level 3-5% away, 12-18h left.")
def line(n, x, stake):
    if x.empty: return {"book": n, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"book": n, "trades": len(x), "won": int((x.win == 1).sum()), "avg price": round((x.yes if "yes" in n or "hedge" in n else x.no).mean(), 3), "net $": round(x.net.sum()), "net/$ %": round(x.net.sum() / (stake * len(x)) * 100, 1), "days": len(d), "worst day $": round(d.min())}
HV = {"every qualifying level": base, "only after a 4%+ day (v1's filter)": base & (Q.r24.abs() > 4), "only when vol is 60+": base & (Q.vol >= 60), "only when vol is under 60": base & (Q.vol < 60),
      "upside only": base & Q.up, "downside only": base & ~Q.up, "Yes 0.10 or less": base & (Q.yes <= 0.10), "2+ moves away": base & (Q.z >= 2.0), "under 2 moves away": base & (Q.z < 2.0)}
print("\n=== B1. the hedge alone, $5 a bet ==="); print(pd.DataFrame([line("hedge: " + n, hedge(ok, 5), 5) for n, ok in HV.items()]).to_string(index=False))
print("\n=== B2. the selling books alone ==="); print(pd.DataFrame([line("live rule (v1 + 2.25 moves)", LIVE, a.cap), line("v1", V1, a.cap)]).to_string(index=False))
print("\n=== B3. together: day-by-day net of sells plus hedges ===")
rows = []
for sn, SB in (("live rule", LIVE), ("v1", V1)):
    ds = SB.groupby("event_date").net.sum().reindex(days, fill_value=0.0); rows.append({"book": f"{sn} alone", "net $": round(ds.sum()), "worst day $": round(ds.min()), "losing days": int((ds < -1).sum()), "worst week $": round(ds.groupby(pd.to_datetime(ds.index).strftime("%G-%V")).sum().min())})
    for n in ("every qualifying level", "only after a 4%+ day (v1's filter)", "only when vol is 60+"):
        for h in (2.5, 5, 10):
            dh = hedge(HV[n], h).groupby("event_date").net.sum().reindex(days, fill_value=0.0); dt = ds + dh
            rows.append({"book": f"{sn} + ${h:g} hedges, {n}", "net $": round(dt.sum()), "hedge part $": round(dh.sum()), "worst day $": round(dt.min()), "losing days": int((dt < -1).sum()), "worst week $": round(dt.groupby(pd.to_datetime(dt.index).strftime("%G-%V")).sum().min())})
print(pd.DataFrame(rows).to_string(index=False))
H5 = hedge(base, 5)
for sn, SB in (("live rule", LIVE), ("v1", V1)):
    L = SB[SB.win == 0]
    if L.empty: print(f"\n   {sn}: no losing sells in this period, so there is nothing for the hedge to offset here."); continue
    print(f"\n   {sn}: each losing sell, and what the hedge did that day on the same asset and side:")
    for r in L.itertuples():
        hh = H5[(H5.asset == r.asset) & (H5.event_date == r.event_date) & (H5.direction == r.direction)]
        print(f"      {r.event_date} {r.asset} {r.direction}{r.strike:g}: sell lost ${-r.net:.0f}; hedge " + ("none bought" if hh.empty else "; ".join(f"{x.direction}{x.strike:g} at {x.yes:.3f} -> {'paid $%.0f' % x.net if x.win == 1 else 'lost $5'}" for x in hh.itertuples())))
w = H5[H5.win == 1]; print(f"\n   hedge wins ($5 bets): {len(w)} of {len(H5)}; by month (bets / won / net $): " + "; ".join(f"{mth}: {len(q)} / {int(q.win.sum())} / {q.net.sum():+.0f}" for mth, q in H5.groupby(H5.event_date.str[:7])))

# ------------------------------------------------------------------ B4 (what the long history says each hedge bet was worth)
def fair(z, hours, up):
    H = 18 if hours >= 16.5 else 15 if hours >= 13.5 else 12; tm = A.sig * np.sqrt(H / 24); return float(((A[f"up{H}"] if up else A[f"dn{H}"]) >= z * tm).mean())
def fair_vol(z, hours, up, vol):
    H = 18 if hours >= 16.5 else 15 if hours >= 13.5 else 12; q = A[(A.vol >= vol - 15) & (A.vol <= vol + 15)]; tm = q.sig * np.sqrt(H / 24); return float(((q[f"up{H}"] if up else q[f"dn{H}"]) >= z * tm).mean())
HB = hedge(base, 5); HB["fair"] = [fair(r.z, r.hours, r.up) for r in HB.itertuples()]; HB["fairv"] = [fair_vol(r.z, r.hours, r.up, r.vol) for r in HB.itertuples()]
print("\n=== B4. each hedge bet's price against the 2020-onward touch rate for a level the same number of typical moves away with the same time left ===")
rows = []
for lab, q in [("all", HB), ("upside", HB[HB.up]), ("downside", HB[~HB.up]), ("Yes <= 0.05", HB[HB.yes <= 0.05]), ("Yes 0.05-0.09", HB[(HB.yes > 0.05) & (HB.yes <= 0.09)]), ("Yes 0.09-0.13", HB[HB.yes > 0.09]), ("after a 4%+ day", HB[HB.r24.abs() > 4])]:
    ev = (q.fair / q.yes - 1 - a.fee_rate * (1 - q.yes)).mean() * 100; evv = (q.fairv / q.yes - 1 - a.fee_rate * (1 - q.yes)).mean() * 100
    rows.append({"bets": lab, "n": len(q), "avg price paid": round(q.yes.mean(), 3), "long-run touch rate": round(q.fair.mean(), 3), "same, similar-volatility days only": round(q.fairv.mean(), 3), "touched in these 91 days": round(q.win.mean(), 3), "median moves away": round(q.z.median(), 2),
                 "expected net per $ %, long run": round(ev, 1), "same, similar vol %": round(evv, 1), "actual net per $ %": round(q.net.sum() / (5 * len(q)) * 100, 1)})
print(pd.DataFrame(rows).to_string(index=False))
nb = len(HB) / len(days); print(f"\n   cost of cover: {nb:.1f} hedge bets a day. The live rule earned ${LIVE.net.sum() / len(days):.2f} a day here at $50 a sell. A hedge pays about 1/price, so covering one $50 loss needs about ${50 * HB.yes.mean():.2f} on the right level;"
      f" buying that on every qualifying level costs about ${50 * HB.yes.mean() * nb:.0f} a day.")
