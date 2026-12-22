#!/usr/bin/env python3
"""c57_last_hours.py — the last hours before the bell, on the logged order books (asked 2026-12-22).

    python research/scripts/c57_last_hours.py [--data-dir research/data] > research/data/c57_last_hours.txt

PART 1: the close ("above") ladder near its noon-ET close. c56 found every rule negative on chart prices except the last hour, where chart
        prices are sparse. Here the same rules on real books: buy Yes (best ask) on a strike below the price, or No (1 - best Yes bid) on a
        strike above it; one trade per asset, side and day (first snapshot to qualify, nearest level first); stake = min($50, what is on
        offer at the best price).
PART 2: the live touch rule with its window run down to 0 hours left instead of stopping at 3h (sell upside) and 2h (sell downside).
"""
import argparse, json, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}
FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"])
c = sqlite3.connect(f"file:{P('books.sqlite')}?mode=ro", uri=True)
B = pd.read_sql("SELECT ts, family, asset, event_date, direction, strike, resolve_ts, spot, best_bid, best_bid_sz, best_ask, best_ask_sz FROM books WHERE resolve_ts - ts <= 9.01 * 3600 AND resolve_ts > ts", c); c.close()
K = {}
for asset, pre in PRE.items():
    parts = []
    for n in (f"{pre}_hit.duckdb", f"{pre}_above.duckdb", f"census_{pre}.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines WHERE open_ts >= 1790000000").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(m, kts=kts, kcl=kcl):
        m = np.asarray(m, dtype="int64"); i = np.searchsorted(kts, m); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == m), kcl[i2], np.nan)
    d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); dc = pd.Series(close_at(mid), index=dl).ffill(); sig = np.log(dc).diff().rolling(30).std() * 100
    K[asset] = dict(kts=kts, khi=khi, klo=klo, close_at=close_at, sig=sig)
B = B[(B.spot > 0) & B.best_bid.notna() & B.best_ask.notna()].copy(); B["hours"] = (B.resolve_ts - B.ts) / 3600
nyd = pd.to_datetime(B.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date
B["sig"] = np.nan; B["r24"] = np.nan
for asset in PRE:
    m = B.asset == asset; k = K[asset]; B.loc[m, "sig"] = nyd[m].map(k["sig"]).values                    # the sigma known at the start of the snapshot's NY day
    B.loc[m, "r24"] = (B.spot[m] / k["close_at"](((B.ts[m].values - 86400) // 60) * 60) - 1) * 100
B = B[(B.sig > 0) & B.r24.notna()].copy(); B["vol"] = B.sig * np.sqrt(365)
def trades(x, win):
    x = x.copy(); x["win"] = win; x["stake"] = np.minimum(a.cap, x.sz * x.px); x = x[x.stake >= 1]
    x["net"] = x.stake * (np.where(x.win == 1, 1 / x.px - 1, -1.0) - a.fee_rate * (1 - x.px)); return x
def line(n, x):
    if x.empty: return {"rule": n, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"rule": n, "trades": len(x), "lost": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 4), "median % away": round(x.pct.median(), 2), "median moves": round(x.z.median(), 2), "median hrs left": round(x.hours.median(), 2),
            "avg stake $": round(x.stake.mean(), 1), "net $": round(x.net.sum(), 1), "net/$ %": round(x.net.sum() / x.stake.sum() * 100, 2), "days": len(d), "worst day $": round(d.min(), 1)}

# ------------------------------------------------------------------ PART 1
Ab = B[B.family == "above"].copy(); out = {}
for asset, pre in PRE.items():
    dd = duckdb.connect(P(f"{pre}_above.duckdb"), read_only=True); m = dd.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, strike, outcome FROM markets WHERE outcome IS NOT NULL").df(); dd.close()
    for r in m.itertuples(): out[(asset, r.event_date[:10], float(r.strike))] = int(r.outcome)
Ab["outcome"] = [out.get(k_, np.nan) for k_ in zip(Ab.asset, Ab.event_date, Ab.strike.astype(float))]; Ab = Ab[Ab.outcome.notna()].copy()
Ab["below"] = Ab.strike < Ab.spot; Ab["pct"] = (Ab.strike / Ab.spot - 1).abs() * 100; Ab["z"] = Ab.pct / (Ab.sig * np.sqrt(Ab.hours / 24))
Ab["px"] = np.where(Ab.below, Ab.best_ask, 1 - Ab.best_bid); Ab["sz"] = np.where(Ab.below, Ab.best_ask_sz, Ab.best_bid_sz); Ab["w"] = np.where(Ab.below, Ab.outcome, 1 - Ab.outcome).astype(int)
Ab = Ab.sort_values(["ts", "pct"]).reset_index(drop=True); days = sorted(Ab.event_date.unique())
def runA(ok):
    x = Ab[ok.values].groupby(["asset", "below", "event_date"], as_index=False).first(); return trades(x, x.w)
print(f"##### c57 PART 1: the close ('above') ladder on logged order books, {len(days)} event-days ({days[0]} .. {days[-1]}), snapshots every 2 minutes. ${a.cap:g} a trade or what the best price offers, whichever is smaller.")
for lim in (0.975, 0.99):
    print(f"\n=== 1.{1 if lim < 0.98 else 2}. price paid {lim} or less: hours left x distance in typical moves. Each cell: trades / lost / avg price / net $ ===")
    rows = []
    for h0, h1 in ((3, 9), (1, 3), (0.5, 1), (0.25, 0.5), (0, 0.25), (0, 1)):
        o = {"hours left": f"{h0:g}-{h1:g}"}
        for k_ in (1.5, 2.0, 2.5, 3.0, 4.0, 6.0):
            x = runA((Ab.px > 0.5) & (Ab.px <= lim + 1e-9) & (Ab.hours > h0) & (Ab.hours <= h1) & (Ab.z >= k_)); o[f"{k_:g}+ moves"] = "-" if x.empty else f"{len(x)} / {int((x.win == 0).sum())} / {x.px.mean():.3f} / {x.net.sum():+.1f}"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
print("\n=== 1.3. last-hour candidates in full ===")
C1 = {f"last hour, {k_:g}+ moves, price <= {lim}": (Ab.px > 0.5) & (Ab.px <= lim + 1e-9) & (Ab.hours <= 1) & (Ab.z >= k_) for lim in (0.975, 0.99) for k_ in (2.5, 3.0, 4.0)}
C1["last 30 min, 3+ moves, price <= 0.99"] = (Ab.px > 0.5) & (Ab.px <= 0.99) & (Ab.hours <= 0.5) & (Ab.z >= 3)
C1["1-3h left, 3+ moves, price <= 0.975"] = (Ab.px > 0.5) & (Ab.px <= 0.975 + 1e-9) & (Ab.hours > 1) & (Ab.hours <= 3) & (Ab.z >= 3)
print(pd.DataFrame([line(n, runA(ok)) for n, ok in C1.items()]).to_string(index=False))
for n in ("last hour, 2.5+ moves, price <= 0.975", "last hour, 3+ moves, price <= 0.99"):
    x = runA(C1[n]); L = x[x.win == 0]; print(f"\n   {n}: below {len(x[x.below])} / {int((x[x.below].win == 0).sum())} lost / {x[x.below].net.sum():+.1f}; above {len(x[~x.below])} / {int((x[~x.below].win == 0).sum())} / {x[~x.below].net.sum():+.1f}; stake under $50 on {int((x.stake < a.cap - 0.01).sum())} trades (median on offer ${(x.sz * x.px).median():.0f})")
    if len(L): print(L[["asset", "event_date", "strike", "below", "hours", "pct", "z", "px", "stake", "r24"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ PART 2
H = B[B.family == "hit"].copy(); H["up"] = H.direction == "↑"; H["pct"] = np.where(H.up, H.strike / H.spot - 1, 1 - H.strike / H.spot) * 100; H["z"] = H.pct / (H.sig * np.sqrt(H.hours / 24))
H["px"] = 1 - H.best_bid; H["sz"] = H.best_bid_sz; tt = {}
for (asset, ev, dr, st, rs), _ in H.groupby(["asset", "event_date", "direction", "strike", "resolve_ts"]):
    k = K[asset]; i0, i1 = np.searchsorted(k["kts"], rs - 86400), np.searchsorted(k["kts"], rs); h = (k["khi"][i0:i1] >= st) if dr == "↑" else (k["klo"][i0:i1] <= st)
    tt[(asset, ev, dr, st)] = int(k["kts"][i0:i1][np.argmax(h)]) if h.any() else np.inf
H["touch"] = [tt[k_] for k_ in zip(H.asset, H.event_date, H.direction, H.strike)]; H = H[(H.pct > 0) & (H.ts < H.touch)].copy(); H["w"] = (H.touch == np.inf).astype(int)
H = H.sort_values(["ts", "pct"]).reset_index(drop=True); hd = sorted(H.event_date.unique())
cu = H.up & (H.r24 >= -4) & (H.r24 <= 2) & ~H.event_date.isin(FED); cd = ~H.up & (H.r24 >= -2); pr = (H.px > 0.5) & (H.px <= 0.975 + 1e-9); zz = H.z >= 2.25
def runH(ok):
    x = H[ok.values].groupby(["asset", "up", "event_date"], as_index=False).first(); return trades(x, x.w)
print(f"\n\n##### c57 PART 2: the live touch rule on logged order books, {len(hd)} event-days ({hd[0]} .. {hd[-1]}). Live rule = 2.25+ moves, No <= 0.975, sell upside 3-9h left and 3-7% away, sell downside 2-6h left and 4-7% away.")
R = {"LIVE RULE as it is": (cu & (H.hours >= 3) & (H.hours <= 9) & (H.pct >= 3) & (H.pct <= 7) | cd & (H.hours >= 2) & (H.hours <= 6) & (H.pct >= 4) & (H.pct <= 7)) & pr & zz,
     "window run to 0h left, same % band": (cu & (H.hours <= 9) & (H.pct >= 3) & (H.pct <= 7) | cd & (H.hours <= 6) & (H.pct >= 4) & (H.pct <= 7)) & pr & zz,
     "window run to 0h left, any % from 1.5 (2.25+ moves only)": (cu & (H.hours <= 9) | cd & (H.hours <= 6)) & (H.pct >= 1.5) & (H.pct <= 7) & pr & zz,
     "window run to 0h, any % from 1.5, after the live window ends 3+ moves": (cu & (H.hours <= 9) | cd & (H.hours <= 6)) & (H.pct >= 1.5) & (H.pct <= 7) & pr & (H.z >= np.where(np.where(H.up, H.hours < 3, H.hours < 2), 3.0, 2.25))}
T = {n: runH(ok) for n, ok in R.items()}; print(pd.DataFrame([line(n, x) for n, x in T.items()]).to_string(index=False))
live = T["LIVE RULE as it is"]; lk = set(zip(live.asset, live.up, live.event_date))
for n in list(R)[1:]:
    x = T[n]; new = x[[k_ not in lk for k_ in zip(x.asset, x.up, x.event_date)]]
    print(f"\n   {n}: {len(new)} extra trades on rule-asset-days the live rule did not trade: {int((new.win == 0).sum())} lost, avg price {new.px.mean():.4f}, median {new.hours.median():.2f}h left, median {new.pct.median():.2f}% away, avg stake ${new.stake.mean():.0f}, net ${new.net.sum():+.1f}")
    if len(new): print(new[["asset", "event_date", "direction", "strike", "hours", "pct", "z", "px", "stake", "win", "net"]].round(3).to_string(index=False))
print("\n=== 2.2. why little turns up late: unhit levels inside the live rule's 24h condition and 2.25+ moves away, by hours left (level-snapshots) ===")
ok = (cu | cd) & zz & (H.px > 0.5); rows = []
for h0, h1 in ((6, 9), (3, 6), (2, 3), (1, 2), (0.5, 1), (0, 0.5)):
    q = H[ok & (H.hours > h0) & (H.hours <= h1)]; lv = q.groupby(["asset", "event_date", "direction", "strike"]).px.median()
    rows.append({"hours left": f"{h0:g}-{h1:g}", "levels (per day, both assets)": round(len(lv) / len(hd), 1), "median No price": round(lv.median(), 3), "% of levels at 0.975 or less": round((lv <= 0.975).mean() * 100, 1), "% at 0.99 or less": round((lv <= 0.99).mean() * 100, 1),
                 "nearest qualifying level, median % away": round(q.groupby(["asset", "event_date", "direction", "ts"]).pct.min().median(), 2), "its median No price": round(q.sort_values("pct").groupby(["asset", "event_date", "direction", "ts"]).px.first().median(), 3)})
print(pd.DataFrame(rows).to_string(index=False))
t1 = live.copy(); print(f"\n   when the live rule's trades were entered: at the first snapshot of the window on {int(((t1.up & (t1.hours > 8.9)) | (~t1.up & (t1.hours > 5.9))).sum())} of {len(t1)}; in the last third of the window on {int(((t1.up & (t1.hours < 5)) | (~t1.up & (t1.hours < 3.33))).sum())}")
