#!/usr/bin/env python3
"""c29_entry_time.py — does waiting until later in the day pay? Touch-ladder No, by hours left and by distance in typical moves.

    python research/scripts/c29_entry_time.py research/data/books.sqlite [--data-dir research/data] > research/data/c29_entry_time.txt

For both touch-selling directions (sell upside = No on a reach level, sell downside = No on a dip level), ETH and BTC pooled:
  PRICE  what No actually cost in the logged books: one observation per level, per event-day, per hours-left bucket (the
         median best offer in that bucket), only while the level was still untouched and filter v1's 24h-move condition held.
  RISK   how often such a level was touched in the time left, from the 1m candles since 2020 (same v1 condition): looked up at
         each observation's own distance in typical moves, so price and risk are compared like for like.
Typical move = 30-day realized volatility scaled to the time left; z = distance / typical move. No distance band is applied:
late in the day a level 2% away can be as many typical moves away as a 6% level is at 3pm.
A study only: 26 days of prices against 7 years of risk. It changes no strategy.
"""
import argparse, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01)
ap.add_argument("--min-n", type=int, default=8, help="smallest number of level-days for a cell to be printed")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); PRE = {"ethereum": "eth", "bitcoin": "btc"}; P = lambda n: os.path.join(a.data_dir, n)
HB = [0.1, 0.5, 1, 2, 3, 4, 6, 9]; HLAB = ["under 30m", "30m-1h", "1-2h", "2-3h", "3-4h", "4-6h", "6-9h"]
HGRID = [0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 9]
ZB = [0, 1.5, 2, 2.5, 3, 4, 6, 99]; ZLAB = ["under 1.5", "1.5-2", "2-2.5", "2.5-3", "3-4", "4-6", "6+"]
ZF = [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 99]
mid = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())
def keep(side, r24): return (r24 >= -2) if side == "dn" else ((r24 >= -4) & (r24 <= 2))

HIST, OBS = [], []
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts")
    t, hi, lo, cl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(ts):
        i = np.searchsorted(t, ts); ok = (i < len(t)) & (t[np.minimum(i, len(t) - 1)] == ts); return np.where(ok, cl[np.minimum(i, len(t) - 1)], np.nan)
    d0 = datetime.fromtimestamp(t[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(t[-1], NY).date()
    dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    dc = pd.Series(close_at(np.array([mid(d) for d in dl])), index=dl).ffill(); rv30 = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100
    # ---- risk: every day since the first with a 30-day vol, every entry time in HGRID, levels 0.25% .. 12% away on each side
    pg = np.arange(0.25, 12.01, 0.25)
    for D in dl[31:-1]:
        rv = rv30.get(D, np.nan)
        if rv != rv or rv <= 0: continue
        i0, i1 = np.searchsorted(t, mid(D)), np.searchsorted(t, mid(D + timedelta(days=1)))
        if i1 - i0 < 1300: continue
        H, L = hi[i0:i1], lo[i0:i1]; cH, cL = np.maximum.accumulate(H), np.minimum.accumulate(L); rH, rL = np.maximum.accumulate(H[::-1])[::-1], np.minimum.accumulate(L[::-1])[::-1]
        t1 = mid(D + timedelta(days=1)); sig = rv / np.sqrt(365)
        for h in HGRID:
            te = int(t1 - h * 3600); j = np.searchsorted(t, te) - i0
            if j <= 0 or j + 1 >= i1 - i0 or t[i0 + j] != te: continue
            spot = cl[i0 + j]; prev = close_at(np.array([te - 86400]))[0]
            if prev != prev: continue
            r24 = (spot / prev - 1) * 100; z = pg / (sig * np.sqrt(h / 24))
            for side in ("up", "dn"):
                if not keep(side, r24): continue
                if side == "up": b = spot * (1 + pg / 100); valid = cH[j] < b; loss = rH[j + 1] >= b
                else: b = spot * (1 - pg / 100); valid = cL[j] > b; loss = rL[j + 1] <= b
                HIST.append(pd.DataFrame({"side": side, "h": h, "z": z[valid], "loss": loss[valid], "year": D.year}))
    # ---- prices: the logged touch-ladder books
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    mk = dd.execute("SELECT CAST(event_date AS VARCHAR), direction, strike, window_start, window_end FROM markets").fetchall(); dd.close()
    touch_at, wend = {}, {}
    for ed, dr, kx, ws, we in mk:
        key = (ed[:10], dr, float(kx)); wend[key] = int(we); a0, a1 = np.searchsorted(t, int(ws)), np.searchsorted(t, int(we))
        if a1 > a0:
            hit = (hi[a0:a1] >= float(kx)) if dr == "↑" else (lo[a0:a1] <= float(kx))
            if hit.any(): touch_at[key] = int(t[a0:a1][np.argmax(hit)]) + 60
    b = pd.read_sql("SELECT ts, event_date, direction, strike, spot, best_bid, best_bid_sz FROM books WHERE family='hit' AND asset=? AND best_bid IS NOT NULL", con, params=(asset,))
    keys = list(zip(b.event_date, b.direction, b.strike.astype(float)))
    b["we"] = [wend.get(k_, np.nan) for k_ in keys]; b["tk"] = [touch_at.get(k_, np.inf) for k_ in keys]; b = b[b.we.notna() & (b.ts < b.tk)].copy()
    b["hours"] = (b.we - b.ts) / 3600; b = b[(b.hours > HB[0]) & (b.hours <= HB[-1])]
    b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100); b = b[b.pct > 0]
    b["px"] = 1 - b.best_bid; b = b[(b.px > 0.5) & (b.px < 1)]
    b["side"] = np.where(b.direction == "↑", "up", "dn"); b["r24"] = (b.spot / close_at(((b.ts.values - 86400) // 60 * 60)) - 1) * 100
    b = b[b.r24.notna() & np.where(b.side == "up", (b.r24 >= -4) & (b.r24 <= 2), b.r24 >= -2)]
    b["rv"] = [rv30.get(datetime.fromtimestamp(x, NY).date(), np.nan) for x in b.ts]; b = b[b.rv > 0]
    b["z"] = b.pct / (b.rv / np.sqrt(365) * np.sqrt(b.hours / 24)); b["usd"] = b.px * b.best_bid_sz
    b["hb"] = pd.cut(b.hours, HB, labels=HLAB); b["loss"] = np.isfinite(b.tk.values); b["asset"] = asset
    g = b.groupby(["asset", "event_date", "direction", "strike", "side", "hb"], observed=True).agg(px=("px", "median"), z=("z", "median"), pct=("pct", "median"), usd=("usd", "median"), loss=("loss", "first"), snaps=("px", "size")).reset_index()
    OBS.append(g)
H = pd.concat(HIST, ignore_index=True); O = pd.concat(OBS, ignore_index=True)
H["hb"] = pd.cut(H.h, HB, labels=HLAB); H["zf"] = pd.cut(H.z, ZF, labels=False); H["zb"] = pd.cut(H.z, ZB, labels=ZLAB)
look = H.groupby(["side", "hb", "zf"], observed=True).loss.agg(["mean", "size"])
O["zf"] = pd.cut(O.z, ZF, labels=False); O["zb"] = pd.cut(O.z, ZB, labels=ZLAB)
O = O.join(look.rename(columns={"mean": "hloss", "size": "hist_n"}), on=["side", "hb", "zf"]); O = O[O.hist_n >= 300].copy()
yr = H.groupby(["side", "hb", "zb", "year"], observed=True).loss.agg(["mean", "size"]).reset_index(); yr = yr[yr["size"] >= 200]
worst = yr.groupby(["side", "hb", "zb"], observed=True)["mean"].max().rename("worst")
O["net"] = np.where(O.loss, -1.0, 1 / O.px - 1) - a.fee_rate * (1 - O.px)          # realised return per $ staked, after the taker fee
O["ev"] = (1 - O.hloss) / O.px - 1 - a.fee_rate * (1 - O.px)                        # expected return per $ at the historical loss rate
print(f"##### entry-time study: prices from {O.event_date.nunique()} event-days of logged books ({O.event_date.min()} .. {O.event_date.max()}), {len(O):,} level-day-bucket observations;")
print(f"      risk from {H.year.min()}-{H.year.max()} candles ({len(H):,} level-entries). Filter v1's 24h-move condition applied to both. Taker fee rate {a.fee_rate}.")
print("level-days = levels x event-days seen in that cell. price = median best offer for No. affords % = 1 - price (the loss rate the price can pay for).")
print("hist loss % = share touched in the time left, 2020 on, at the same distance in typical moves; worst yr = the worst single year. margin = affords - hist loss.")
print("EV/$ % = expected return per dollar at the historical loss rate, after fees. seen: losses and return per dollar actually realised in the logged days.")
print("$ at best = median dollars on offer at the best price (one level of the book).")
for side, title in (("up", "SELL UPSIDE (No on a reach level; rule today: 3-7% above, 3-9h left)"), ("dn", "SELL DOWNSIDE (No on a dip level; rule today: 4-7% below, 2-6h left)")):
    x = O[O.side == side]; rows = []
    for hb in HLAB[::-1]:
        for zb in ZLAB:
            c = x[(x.hb == hb) & (x.zb == zb)]
            if len(c) < a.min_n: continue
            w = worst.get((side, hb, zb), np.nan)
            rows.append({"hours left": hb, "typical moves away": zb, "level-days": len(c), "median % away": round(c.pct.median(), 1), "price": round(c.px.median(), 4), "affords %": round((1 - c.px).mean() * 100, 2),
                         "hist loss %": round(c.hloss.mean() * 100, 2), "worst yr %": round(w * 100, 2) if w == w else np.nan, "margin pts": round(((1 - c.px) - c.hloss).mean() * 100, 2), "EV/$ %": round(c.ev.mean() * 100, 2),
                         "seen losses": int(c.loss.sum()), "seen net/$ %": round(c.net.mean() * 100, 2), "$ at best": round(c.usd.median())})
    print(f"\n================ {title} ================"); print(pd.DataFrame(rows).to_string(index=False))
    s = x.groupby("hb", observed=True).agg(level_days=("px", "size"), price=("px", "median"), affords=("px", lambda p: (1 - p).mean() * 100), hist=("hloss", lambda v: v.mean() * 100), ev=("ev", lambda v: v.mean() * 100),
                                             seen_losses=("loss", "sum"), seen_net=("net", lambda v: v.mean() * 100), usd=("usd", "median")).reindex(HLAB[::-1]).round(2)
    print(f"\n-- {side}: all distances of at least 2.5 typical moves, by hours left --")
    y = x[x.z >= 2.5]
    s = y.groupby("hb", observed=True).agg(level_days=("px", "size"), price=("px", "median"), affords=("px", lambda p: (1 - p).mean() * 100), hist=("hloss", lambda v: v.mean() * 100), ev=("ev", lambda v: v.mean() * 100),
                                             seen_losses=("loss", "sum"), seen_net=("net", lambda v: v.mean() * 100), usd=("usd", "median")).reindex(HLAB[::-1]).round(2)
    print(s.rename(columns={"level_days": "level-days", "affords": "affords %", "hist": "hist loss %", "ev": "EV/$ %", "seen_losses": "seen losses", "seen_net": "seen net/$ %", "usd": "$ at best"}).to_string())
