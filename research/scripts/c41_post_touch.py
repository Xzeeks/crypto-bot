#!/usr/bin/env python3
"""c41_post_touch.py — buying Yes on a daily touch level AFTER Binance has already touched it (asked 2026-12-13, from the wallet study c40).

    python research/scripts/c41_post_touch.py research/data/books.sqlite [--data-dir research/data] > research/data/c41_post_touch.txt

A touch level resolves Yes once any Binance 1-minute candle reaches it. Polymarket takes some minutes to close the market, and
until then the order book stays up. If Yes is still on offer under $1 after the touch, buying it pays the difference at resolution.
For every level the 1-minute candles say was touched during the logged period:
  touch_open = start of the first candle that reached the level; 'candle closed' = touch_open + 60s (when that candle is final).
  We look at the logged Yes offers in each snapshot after the touch: best offer, and dollars on offer at or under 0.99 / 0.995 / 0.999.
Two speeds: FAST = first snapshot at or after touch_open (needs a live price, acting inside the touching minute);
            SLOW = first snapshot at or after the candle closed (what the trader's own finished-candle check sees).
Outcome = Polymarket's recorded one. A touched-by-candles level that Polymarket resolved No is the risk of this trade; they are listed.
The logger takes one snapshot a minute, so anything that came and went between snapshots is not seen. Taker fee rate 0.01.
"""
import argparse, json, os, sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--cap", type=float, default=50)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True); t0 = con.execute("SELECT MIN(ts) FROM books WHERE family='hit'").fetchone()[0]
RES = {}
if os.path.exists(P("resolution.duckdb")):
    d = duckdb.connect(P("resolution.duckdb"), read_only=True); RES = {str(m): c for m, c in d.execute("SELECT market_id, closed_ts FROM res WHERE family='hit' AND closed").fetchall()}; d.close()
def offers(js, lim):
    try: return sum(p * z for p, z in json.loads(js) if 0 < p <= lim + 1e-9)
    except Exception: return 0.0
def buy(js, lim, usd):
    """Walk the Yes offers up to the limit with at most usd dollars -> (cost, shares)."""
    cost = sh = 0.0
    for p, z in sorted(json.loads(js)):
        if not (0 < p <= lim + 1e-9) or usd - cost <= 1e-9: break
        take = min(p * z, usd - cost); cost += take; sh += take / p
    return cost, sh
T = []; SN = []
for asset, pre in PRE.items():
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    m = dd.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, market_id, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets WHERE outcome IS NOT NULL").df(); m["event_date"] = m.event_date.str[:10]
    k = dd.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df(); dd.close(); kts, khi, klo = k.open_ts.values.astype("int64"), k.high.values, k.low.values
    for r in m.itertuples():
        if r.we < t0: continue
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we)); h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
        if i1 <= i0 or not h.any(): continue
        to = int(kts[i0:i1][np.argmax(h)]); closed = RES.get(str(r.market_id))
        b = pd.read_sql("SELECT ts, best_bid, best_ask, best_ask_sz, asks_json FROM books WHERE family='hit' AND asset=? AND event_date=? AND direction=? AND strike=? AND ts>=? ORDER BY ts", con, params=(asset, r.event_date, r.direction, float(r.strike), to - 180))
        pre_ = b[b.ts < to]; post = b[b.ts >= to]
        row = dict(asset=SH[asset], event=r.event_date, level=f"{r.direction}{r.strike:g}", outcome=int(r.outcome), touch=datetime.fromtimestamp(to, NY).strftime("%m-%d %H:%M"), touch_open=to,
                   yes_before=float(pre_.best_ask.iloc[-1]) if len(pre_) and pre_.best_ask.notna().iloc[-1] else np.nan, snaps_after=len(post), book_up_min=round((post.ts.max() - to) / 60, 1) if len(post) else 0.0,
                   closed_after_min=round((closed - to) / 60, 1) if closed else np.nan)
        for nm, tmin in (("fast", to), ("slow", to + 60)):
            q = post[(post.ts >= tmin) & post.asks_json.notna()]
            q = q[q.best_ask.notna()]
            row.update({f"{nm}_delay_s": np.nan, f"{nm}_ask": np.nan, f"{nm}_$<=0.99": 0.0, f"{nm}_$<=0.995": 0.0, f"{nm}_$<=0.999": 0.0, f"{nm}_cost_0.99": 0.0, f"{nm}_net_0.99": 0.0, f"{nm}_cost_0.995": 0.0, f"{nm}_net_0.995": 0.0})
            if q.empty: continue
            s = q.iloc[0]; row.update({f"{nm}_delay_s": int(s.ts - to), f"{nm}_ask": float(s.best_ask), f"{nm}_$<=0.99": offers(s.asks_json, 0.99), f"{nm}_$<=0.995": offers(s.asks_json, 0.995), f"{nm}_$<=0.999": offers(s.asks_json, 0.999)})
            for lim in (0.99, 0.995):
                c_, sh_ = buy(s.asks_json, lim, a.cap); row[f"{nm}_cost_{lim}"] = c_; row[f"{nm}_net_{lim}"] = (sh_ * r.outcome - c_ - a.fee_rate * sum(0 for _ in ())) if c_ > 0 else 0.0
                if c_ > 0: row[f"{nm}_net_{lim}"] = sh_ * r.outcome - c_ - a.fee_rate * sh_ * (c_ / sh_) * (1 - c_ / sh_)
        T.append(row)
        for s in post.itertuples():
            if s.asks_json is None: continue
            SN.append((SH[asset], r.event_date, row["level"], int(r.outcome), int(s.ts - to), s.best_ask, offers(s.asks_json, 0.99), offers(s.asks_json, 0.995), offers(s.asks_json, 0.999)))
T = pd.DataFrame(T); SN = pd.DataFrame(SN, columns=["asset", "event", "level", "outcome", "sec", "ask", "u99", "u995", "u999"]); days = sorted(T.event.unique())
print(f"##### c41 post-touch: {len(T)} levels touched by the candles on {len(days)} logged event-days ({days[0]} .. {days[-1]}); ETH {int((T.asset == 'ETH').sum())}, BTC {int((T.asset == 'BTC').sum())}")
bad = T[T.outcome == 0]
print(f"Polymarket resolved {int((T.outcome == 1).sum())} of them Yes and {len(bad)} No." + ("" if bad.empty else " The No ones (candle says touched, Polymarket says not: the trade's risk):\n" + bad[["asset", "event", "level", "touch", "yes_before", "fast_ask", "slow_ask"]].to_string(index=False)))
print(f"\n=== 1. how long the book stays up, and how long Polymarket takes to close the market (minutes after the touching candle opened) ===")
print(T[["book_up_min", "closed_after_min", "yes_before"]].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(2).T[["count", "10%", "25%", "50%", "75%", "90%", "max"]].to_string())
print(f"levels with at least one logged snapshot after the touch: {int((T.snaps_after > 0).sum())} of {len(T)}")
print(f"\n=== 2. what Yes costs after the touch ===")
for nm, lab in (("fast", "FAST: first snapshot at or after the touching candle opened"), ("slow", "SLOW: first snapshot after the touching candle closed")):
    q = T[T[f"{nm}_ask"].notna()]; print(f"-- {lab}: {len(q)} of {len(T)} levels had a Yes offer; median delay {q[f'{nm}_delay_s'].median():.0f}s")
    bands = pd.cut(q[f"{nm}_ask"], [0, 0.5, 0.9, 0.97, 0.99, 0.995, 0.999, 1.0], labels=["under 50c", "50-90c", "90-97c", "97-99c", "99-99.5c", "99.5-99.9c", "99.9c+"])
    print("   best Yes offer: " + "; ".join(f"{b}: {n}" for b, n in bands.value_counts().sort_index().items()))
    for lim in ("0.99", "0.995", "0.999"):
        c_ = q[f"{nm}_$<={lim}"]; print(f"   dollars on offer at or under {lim}: levels with any {int((c_ > 0).sum())}; median where any ${c_[c_ > 0].median() if (c_ > 0).any() else 0:,.0f}; total ${c_.sum():,.0f} over {len(days)} days (${c_.sum() / len(days):,.0f} a day)")
print(f"\n=== 3. the trade: buy Yes up to ${a.cap:g} a level at the first snapshot, held to resolution ===")
rows = []
for nm in ("fast", "slow"):
    for lim in (0.99, 0.995):
        c_, n_ = T[f"{nm}_cost_{lim}"].fillna(0), T[f"{nm}_net_{lim}"].fillna(0); tr = T[c_ > 0]
        d_ = tr.assign(n=n_[c_ > 0]).groupby("event").n.sum()
        rows.append({"speed": nm, "Yes at or under": lim, "trades": len(tr), "losses": int((tr.outcome == 0).sum()), "staked $": round(c_.sum()), "avg price": round(c_.sum() / (c_[c_ > 0] / (c_[c_ > 0] / 1)).sum(), 4) if len(tr) else np.nan, "net $": round(n_.sum(), 2),
                     "net/$ %": round(n_.sum() / c_.sum() * 100, 2) if c_.sum() else np.nan, "days traded": len(d_), "trades per day": round(len(tr) / len(days), 1), "worst day $": round(d_.min(), 2) if len(d_) else np.nan, "median minutes to close": tr.closed_after_min.median()})
print(pd.DataFrame(rows).drop(columns=["avg price"]).to_string(index=False))
print("\n=== 4. how the offer fades: all post-touch snapshots, by seconds since the touching candle opened ===")
SN["b"] = pd.cut(SN.sec, [-1, 60, 120, 180, 300, 600, 1200, 3600, 1e9], labels=["0-1 min", "1-2", "2-3", "3-5", "5-10", "10-20", "20-60", "over 60"])
print(SN[SN.outcome == 1].groupby("b", observed=True).agg(snapshots=("ask", "size"), levels=("level", lambda s: len(set(zip(SN.loc[s.index, "asset"], SN.loc[s.index, "event"], s)))), with_offer_under_99c_pct=("u99", lambda s: round((s > 0).mean() * 100, 1)), median_best_offer=("ask", "median"),
      median_usd_under_99c=("u99", lambda s: round(s[s > 0].median()) if (s > 0).any() else 0), median_usd_under_999=("u999", lambda s: round(s[s > 0].median()) if (s > 0).any() else 0)).to_string())

# ------------------------------------------------------------------ what takers actually did around touches (all pulled fills, not just the logged days)
print("\n\n=== 5. WHAT TAKERS DID AROUND THE TOUCH: every taker fill on a touched level, as a bet that it HAPPENS (buy Yes / sell No) at 50c or more, by seconds from the touching candle's open ===")
print("Fill times are on-chain block times. 'during the touching minute' mixes fills just before the touch with fills just after it: the candle does not say which second.")
G = []
for asset, pre in PRE.items():
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    m = dd.execute("SELECT condition_id, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets WHERE outcome = 1").df(); k = dd.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df(); kts, khi, klo = k.open_ts.values.astype("int64"), k.high.values, k.low.values; to = {}
    for r in m.itertuples():
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we)); h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
        if i1 > i0 and h.any(): to[r.condition_id] = int(kts[i0:i1][np.argmax(h)])
    f = dd.execute("SELECT condition_id, ts, price, size, upper(side) = 'BUY' AS buy, lower(outcome_label) = 'yes' AS yes, wallet FROM fills WHERE price > 0 AND price < 1").df(); dd.close()
    f["to"] = f.condition_id.map(to); f = f[f.to.notna() & (f.yes == f.buy)].copy(); f["sec"] = f.ts - f.to; f["px"] = np.where(f.buy, f.price, 1 - f.price); f["usd"] = f.px * f["size"]; f["pnl"] = f["size"] * (1 - f.px); f["asset"] = SH[asset]; G.append(f)
G = pd.concat(G, ignore_index=True); G = G[G.px >= 0.5]
G["when"] = pd.cut(G.sec, [-1e12, -3600, -600, -60, 0, 60, 120, 300, 900, 1e12], right=False, labels=["over 1h before", "10-60 min before", "1-10 min before", "the minute before", "during the touching minute", "1-2 min after", "2-5 min after", "5-15 min after", "over 15 min after"])
print(G.groupby("when", observed=True).agg(fills=("usd", "size"), wallets=("wallet", "nunique"), usd=("usd", lambda s: round(s.sum())), avg_price=("px", lambda s: round(np.average(s, weights=G.loc[s.index, "usd"]), 4)), profit=("pnl", lambda s: round(s.sum())), median_fill_usd=("usd", lambda s: round(s.median()))).assign(ret_pct=lambda x: (x.profit / x.usd * 100).round(2)).to_string())
aft = G[G.sec >= 0]; w = aft.groupby("wallet").agg(usd=("usd", "sum"), profit=("pnl", "sum"), fills=("usd", "size"), levels=("condition_id", "nunique"), avg_px=("px", "mean"), median_sec=("sec", "median")).sort_values("profit", ascending=False)
print(f"\nfrom the touching minute onward: ${aft.usd.sum():,.0f} bought, profit ${aft.pnl.sum():,.0f}, by {aft.wallet.nunique()} wallets; the top 5 took {w.profit.head(5).sum() / w.profit.sum() * 100:.0f}% of that profit and the top 20 took {w.profit.head(20).sum() / w.profit.sum() * 100:.0f}%")
w.head(10).reset_index().rename(columns={"index": "wallet"}).to_csv(P("c41_post_touch_wallets.csv"), index=False)
w.index = [x[:6] + ".." + x[-4:] for x in w.index]; print(w.head(10).round({"usd": 0, "profit": 0, "avg_px": 3, "median_sec": 0}).to_string())
d5 = G[(G.sec >= 0) & (G.sec < 60)]; print(f"\ninside the touching minute, by price paid: " + "; ".join(f"{b}: ${q.usd.sum():,.0f} at +{q.pnl.sum() / q.usd.sum() * 100:.1f}%" for b, q in d5.groupby(pd.cut(d5.px, [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]), observed=True)))
T.to_pickle(P("c41_post_touch.pkl"))
