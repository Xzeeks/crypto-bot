#!/usr/bin/env python3
"""c19_arb_scan.py — riskless-arbitrage scan of the logged order books (both ladders, both assets).

    python research/scripts/c19_arb_scan.py research/data/books.sqlite [--data-dir research/data] [--fee-rate 0.01] [--min-profit 1]

Looks, at every logger tick, for pairs of orders that could have been bought together for less than they are certain to pay:

  A  close ladder order     "above K_low" must be worth at least "above K_high".
                            Buy Yes(K_low) + No(K_high): pays $1 at least (pays $2 if the close lands between them).
  B  touch ladder order     the nearer barrier is touched whenever the farther one is.
                            Buy Yes(near) + No(far): pays $1 at least.
  C  touch vs close         same day, before the noon print. A close above K means every ↑ barrier at or below K was touched;
                            a close at or below K means every ↓ barrier at or above K was touched.
                            C-up:   buy touch-Yes(↑X, X <= K) + close-No(K)   -> pays $1 at least
                            C-down: buy touch-Yes(↓X, X >= K) + close-Yes(K)  -> pays $1 at least
  D  stale quotes           a barrier the Binance candles show as already touched whose Yes can still be bought below $1
                            (needs the klines in <asset>_hit.duckdb). Not an arbitrage on its own terms — a speed trade — listed
                            for size only.

"No" is bought through the Yes book (No price = 1 - Yes bid): Polymarket shows one mirrored book per market, so Yes + No < $1
inside one market cannot occur and is not scanned.

Each pair is walked level by level through both logged books while price_1 + price_2 + taker fees < $1; depth shared between
pairs in the same tick is used once (best pair first). An EPISODE is one run of consecutive ticks (<= 5 min apart) in which the
same check on the same event shows an arbitrage. Profit is counted once per episode: at the first tick (what reacting once
would take) and at the best tick (ceiling). Episodes seen in a single tick only may be a timing artefact: the books of one
tick are fetched one after another over a few seconds.
"""
import argparse, json, os, sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
NY = ZoneInfo("America/New_York")
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data")
ap.add_argument("--fee-rate", type=float, default=0.01, help="taker fee = shares x rate x price x (1 - price), charged on both legs")
ap.add_argument("--min-profit", type=float, default=1.0, help="episodes below this many dollars (best tick) are counted but not listed")
ap.add_argument("--gap", type=int, default=300, help="ticks further apart than this start a new episode (seconds)")
ap.add_argument("--top", type=int, default=25, help="episodes to list per asset")
a = ap.parse_args()
FEE = a.fee_rate
SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}; PRE = {"ethereum": "eth", "bitcoin": "btc"}


def ny(ts): return datetime.fromtimestamp(int(ts), NY).strftime("%m-%d %H:%M")


class Leg:
    """One side of a pair: buying Yes (walk the asks up) or buying No (walk the Yes bids down, price = 1 - bid)."""
    def __init__(self, row, side):
        self.row, self.side = row, side
    def levels(self, books):
        key = (self.row.Index, self.side)
        if key not in books:
            if self.side == "yes": lv = [[p, z] for p, z in sorted(json.loads(self.row.asks_json)) if 0 < p < 1 and z > 0]
            else: lv = [[1 - p, z] for p, z in sorted(json.loads(self.row.bids_json), reverse=True) if 0 < p < 1 and z > 0]
            books[key] = lv
        return books[key]


def take(l1, l2, books):
    """Buy matched shares of both legs while the pair costs less than $1 after fees. Consumes depth. -> (shares, cost, profit)"""
    b1, b2 = l1.levels(books), l2.levels(books); i = j = 0; shares = cost = profit = 0.0
    while i < len(b1) and j < len(b2):
        p1, z1 = b1[i]; p2, z2 = b2[j]
        if z1 <= 1e-9: i += 1; continue
        if z2 <= 1e-9: j += 1; continue
        edge = 1 - p1 - p2 - FEE * (p1 * (1 - p1) + p2 * (1 - p2))
        if edge <= 1e-9: break
        q = min(z1, z2); shares += q; cost += q * (p1 + p2); profit += q * edge
        b1[i][1] -= q; b2[j][1] -= q
    return shares, cost, profit


def top_edge(p1, p2): return 1 - p1 - p2 - FEE * (p1 * (1 - p1) + p2 * (1 - p2))


def scan_asset(con, asset):
    b = pd.read_sql("SELECT ts, family, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json "
                    "FROM books WHERE asset = ? AND ts < resolve_ts ORDER BY ts", con, params=(asset,))
    if b.empty: return None, None, None
    b = b.reset_index(drop=True)
    cands, near = [], {"A": [], "B": [], "C": []}      # near: best top-of-book edge per tick-group, arbitrage or not
    ticks = b.ts.nunique()

    def pairs_ordered(g, order_asc):
        """g: one ladder in one tick. order_asc=True: lower strike is the one worth more (close ladder, ↑ barriers)."""
        g = g.sort_values("strike", ascending=order_asc)
        rows = list(g.itertuples()); out = []; best = -9.0
        ask = np.array([r.best_ask if r.best_ask == r.best_ask and r.best_ask is not None else np.nan for r in rows], float)
        bid = np.array([r.best_bid if r.best_bid == r.best_bid and r.best_bid is not None else np.nan for r in rows], float)
        for j in range(1, len(rows)):
            if not bid[j] > 0: continue
            for i in range(j):
                if not ask[i] > 0: continue
                e = top_edge(ask[i], 1 - bid[j]); best = max(best, e)
                if e > 1e-9: out.append((e, Leg(rows[i], "yes"), Leg(rows[j], "no")))
        return out, best

    def settle(check, ts, ed, extra, plist, books):
        for e, l1, l2 in sorted(plist, key=lambda x: -x[0]):
            sh, cost, pr = take(l1, l2, books)
            if sh > 0:
                cands.append(dict(check=check, ts=ts, event_date=ed, grp=extra, shares=sh, cost=cost, profit=pr, edge=e,
                                  leg1=f"{l1.row.family} {l1.row.direction}{l1.row.strike:g} {l1.side}",
                                  leg2=f"{l2.row.family} {l2.row.direction}{l2.row.strike:g} {l2.side}"))

    for ts, t in b.groupby("ts", sort=True):
        # A — close ladder order
        for ed, g in t[t.family == "above"].groupby("event_date"):
            if len(g) < 2: continue
            pl, best = pairs_ordered(g, True); near["A"].append(best)
            if pl: settle("A", ts, ed, "", pl, {})
        # B — touch ladder order (↑: lower barrier is nearer; ↓: higher barrier is nearer)
        for (ed, d), g in t[t.family == "hit"].groupby(["event_date", "direction"]):
            if len(g) < 2: continue
            pl, best = pairs_ordered(g, d == "↑"); near["B"].append(best)
            if pl: settle("B", ts, ed, d, pl, {})
        # C — touch vs close, same event date (touch books only exist on their own day, so ts is inside the touch window)
        for ed, g in t.groupby("event_date"):
            ab, hi = g[g.family == "above"], g[g.family == "hit"]
            if ab.empty or hi.empty: continue
            pl, best = [], -9.0
            A_, H_ = list(ab.itertuples()), list(hi.itertuples())
            for h in H_:
                if not (h.best_ask is not None and h.best_ask > 0): continue
                for k in A_:
                    if h.direction == "↑" and h.strike <= k.strike and k.best_bid is not None and k.best_bid > 0:
                        e = top_edge(h.best_ask, 1 - k.best_bid); l2 = Leg(k, "no")
                    elif h.direction == "↓" and h.strike >= k.strike and k.best_ask is not None and k.best_ask > 0:
                        e = top_edge(h.best_ask, k.best_ask); l2 = Leg(k, "yes")
                    else: continue
                    best = max(best, e)
                    if e > 1e-9: pl.append((e, Leg(h, "yes"), l2))
            near["C"].append(best)
            if pl: settle("C", ts, ed, "", pl, {})
    c = pd.DataFrame(cands)
    return b, c, dict(ticks=ticks, near=near)


def episodes(c):
    """Collapse pair-level hits into episodes per (check, event_date, grp)."""
    if c.empty: return pd.DataFrame()
    t = c.groupby(["check", "event_date", "grp", "ts"]).agg(profit=("profit", "sum"), cost=("cost", "sum"), shares=("shares", "sum"),
                                                              edge=("edge", "max"), pairs=("profit", "size"),
                                                              legs=("leg1", lambda s: ""), ).reset_index()
    lab = c.sort_values("profit", ascending=False).groupby(["check", "event_date", "grp", "ts"]).first()[["leg1", "leg2"]]
    t = t.join(lab, on=["check", "event_date", "grp", "ts"]).sort_values(["check", "event_date", "grp", "ts"])
    new = (t.groupby(["check", "event_date", "grp"]).ts.diff().fillna(1e9) > a.gap)
    t["ep"] = new.cumsum()
    out = []
    for ep, g in t.groupby("ep"):
        best = g.loc[g.profit.idxmax()]; first = g.iloc[0]
        out.append(dict(check=first.check, event_date=first.event_date, grp=first.grp, start=first.ts, ticks=len(g),
                        minutes=(g.ts.iloc[-1] - g.ts.iloc[0]) / 60, first_profit=first.profit, best_profit=best.profit,
                        best_cost=best.cost, best_shares=best.shares, best_edge=best.edge, leg1=best.leg1, leg2=best.leg2))
    return pd.DataFrame(out)


def stale_quotes(b, asset):
    """D — barriers already touched (per finished Binance candles) whose Yes is still offered below $1."""
    path = os.path.join(a.data_dir, f"{PRE[asset]}_hit.duckdb")
    if not os.path.exists(path): print(f"  (no {path} — section D skipped)"); return
    import duckdb
    d = duckdb.connect(path, read_only=True)
    k = d.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df()
    m = d.execute("SELECT CAST(event_date AS VARCHAR) event_date, direction, strike, window_start, window_end FROM markets").df(); d.close()
    h = b[b.family == "hit"].merge(m, on=["event_date", "direction", "strike"], how="inner")
    if h.empty or k.empty: print("  (no overlap with the candle history)"); return
    kts, hi, lo = k.open_ts.values, k.high.values, k.low.values
    rows = []
    for (ed, dr, st), g in h.groupby(["event_date", "direction", "strike"]):
        ws = int(g.window_start.iloc[0]); i0 = np.searchsorted(kts, ws)
        hit = (hi[i0:] >= st) if dr == "↑" else (lo[i0:] <= st)
        if not hit.any(): continue
        t_touch = int(kts[i0:][np.argmax(hit)]) + 60           # the touching candle is finished at this time
        if t_touch > g.window_end.iloc[0]: continue
        late = g[g.ts >= t_touch]
        for r in late.itertuples():
            lv = [(p, z) for p, z in sorted(json.loads(r.asks_json)) if 0 < p < 1]
            sh = sum(z for p, z in lv); pr = sum(z * (1 - p - FEE * p * (1 - p)) for p, z in lv)
            rows.append(dict(event_date=ed, barrier=f"{dr}{st:g}", touch=ny(t_touch), seen=ny(r.ts), age_s=r.ts - t_touch,
                             best_ask=r.best_ask, shares=sh, profit=pr))
    last = int(kts[-1]) + 60
    print(f"  candle history ends {ny(last)} NY; barriers touched after that are not covered")
    if not rows: print("  no book of a touched barrier was logged after its touch — books are pulled before the next 2-minute tick"); return
    s = pd.DataFrame(rows); s = s[s.shares > 0]
    if s.empty: print("  touched barriers were logged after the touch, but with no Yes offered below $1"); return
    first = s.sort_values("age_s").groupby(["event_date", "barrier"]).first().reset_index()
    print(f"  touched barriers still offering Yes below $1 at a later tick: {len(first)}; "
          f"profit if all of it were bought at the first such tick: ${first.profit.sum():,.0f} ({first.shares.sum():,.0f} shares)")
    print(first.sort_values("profit", ascending=False).head(15).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
lo_ts, hi_ts = con.execute("SELECT MIN(ts), MAX(ts) FROM books").fetchone()
print(f"=== c19 arbitrage scan — books {ny(lo_ts)} to {ny(hi_ts)} NY, taker fee rate {FEE} on both legs ===\n")
NAMES = {"A": "A close-ladder order", "B": "B touch-ladder order", "C": "C touch vs close"}
grand = []
for asset in ("ethereum", "bitcoin"):
    b, c, info = scan_asset(con, asset)
    if b is None: print(f"{SHORT[asset]}: no books"); continue
    days = max(1.0, (b.ts.max() - b.ts.min()) / 86400)
    print(f"##### {SHORT[asset]} — {info['ticks']:,} ticks over {days:.1f} days")
    print("how close the books come (best pair per tick, top of book, after fees; positive = arbitrage):")
    for ch in "ABC":
        v = np.array(info["near"][ch]); v = v[v > -9]
        if len(v) == 0: print(f"  {NAMES[ch]:22s} no comparable pairs"); continue
        print(f"  {NAMES[ch]:22s} checks {len(v):>7,}   median {np.median(v) * 100:+6.2f}c   best 1% {np.percentile(v, 99) * 100:+6.2f}c   "
              f"max {v.max() * 100:+6.2f}c   positive {np.mean(v > 1e-9) * 100:5.2f}% of checks")
    e = episodes(c)
    if e.empty: print("\nno arbitrage in any tick.\n")
    else:
        e["asset"] = SHORT[asset]; grand.append(e)
        e["kind"] = np.where(e.ticks >= 2, "2+ ticks", "1 tick")
        s = e.groupby(["check", "kind"]).agg(episodes=("start", "size"), first_profit=("first_profit", "sum"), best_profit=("best_profit", "sum"),
                                              median_best=("best_profit", "median"), max_best=("best_profit", "max"),
                                              median_min=("minutes", "median")).reset_index()
        s["per_day_first"] = s.first_profit / days
        print("\nepisodes (profit in $, counted once per episode):")
        print(s.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        big = e[e.best_profit >= a.min_profit].sort_values("best_profit", ascending=False).head(a.top).copy()
        if len(big):
            big["start"] = big.start.map(ny)
            print(f"\nlargest episodes (best tick >= ${a.min_profit:g}):")
            print(big[["check", "event_date", "start", "ticks", "minutes", "first_profit", "best_profit", "best_cost", "best_edge", "leg1", "leg2"]]
                  .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        dd = e.assign(day=e.start.map(lambda t: datetime.fromtimestamp(int(t), NY).strftime("%Y-%m-%d"))).groupby("day").agg(
            episodes=("start", "size"), first_profit=("first_profit", "sum"), persisted=("first_profit", lambda s: s[e.loc[s.index, "ticks"] >= 2].sum()))
        print("\nby NY day (first-tick profit; 'persisted' = episodes seen in 2+ ticks only):")
        print(dd.to_string(float_format=lambda x: f"{x:,.2f}"))
    print("\nD stale quotes on touched barriers:")
    stale_quotes(b, asset)
    print()

if grand:
    g = pd.concat(grand); span = max(1.0, (hi_ts - lo_ts) / 86400)
    p = g[g.ticks >= 2]
    print("=== verdict ===")
    print(f"all episodes: {len(g)}, first-tick profit ${g.first_profit.sum():,.2f} over {span:.1f} days = ${g.first_profit.sum() / span:,.2f}/day")
    print(f"seen in 2+ ticks (not a fetch-timing artefact): {len(p)}, first-tick profit ${p.first_profit.sum():,.2f} = ${p.first_profit.sum() / span:,.2f}/day; "
          f"capital tied up at the best tick, largest episode: ${p.best_cost.max() if len(p) else 0:,.0f}")
else:
    print("=== verdict ===\nno arbitrage found in any check on either asset.")
