#!/usr/bin/env python3
"""c49_period_paper.py — PAPER candidate on the MONTHLY touch ladders of Solana and XRP (frozen 2026-12-13; places no orders).

    python research/scripts/c49_period_paper.py [--books research/data/books_period.sqlite] > research/data/c49_period_paper.txt

c47 found that on 15 months of taker fills a 'won't be touched' bet on a monthly SOL / XRP level made a few % when the level was
far, the price was not heading for it, and under half the month was left; the same rule made nothing on BTC and ETH. The sample was
small and many variants were tried, so this follows the ONE rule below forward on real logged order books before anything else.
THE RULE (frozen, do not tune): monthly ladder; under 15 and at least 1 day left; level at least 2 typical moves away
  (% away / (30-day daily move x sqrt(days left))); price has not moved 3% or more toward the level over the last 7 days;
  No on offer at 80c-97c (No ask = 1 - best Yes bid). One $50 bet per market at the first logged snapshot that qualifies, held to the end.
  Fee 0.01 x shares x p x (1-p). BTC and ETH are followed under the same rule as a comparison only.
Result of a bet: lost if the market's book disappeared before the month ended (the level was touched), won if the month ended
first; an open bet is valued at what No could be sold for now (1 - best Yes ask).
Needs <pre>_hourly.duckdb from c48_hourly_klines.py for the 30-day move and the 7-day change; a snapshot whose day has no
volatility figure is skipped and counted.
"""
import argparse, os, sqlite3, time
from datetime import datetime
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("--books", default="research/data/books_period.sqlite"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--freeze", default="2026-12-13")
ap.add_argument("--stake", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--now", type=int, default=None, help="testing only")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n)
RULE = dict(k=2.0, max_days=15.0, min_days=1.0, toward=3.0, lo=0.80, hi=0.97)
PRE = {"solana": "sol", "xrp": "xrp", "bitcoin": "btc", "ethereum": "eth"}; CAND = ("solana", "xrp")
t_freeze = int(datetime.fromisoformat(a.freeze).replace(tzinfo=NY).timestamp()); now = a.now or int(time.time())
print(f"##### c49 monthly-ladder PAPER candidate, frozen {a.freeze}. Run {datetime.fromtimestamp(now, NY):%Y-%m-%d %H:%M} NY. No orders are placed.")
print(f"rule: monthly ladder, {RULE['min_days']:g}-{RULE['max_days']:g} days left, {RULE['k']:g}+ typical moves away, 7-day move under +{RULE['toward']:g}% toward the level, No at {RULE['lo']:.2f}-{RULE['hi']:.2f}, ${a.stake:g} per market")
if not os.path.exists(a.books): print("NO BOOKS FILE yet"); raise SystemExit(0)
con = sqlite3.connect(f"file:{a.books}?mode=ro", uri=True)
B = pd.read_sql(f"SELECT ts, condition_id, asset, event_slug, direction, strike, window_end, spot, best_bid, best_bid_sz, best_ask FROM books WHERE family = 'hit_monthly' AND ts >= {t_freeze} AND ts <= {now}", con)
M = pd.read_sql("SELECT condition_id, gone_ts, window_end FROM markets WHERE family = 'hit_monthly'", con).set_index("condition_id"); con.close()
print("\n=== 1. what the logger holds since the freeze ===")
if B.empty: print("no monthly books logged since the freeze")
else: print(B.groupby("asset").agg(markets=("condition_id", "nunique"), snapshots=("ts", "nunique"), first=("ts", lambda s: f"{datetime.fromtimestamp(s.min(), NY):%m-%d %H:%M}"), last=("ts", lambda s: f"{datetime.fromtimestamp(s.max(), NY):%m-%d %H:%M}")).to_string())
for x in CAND:
    if B.empty or x not in set(B.asset): print(f"NOTE: no {x} books logged yet - is the period logger running with --assets ...,{x}?")
bets = []; skipped = {}
for asset, b in (B.groupby("asset") if len(B) else []):
    pre = PRE.get(asset); hp = P(f"{pre}_hourly.duckdb") if pre else None
    if not hp or not os.path.exists(hp): print(f"NOTE: {asset}: no {pre}_hourly.duckdb - run c48_hourly_klines.py; no bets can be taken for it"); continue
    d = duckdb.connect(hp, read_only=True); h = d.execute("SELECT open_ts, open FROM klines ORDER BY open_ts").df(); d.close()
    t = pd.to_datetime(h.open_ts, unit="s", utc=True).dt.tz_convert("America/New_York"); mid = h[(t.dt.hour == 0).values].copy(); mid["day"] = t[(t.dt.hour == 0).values].dt.date.values
    op = mid.set_index("day").open; op = op.reindex(pd.date_range(op.index.min(), op.index.max(), freq="D").date); sig = (np.log(op).diff().rolling(30).std() * 100)
    hmap = dict(zip(h.open_ts.values.astype("int64"), h.open.values))
    b = b[b.best_bid.notna() & b.spot.notna()].sort_values(["ts", "condition_id"]).copy(); b["days_left"] = (b.window_end - b.ts) / 86400
    b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot, (b.spot - b.strike) / b.spot) * 100; b["px"] = 1 - b.best_bid
    b = b[(b.days_left < RULE["max_days"]) & (b.days_left >= RULE["min_days"]) & (b.pct > 0) & (b.px >= RULE["lo"]) & (b.px <= RULE["hi"])]
    done = set()
    for r in b.itertuples():
        if r.condition_id in done: continue
        day = datetime.fromtimestamp(r.ts, NY).date(); s = sig.get(day); p7 = hmap.get((r.ts // 3600) * 3600 - 7 * 86400)
        if s is None or not (s > 0) or p7 is None: skipped[asset] = skipped.get(asset, 0) + 1; continue
        mv = r.pct / (s * np.sqrt(r.days_left)); toward = (r.spot / p7 - 1) * 100 * (1 if r.direction == "↑" else -1)
        if mv < RULE["k"] or toward >= RULE["toward"]: continue
        done.add(r.condition_id); sh = a.stake / r.px; fee = a.fee_rate * sh * r.px * (1 - r.px); g = M.gone_ts.get(r.condition_id); last = B[B.condition_id == r.condition_id].sort_values("ts").iloc[-1]
        if pd.notna(g) and g < r.window_end - 900: st, val = "LOST", 0.0
        elif now >= r.window_end: st, val = "won", sh
        else: st, val = "open", sh * (1 - last.best_ask) if pd.notna(last.best_ask) else sh * r.px
        bets.append(dict(asset=asset, month=r.event_slug.split("-hit-in-")[-1], level=f"{r.direction}{r.strike:g}", entered=f"{datetime.fromtimestamp(r.ts, NY):%m-%d %H:%M}", days_left=round(r.days_left, 1), pct_away=round(r.pct, 1), moves=round(mv, 2), d7_toward=round(toward, 1),
                         no_price=round(r.px, 3), shares=round(sh, 1), on_offer=round(r.best_bid_sz or 0), filled_at_best="yes" if (r.best_bid_sz or 0) >= sh else "NO", status=st, net=round(val - a.stake - fee, 2)))
for k_, v in skipped.items(): print(f"NOTE: {k_}: {v} qualifying-price snapshots skipped for want of a volatility figure or a 7-day-ago price (top up {PRE[k_]}_hourly.duckdb)")
T = pd.DataFrame(bets)
def summ(x):
    s_ = x[x.status != "open"]; return pd.Series({"bets": len(x), "settled": len(s_), "won": int((s_.status == "won").sum()), "lost": int((s_.status == "LOST").sum()), "settled net $": round(s_.net.sum(), 2), "open": int((x.status == "open").sum()), "open value vs cost $": round(x[x.status == "open"].net.sum(), 2),
                                             "avg No price": round(x.no_price.mean(), 3), "not fully on offer at best": int((x.filled_at_best == "NO").sum())})
for title, sel in (("2. THE CANDIDATE: Solana and XRP", CAND), ("3. comparison only: Bitcoin and Ethereum under the same rule (c47: no edge expected)", ("bitcoin", "ethereum"))):
    print(f"\n=== {title} ===")
    x = T[T.asset.isin(sel)] if len(T) else T
    if x.empty: print("no bets yet"); continue
    print(pd.concat([x.groupby("asset").apply(summ, include_groups=False), summ(x).to_frame("all").T]).to_string()); print(x.drop(columns=["shares"]).to_string(index=False))
print("\nReading it: c47's history for this rule was SOL 71 bets, 3 lost, +2.6%; XRP 68 bets, 1 lost, +5.7% (15 months). About 4-5 bets a month per asset are expected, so this needs months, not days.")
