#!/usr/bin/env python3
"""replay_check.py — does the live trader's rule engine pick the same trades as the shadow review?

    python trader/replay_check.py research/data/books.sqlite [--data-dir research/data] [--cap 250]

Feeds every logged tick, in time order, through trader/core.py (the code the live trader runs) and compares the result with the
v1 trades of research/scripts/c11_shadow_review.py section 7. Run the review first (the check-in does) so that
<data-dir>/c11_trades.pkl is current; --cap must be the review's cap ($250 at its default $1,000 capital). The rules do not depend on the cap,
so passing at the review's size shows the same logic the live book runs at $50.
Prints PASS or the trades that differ, and exits 1 on any difference. Run it after any change to core.py or to c11's rules.
"""
import argparse, os, sqlite3, sys
from datetime import datetime, timedelta
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trader.core import Engine, NY, load_day_moves, load_fed_days, load_min_moves, load_rules, midnight

ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=250, help="must be the cap the review was run with (c11 default: a quarter of its --bankroll)")
ap.add_argument("--day-moves-from", default=None, help="TEST ONLY: apply the weekday minimums from this event-day (run c11 with the same option first)"); a = ap.parse_args(); PRE = {"ethereum": "eth", "bitcoin": "btc"}


class Hist:
    """Prices from the candle tables on disk (the same ones c11 reads)."""
    def __init__(self):
        self.k, self.dc, self.ma = {}, {}, {}
        for asset, pre in PRE.items():
            parts = []
            for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
                p = os.path.join(a.data_dir, n)
                if os.path.exists(p):
                    d = duckdb.connect(p, read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
            k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts")
            self.k[asset] = (k.open_ts.values.astype("int64"), k.high.values, k.low.values, dict(zip(k.open_ts.values.astype("int64"), k.close.values)))
            kk = self.k[asset][3]; t0, t1 = int(k.open_ts.iloc[0]), int(k.open_ts.iloc[-1])
            f0 = datetime.fromtimestamp(t0, NY).date() + timedelta(days=1); f1 = datetime.fromtimestamp(t1, NY).date()
            dl = [f0 + timedelta(days=i) for i in range((f1 - f0).days + 1)]
            ts_, cl_ = k.open_ts.values.astype("int64"), k.close.values
            def mid_px(m): i = int(np.searchsorted(ts_, m, side="right")) - 1; return cl_[i] if i >= 0 and m - ts_[i] <= 60000 else np.nan      # as live_trader's midnight_price() and c11
            dc = pd.Series({d: mid_px(int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())) for d in dl}).ffill()
            self.dc[asset], self.ma[asset] = dc, dc.rolling(30).mean(); self.rvs = getattr(self, "rvs", {}); self.rvs[asset] = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100
    def close_at(self, asset, minute_ts):
        v = self.k[asset][3].get(int(minute_ts)); return None if v is None or v != v else float(v)
    def touched(self, asset, direction, strike, ws, ts):
        t, hi, lo, _ = self.k[asset]; i0, i1 = np.searchsorted(t, int(ws)), np.searchsorted(t, int(ts) - 60, side="right")
        if i1 <= i0: return False
        return bool((hi[i0:i1] >= strike).any() if direction == "↑" else (lo[i0:i1] <= strike).any())
    def above_avg(self, asset, date):
        c, m = self.dc[asset].get(date, np.nan), self.ma[asset].get(date, np.nan)
        return None if (c != c or m != m) else bool(c >= m)
    def rv(self, asset, date):
        v = self.rvs[asset].get(date, np.nan); return None if v != v else round(float(v), 1)


con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
ws = {(f, s, e, d, float(k)): max(midnight(e), cr or 0) for f, s, e, d, k, cr in con.execute("SELECT family, asset, event_date, direction, strike, created_ts FROM markets")}
FED = load_fed_days(); RULES = load_rules(); MOVES = load_min_moves(); DAYM = load_day_moves(); DAYM = (DAYM[0], a.day_moves_from or DAYM[1]); eng = Engine(Hist(), a.cap, 0.0, FED, RULES, MOVES, DAYM); got = []
for asset in PRE:
    b = pd.read_sql("SELECT ts, family, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json FROM books WHERE asset = ? ORDER BY ts", con, params=(asset,))
    b["best_bid"] = b.best_bid.astype(object).where(b.best_bid.notna(), None); b["best_ask"] = b.best_ask.astype(object).where(b.best_ask.notna(), None)
    for ts, g in b.groupby("ts", sort=True):
        rows = g.to_dict("records")
        for r in rows: r["window_start"] = ws.get((r["family"], asset, r["event_date"], r["direction"], float(r["strike"])), midnight(r["event_date"]))
        got += eng.candidates(asset, rows, int(ts))
G = pd.DataFrame(got)
G["market"] = [f"{d}{k:g}" for d, k in zip(G.direction, G.strike)]; G["entry"] = [datetime.fromtimestamp(t, NY).strftime("%m-%d %H:%M") for t in G.ts]
G = G.rename(columns={"event_date": "event", "cost": "usd"})[["cell", "event", "market", "entry", "usd", "vwap"]]
S = pd.read_pickle(os.path.join(a.data_dir, "c11_trades.pkl")); S = S[(S.strategy == ("v1m" if MOVES else "v1")) & S.code.isin(RULES)]; n_fed = int(((S.code == "sellUp") & S.event.isin(FED)).sum())
S = S[~((S.code == "sellUp") & S.event.isin(FED))][["cell", "event", "market", "entry", "usd", "vwap"]]      # the live book's one difference from the shadow's v1
m = G.merge(S, on=["cell", "event", "market"], how="outer", suffixes=("_engine", "_shadow"), indicator=True)
bad = m[(m._merge != "both") | (m.entry_engine != m.entry_shadow) | ((m.usd_engine - m.usd_shadow).abs() > 0.005) | ((m.vwap_engine - m.vwap_shadow).abs() > 0.0001)]
print(f"engine trades {len(G)} (${G.usd.sum():,.2f}); shadow {"v1 + moves" if MOVES else "v1"} trades {len(S)} (${S.usd.sum():,.2f}) after leaving out {n_fed} sell-upside trade(s) on Fed decision days; cap ${a.cap:g}; events {G.event.min()} .. {G.event.max()}")
if len(bad):
    print("DIFFERENCES:"); print(bad.to_string(index=False)); sys.exit(1)
print("PASS: the engine picks exactly the shadow review's v1 trades, less sell-upside on Fed decision days (same level, same minute, same dollars, same price)")
