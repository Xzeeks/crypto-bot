#!/usr/bin/env python3
"""c88_alts_history_pull.py — older history for testing the 4-hour price rule on Solana and XRP, and on daily windows (asked 2027-01-02). Public data, read-only.
    python research/scripts/c88_alts_history_pull.py [--since 2026-06-01] [--data-dir research/data]
1. SOL and XRP 1-minute Binance candles from 40 days before --since (the rule's volatility yardstick is 30 days long) -> alts_candles.duckdb (table klines, with asset)
2. SOL and XRP 4-hour windows, then daily windows of BTC, ETH, SOL and XRP, through c59 -> updown_alts_history.duckdb (what updown_more.duckdb holds is copied, not pulled again)
Files of their own: the check-in studies must not see these older days. Stop it at any time and run it again to carry on. One progress line."""
import argparse, os, subprocess, sys, time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c7_hit_pull import fetch_klines
NY = ZoneInfo("America/New_York"); HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--since", default="2026-06-01"); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); T = time.time(); since = date.fromisoformat(a.since); mid = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())
con = duckdb.connect(os.path.join(a.data_dir, "alts_candles.duckdb")); con.execute("CREATE TABLE IF NOT EXISTS klines(asset TEXT, open_ts BIGINT, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, PRIMARY KEY(asset, open_ts))")
for s in ("sol", "xrp"):
    o = duckdb.connect(os.path.join(a.data_dir, f"{s}_hit.duckdb"), read_only=True); end = o.execute("SELECT min(open_ts) FROM klines").fetchone()[0]; o.close(); t = mid(since - timedelta(days=40)); n = con.execute("SELECT max(open_ts) FROM klines WHERE asset = ?", [s]).fetchone()[0]; t = max(t, (n or 0) + 60)
    while t < end:
        e = min(t + 5 * 86400, end); k = fetch_klines(s.upper() + "USDT", t, e); k = [(s, *x[:6]) for x in k if t <= x[0] < e]
        if k: df = pd.DataFrame(k, columns="asset open_ts open high low close volume".split()); con.execute("INSERT OR REPLACE INTO klines SELECT * FROM df")
        print(f"\r\033[K[1 of 3] {s.upper()} candles: up to {datetime.fromtimestamp(e, NY):%Y-%m-%d}", end="", flush=True); t = e
print("\r\033[Kcandles: " + ", ".join(f"{s.upper()} {n:,} minutes from {datetime.fromtimestamp(t0, NY):%Y-%m-%d}" for s, n, t0 in con.execute("SELECT asset, count(*), min(open_ts) FROM klines GROUP BY 1 ORDER BY 1").fetchall())); con.close()
db = os.path.join(a.data_dir, "updown_alts_history.duckdb")
if not os.path.exists(db):
    con = duckdb.connect(db); con.execute("CREATE TABLE markets(slug TEXT PRIMARY KEY, asset TEXT, win_min INTEGER, t0 BIGINT, t1 BIGINT, condition_id TEXT, up_token TEXT, down_token TEXT, outcome INTEGER, volume DOUBLE, description TEXT, pulled_ts BIGINT)"); con.execute("CREATE TABLE fills(condition_id TEXT, ts BIGINT, price DOUBLE, size DOUBLE, side TEXT, token TEXT, label TEXT, wallet TEXT, tx TEXT)")
    con.execute(f"ATTACH '{os.path.join(a.data_dir, 'updown_more.duckdb')}' AS o (READ_ONLY)"); con.execute("BEGIN"); con.execute("INSERT INTO markets SELECT * FROM o.markets WHERE outcome IS NOT NULL AND win_min IN (240, 1440)"); con.execute("INSERT INTO fills SELECT f.* FROM o.fills f WHERE f.condition_id IN (SELECT condition_id FROM markets)"); con.execute("COMMIT"); con.close()
days = (datetime.now(NY).date() - since).days + 1; bad = 0
for i, (w, c) in enumerate((("240", "sol,xrp"), ("1440", "btc,eth,sol,xrp")), 2):
    print(f"[{i} of 3] {'4-hour' if w == '240' else 'daily'} windows of {c.upper()}"); bad += subprocess.run([sys.executable, os.path.join(HERE, "c59_updown_pull.py"), "--days", str(days), "--windows", w, "--assets", c, "--out", os.path.basename(db), "--data-dir", a.data_dir]).returncode != 0; print()
con = duckdb.connect(db, read_only=True); print("held: " + "; ".join(f"{s.upper()} {w // 60}h {n} from {datetime.fromtimestamp(t, NY):%Y-%m-%d}" for s, w, n, t in con.execute("SELECT asset, win_min, count(*), min(t0) FROM markets WHERE outcome IS NOT NULL GROUP BY 1, 2 ORDER BY 2, 1").fetchall())); con.close()
print(f"ALTS HISTORY {'DONE' if not bad else 'INCOMPLETE - run the same command again'} in {(time.time() - T) / 60:.0f} min")
