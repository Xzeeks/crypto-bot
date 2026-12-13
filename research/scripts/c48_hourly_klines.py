#!/usr/bin/env python3
"""c48_hourly_klines.py — long hourly price history from Binance for assets that have no 1-minute census file (SOL, XRP, DOGE).

    python research/scripts/c48_hourly_klines.py --symbol SOLUSDT --out research/data/sol_hourly.duckdb [--start 2020-01-01]

Stores 1-hour candles in table klines(open_ts PK, open, high, low, close, volume). c47_period_rule.py uses them for its long-run odds
(daily highs and lows by New York day), which do not need minutes. Rerun to top up: it continues from the last stored hour.
"""
import argparse, time
from datetime import datetime, timezone
import duckdb, requests
ap = argparse.ArgumentParser(); ap.add_argument("--symbol", required=True); ap.add_argument("--out", required=True); ap.add_argument("--start", default="2020-01-01"); a = ap.parse_args()
BINANCE = "https://data-api.binance.vision/api/v3/klines"; S = requests.Session(); con = duckdb.connect(a.out)
con.execute("CREATE TABLE IF NOT EXISTS klines(open_ts BIGINT PRIMARY KEY, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
last = con.execute("SELECT max(open_ts) FROM klines").fetchone()[0]; cur = (last + 3600 if last else int(datetime.fromisoformat(a.start).replace(tzinfo=timezone.utc).timestamp())) * 1000; end = (int(time.time()) // 3600 - 1) * 3600 * 1000; n = 0
while cur <= end:
    for i in range(5):
        try:
            r = S.get(BINANCE, params={"symbol": a.symbol, "interval": "1h", "startTime": cur, "endTime": end, "limit": 1000}, timeout=30); r.raise_for_status(); b = r.json(); break
        except Exception:
            if i == 4: raise
            time.sleep(1 + 2 * i)
    if not b: break
    con.executemany("INSERT OR REPLACE INTO klines VALUES (?,?,?,?,?,?)", [(k[0] // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])) for k in b]); n += len(b); cur = b[-1][0] + 3_600_000
    if len(b) < 1000: break
    time.sleep(0.1)
c, k0, k1 = con.execute("SELECT count(*), min(open_ts), max(open_ts) FROM klines").fetchone()
print(f"{a.symbol}: +{n:,} hourly candles; stored {c:,} from {datetime.fromtimestamp(k0, timezone.utc):%Y-%m-%d} to {datetime.fromtimestamp(k1, timezone.utc):%Y-%m-%d %H:%M} UTC")
