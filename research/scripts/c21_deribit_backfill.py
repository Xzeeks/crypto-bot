#!/usr/bin/env python3
"""c21_deribit_backfill.py — backfill of Deribit short-dated option TRADES (with their implied volatility) and the DVOL index.

    python research/scripts/c21_deribit_backfill.py --asset BTC [--start 2026-05-20] [--out research/data/deribit_btc.duckdb]
    python research/scripts/c21_deribit_backfill.py --asset ETH

Why: every Deribit option trade carries the implied volatility it was done at and the index price at that moment. Trades in the
options that expire within a few days give an option-market view of the same risk the Polymarket daily ladders price, for the
whole period the Polymarket fills cover — no waiting for the live logger (logger/deribit_logger.py) to build history.

Source: public/get_last_trades_by_currency_and_time on history.deribit.com (older trades) and www.deribit.com (the most recent
days), no API key. All option trades of the currency are paged in time order; only trades in options with at most --max-days
(default 3.5) left to expiry are kept. Resumable: rerun the same command to continue or to extend to today.

Tables
  trades(trade_id PK, ts, instrument, expiry_ts, strike, cp, price, iv, index_price, mark_price, amount, direction)
      ts / expiry_ts in unix seconds (expiry is 08:00 UTC). price and mark_price are in coin. iv in % a year.
  dvol(ts PK, open, high, low, close)      Deribit's 30-day implied-volatility index, hourly, from --dvol-start (default 2021-03-01)
  progress(key PK, value)                  where the trade paging has got to
"""
import argparse, sys, time
from datetime import datetime, timezone
import duckdb, pandas as pd, requests

HOSTS = {"history": "https://history.deribit.com/api/v2/public", "main": "https://www.deribit.com/api/v2/public"}
COLS = ["trade_id", "ts", "instrument", "expiry_ts", "strike", "cp", "price", "iv", "index_price", "mark_price", "amount", "direction"]
S = requests.Session(); S.headers.update({"User-Agent": "crypto-bot-research/1.0"})


def get(host, method, params, tries=6):
    for k in range(tries):
        try:
            r = S.get(f"{HOSTS[host]}/{method}", params=params, timeout=30)
            if r.status_code == 429 or r.status_code >= 500: raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status(); j = r.json()
            if "error" in j: raise RuntimeError(str(j["error"]))
            return j["result"]
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(1.5 * (k + 1))


def parse_name(name):
    p = name.split("-")
    if len(p) != 4 or p[3] not in ("C", "P"): return None
    try:
        d = datetime.strptime(p[1], "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
        return int(d.timestamp()), float(p[2].replace("d", ".")), p[3]
    except ValueError:
        return None


def day(s): return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
def utc(ts): return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M")


def init(path):
    con = duckdb.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS trades(trade_id VARCHAR PRIMARY KEY, ts BIGINT, instrument VARCHAR, expiry_ts BIGINT, strike DOUBLE, cp VARCHAR,
                   price DOUBLE, iv DOUBLE, index_price DOUBLE, mark_price DOUBLE, amount DOUBLE, direction VARCHAR)""")
    con.execute("CREATE TABLE IF NOT EXISTS dvol(ts BIGINT PRIMARY KEY, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE)")
    con.execute("CREATE TABLE IF NOT EXISTS progress(key VARCHAR PRIMARY KEY, value BIGINT)")
    return con


def page(host, asset, t_ms, end_ms, count):
    r = get(host, "get_last_trades_by_currency_and_time", {"currency": asset, "kind": "option", "start_timestamp": t_ms, "end_timestamp": end_ms,
                                                           "count": count, "sorting": "asc"})
    return r.get("trades", []), bool(r.get("has_more"))


def pull_trades(con, asset, start, end, max_days, count, pause):
    row = con.execute("SELECT value FROM progress WHERE key = 'next_ms'").fetchone()
    t_ms = max(start * 1000, row[0]) if row else start * 1000
    end_ms = end * 1000; seen = kept = calls = 0; t_start = time.time(); last_print = 0
    print(f"{asset}: option trades from {utc(t_ms // 1000)} to {utc(end)} UTC, keeping options with <= {max_days} days to expiry", flush=True)
    while t_ms < end_ms:
        win_end = min(t_ms + 86400_000, end_ms)
        trades, more = page("history", asset, t_ms, win_end, count); calls += 1
        if not trades and (end_ms - t_ms) < 10 * 86400_000:            # the history host can lag; the main host holds the latest days
            trades, more = page("main", asset, t_ms, win_end, count); calls += 1
        rows = []
        for tr in trades:
            pn = parse_name(tr.get("instrument_name", "")); ts = tr["timestamp"] // 1000
            if pn is None: continue
            exp, strike, cp = pn
            if exp <= ts or exp - ts > max_days * 86400: continue
            rows.append((str(tr["trade_id"]), ts, tr["instrument_name"], exp, strike, cp, tr.get("price"), tr.get("iv"), tr.get("index_price"),
                         tr.get("mark_price"), tr.get("amount"), tr.get("direction")))
        if rows:
            df = pd.DataFrame(rows, columns=COLS)
            con.execute("INSERT OR IGNORE INTO trades SELECT * FROM df")
        seen += len(trades); kept += len(rows)
        if trades and more:
            last = trades[-1]["timestamp"]
            t_ms = last if last > t_ms else last + 1          # inclusive restart: trades sharing the last millisecond are not skipped (PK dedupes)
            if len({x["timestamp"] for x in trades}) == 1: t_ms = last + 1
        else:
            t_ms = win_end
        con.execute("INSERT OR REPLACE INTO progress VALUES ('next_ms', ?)", [t_ms])
        if time.time() - last_print > 15:
            last_print = time.time()
            print(f"  at {utc(t_ms // 1000)}  calls {calls:,}  trades seen {seen:,}  kept {kept:,}  ({time.time() - t_start:.0f}s)", flush=True)
        time.sleep(pause)
    print(f"{asset}: done — {calls:,} calls, {seen:,} trades seen, {kept:,} kept", flush=True)


def pull_dvol(con, asset, start, end):
    got = 0; end_ms = end * 1000; start_ms = start * 1000
    last = con.execute("SELECT MAX(ts) FROM dvol").fetchone()[0]
    if last: start_ms = max(start_ms, (last - 3600) * 1000)
    for _ in range(400):
        r = get("main", "get_volatility_index_data", {"currency": asset, "start_timestamp": start_ms, "end_timestamp": end_ms, "resolution": "3600"})
        d = r.get("data", [])
        if d:
            con.executemany("INSERT OR REPLACE INTO dvol VALUES (?,?,?,?,?)", [(x[0] // 1000, x[1], x[2], x[3], x[4]) for x in d]); got += len(d)
        cont = r.get("continuation")
        if not cont or not d or cont <= start_ms: break
        end_ms = cont; time.sleep(0.15)
    n, a_, b_ = con.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM dvol").fetchone()
    print(f"{asset}: dvol hourly rows fetched {got:,}; stored {n:,}" + (f" ({utc(a_)} .. {utc(b_)})" if n else ""), flush=True)


def report(con, asset):
    print(f"\n=== {asset}: what was stored ===")
    n, a_, b_ = con.execute("SELECT COUNT(*), MIN(ts), MAX(ts) FROM trades").fetchone()
    if not n: print("no trades stored"); return
    print(f"trades {n:,}   {utc(a_)} .. {utc(b_)} UTC")
    print("\nby month — trades, and how many of them were in options with under 1 day / 1-2 days / 2+ days to expiry:")
    print(con.execute("""SELECT strftime(to_timestamp(ts), '%Y-%m') AS month, COUNT(*) AS trades,
                                SUM(CASE WHEN expiry_ts - ts < 86400 THEN 1 ELSE 0 END) AS under_1d,
                                SUM(CASE WHEN expiry_ts - ts >= 86400 AND expiry_ts - ts < 172800 THEN 1 ELSE 0 END) AS d1_to_2,
                                SUM(CASE WHEN expiry_ts - ts >= 172800 THEN 1 ELSE 0 END) AS d2_plus,
                                ROUND(MEDIAN(iv), 1) AS median_iv
                         FROM trades GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
    print("\ncoverage — per hour, trades in options expiring within 2 days (the ones that bracket a Polymarket ladder):")
    print(con.execute("""WITH h AS (SELECT ts // 3600 AS hr, COUNT(*) AS n, COUNT(DISTINCT strike) AS strikes FROM trades WHERE expiry_ts - ts < 172800 GROUP BY 1),
                              span AS (SELECT (MAX(ts) - MIN(ts)) // 3600 + 1 AS hours FROM trades)
                         SELECT (SELECT hours FROM span) AS hours_in_span, COUNT(*) AS hours_with_trades, ROUND(MEDIAN(n)) AS median_trades_per_hour,
                                ROUND(QUANTILE_CONT(n, 0.1)) AS p10_trades, ROUND(MEDIAN(strikes)) AS median_strikes_per_hour,
                                SUM(CASE WHEN n >= 10 THEN 1 ELSE 0 END) AS hours_with_10_plus
                         FROM h""").df().to_string(index=False))
    print("\nhow far from the money the short-dated trades are (strike vs index, % bands) — share of trades:")
    print(con.execute("""SELECT CASE WHEN ABS(strike / index_price - 1) < 0.02 THEN 'a. within 2%' WHEN ABS(strike / index_price - 1) < 0.04 THEN 'b. 2-4%'
                                     WHEN ABS(strike / index_price - 1) < 0.06 THEN 'c. 4-6%' WHEN ABS(strike / index_price - 1) < 0.08 THEN 'd. 6-8%' ELSE 'e. 8%+' END AS distance,
                                COUNT(*) AS trades, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct, ROUND(MEDIAN(iv), 1) AS median_iv
                         FROM trades WHERE expiry_ts - ts < 172800 GROUP BY 1 ORDER BY 1""").df().to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, choices=["BTC", "ETH"]); ap.add_argument("--out", default=None)
    ap.add_argument("--start", default="2026-05-20", help="first UTC day of trades (the Polymarket close ladder starts 2026-05-22)")
    ap.add_argument("--end", default=None, help="last UTC day (default: now)")
    ap.add_argument("--max-days", type=float, default=3.5); ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--pause", type=float, default=0.12, help="seconds between calls")
    ap.add_argument("--dvol-start", default="2021-03-01"); ap.add_argument("--skip-trades", action="store_true"); ap.add_argument("--skip-dvol", action="store_true")
    a = ap.parse_args()
    out = a.out or f"research/data/deribit_{a.asset.lower()}.duckdb"
    end = day(a.end) + 86400 if a.end else int(time.time())
    con = init(out)
    try:
        get("main", "get_time", {})
    except Exception as e:
        sys.exit(f"cannot reach Deribit from this machine ({type(e).__name__}: {e}). The droplet can; say so and the pull can be run there instead.")
    if not a.skip_dvol:
        try: pull_dvol(con, a.asset, day(a.dvol_start), end)
        except Exception as e: print(f"dvol pull failed (continuing): {type(e).__name__}: {e}", flush=True)
    if not a.skip_trades: pull_trades(con, a.asset, day(a.start), end, a.max_days, a.count, a.pause)
    report(con, a.asset); con.close()


if __name__ == "__main__":
    main()
