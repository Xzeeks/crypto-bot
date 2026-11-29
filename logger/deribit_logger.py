#!/usr/bin/env python3
"""deribit_logger.py — logs Deribit BTC/ETH option quotes, so the Polymarket ladders can be compared with option-implied odds.

    python logger/deribit_logger.py --db /root/crypto-bot/data/deribit.sqlite --assets BTC,ETH --interval 300
    python logger/deribit_logger.py --probe            # one read-only look at the API: prints what comes back, writes nothing

Every tick, per asset, ONE public call (public/get_book_summary_by_currency, kind=option) returns every listed option. Kept:
options expiring within --max-days (default 3.2 days: the daily expiries that bracket today's and tomorrow's Polymarket ladders)
and with a strike within --band (default 20%) of the underlying. Deribit options expire at 08:00 UTC.

Tables
  options(ts, asset, instrument, expiry_ts, strike, cp, bid, ask, mark, mark_iv, underlying, oi, volume)   PK (ts, instrument)
      bid / ask / mark are in COIN (Deribit quotes inverse options in BTC or ETH); multiply by `underlying` for dollars.
      mark_iv is Deribit's mark implied volatility in % a year. `underlying` is the forward Deribit prices the expiry off.
  spot(ts, asset, index_price)        Deribit's index (btc_usd / eth_usd)
  dvol(ts, asset, dvol)               Deribit's 30-day implied-volatility index, latest value at the tick (best effort)
ts is the unix second at which the asset's fetch started. No API key is used; nothing is ever sent but public GETs.
"""
import argparse, json, sqlite3, sys, time
from datetime import datetime, timezone
import requests

API = "https://www.deribit.com/api/v2/public"
HIST = "https://history.deribit.com/api/v2/public"
S = requests.Session(); S.headers.update({"User-Agent": "crypto-bot-research/1.0"})


def get(base, method, params, timeout=20):
    r = S.get(f"{base}/{method}", params=params, timeout=timeout); r.raise_for_status()
    j = r.json()
    if "error" in j: raise RuntimeError(f"{method}: {j['error']}")
    return j["result"]


def parse_name(name):
    """'BTC-30NOV26-60000-C' -> (expiry unix ts at 08:00 UTC, strike, 'C' or 'P'). None if it is not a plain coin option."""
    p = name.split("-")
    if len(p) != 4 or p[3] not in ("C", "P"): return None
    try:
        d = datetime.strptime(p[1], "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
        return int(d.timestamp()), float(p[2].replace("d", ".")), p[3]
    except ValueError:
        return None


def init(db):
    con = sqlite3.connect(db, timeout=30)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS options(ts INTEGER, asset TEXT, instrument TEXT, expiry_ts INTEGER, strike REAL, cp TEXT,
        bid REAL, ask REAL, mark REAL, mark_iv REAL, underlying REAL, oi REAL, volume REAL, PRIMARY KEY(ts, instrument))""")
    con.execute("CREATE INDEX IF NOT EXISTS options_asset_ts ON options(asset, ts)")
    con.execute("CREATE TABLE IF NOT EXISTS spot(ts INTEGER, asset TEXT, index_price REAL, PRIMARY KEY(ts, asset))")
    con.execute("CREATE TABLE IF NOT EXISTS dvol(ts INTEGER, asset TEXT, dvol REAL, PRIMARY KEY(ts, asset))")
    con.commit(); return con


def snapshot(asset, max_days, band):
    """-> (ts, rows, index_price, dvol or None, counts)"""
    ts = int(time.time())
    res = get(API, "get_book_summary_by_currency", {"currency": asset, "kind": "option"})
    idx = None
    try: idx = float(get(API, "get_index_price", {"index_name": f"{asset.lower()}_usd"})["index_price"])
    except Exception as e: print(f"  {asset} index price failed: {e}", flush=True)
    rows, seen, kept_exp = [], 0, set()
    for o in res:
        pn = parse_name(o.get("instrument_name", ""))
        if pn is None: continue
        seen += 1
        exp, strike, cp = pn
        if exp <= ts or exp - ts > max_days * 86400: continue
        und = o.get("underlying_price") or idx
        if not und or abs(strike / und - 1) > band: continue
        kept_exp.add(exp)
        rows.append((ts, asset, o["instrument_name"], exp, strike, cp, o.get("bid_price"), o.get("ask_price"), o.get("mark_price"),
                     o.get("mark_iv"), und, o.get("open_interest"), o.get("volume")))
    dv = None
    try:
        d = get(API, "get_volatility_index_data", {"currency": asset, "start_timestamp": (ts - 7200) * 1000, "end_timestamp": ts * 1000, "resolution": "60"})
        if d.get("data"): dv = float(d["data"][-1][4])
    except Exception as e: print(f"  {asset} dvol failed: {e}", flush=True)
    return ts, rows, idx, dv, dict(listed=seen, kept=len(rows), expiries=sorted(kept_exp))


def write(con, asset, ts, rows, idx, dv):
    con.executemany("INSERT OR IGNORE INTO options VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    if idx is not None: con.execute("INSERT OR IGNORE INTO spot VALUES (?,?,?)", (ts, asset, idx))
    if dv is not None: con.execute("INSERT OR IGNORE INTO dvol VALUES (?,?,?)", (ts, asset, dv))
    con.commit()


def utc(ts): return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M")


def probe(assets, max_days, band):
    """Read-only look at what the API returns from this machine. Writes nothing."""
    for asset in assets:
        print(f"===== {asset}")
        try:
            res = get(API, "get_book_summary_by_currency", {"currency": asset, "kind": "option"})
            print(f"book summary: {len(res)} instruments; fields of the first one:")
            print("  " + json.dumps(res[0], sort_keys=True)[:900])
            ts, rows, idx, dv, c = snapshot(asset, max_days, band)
            print(f"index price {idx}   dvol {dv}   listed options {c['listed']}   kept {c['kept']}   expiries kept: {[utc(e) for e in c['expiries']]}")
            by = {}
            for r in rows: by.setdefault(r[3], []).append(r)
            for exp in sorted(by):
                g = sorted(by[exp], key=lambda r: (r[4], r[5])); quoted = sum(1 for r in g if r[6] and r[7])
                und = g[0][10]; atm = min(g, key=lambda r: abs(r[4] - und))
                print(f"  expiry {utc(exp)} UTC: {len(g)} options, {quoted} with both a bid and an ask, strikes {g[0][4]:g}..{g[-1][4]:g}, forward {und:,.2f}, "
                      f"nearest strike {atm[4]:g}{atm[5]} bid {atm[6]} ask {atm[7]} mark {atm[8]} mark_iv {atm[9]}")
        except Exception as e:
            print(f"LIVE API FAILED: {type(e).__name__}: {e}")
        now = int(time.time())
        try:
            d = get(API, "get_volatility_index_data", {"currency": asset, "start_timestamp": (now - 400 * 86400) * 1000, "end_timestamp": now * 1000, "resolution": "1D"})
            dd = d.get("data", [])
            print(f"dvol history (daily, asked for 400 days): {len(dd)} rows" + (f", {utc(dd[0][0] // 1000)} .. {utc(dd[-1][0] // 1000)}, last close {dd[-1][4]}" if dd else "")
                  + f", continuation: {d.get('continuation')}")
        except Exception as e:
            print(f"dvol history FAILED: {type(e).__name__}: {e}")
        for label, base in (("history host", HIST), ("main host", API)):
            try:
                t0 = now - 30 * 86400
                tr = get(base, "get_last_trades_by_currency_and_time", {"currency": asset, "kind": "option", "start_timestamp": t0 * 1000,
                                                                       "end_timestamp": (t0 + 3600) * 1000, "count": 50, "sorting": "asc"})
                tt = tr.get("trades", [])
                print(f"old option trades, {label} (1 hour, 30 days ago): {len(tt)} trades, has_more {tr.get('has_more')}")
                if tt: print("  first: " + json.dumps(tt[0], sort_keys=True)[:500])
            except Exception as e:
                print(f"old option trades, {label} FAILED: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/deribit.sqlite"); ap.add_argument("--assets", default="BTC,ETH")
    ap.add_argument("--interval", type=int, default=300); ap.add_argument("--max-days", type=float, default=3.2)
    ap.add_argument("--band", type=float, default=0.20, help="keep strikes within this fraction of the underlying")
    ap.add_argument("--probe", action="store_true", help="print what the API returns and exit; writes nothing")
    ap.add_argument("--once", action="store_true", help="write one tick and exit")
    a = ap.parse_args()
    assets = [x.strip().upper() for x in a.assets.split(",") if x.strip()]
    assert parse_name("BTC-1DEC26-60000-C") == (int(datetime(2026, 12, 1, 8, tzinfo=timezone.utc).timestamp()), 60000.0, "C")
    assert parse_name("ETH-30NOV26-1800-P")[1:] == (1800.0, "P") and parse_name("BTC-PERPETUAL") is None
    if a.probe: probe(assets, a.max_days, a.band); return
    con = init(a.db)
    print(f"deribit logger: {assets}, every {a.interval}s, expiries within {a.max_days} days, strikes within {a.band:.0%} -> {a.db}", flush=True)
    while True:
        t0 = time.time()
        for asset in assets:
            try:
                ts, rows, idx, dv, c = snapshot(asset, a.max_days, a.band)
                write(con, asset, ts, rows, idx, dv)
                print(f"{utc(ts)} {asset} index {idx} dvol {dv} kept {c['kept']} of {c['listed']} options, {len(c['expiries'])} expiries", flush=True)
            except Exception as e:
                print(f"{utc(int(time.time()))} {asset} tick failed: {type(e).__name__}: {e}", flush=True)
        if a.once: return
        time.sleep(max(5.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
