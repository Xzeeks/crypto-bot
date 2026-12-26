#!/usr/bin/env python3
"""c59_updown_pull.py — pull Polymarket's hourly and 4-hour "Up or Down" markets for BTC and ETH: rules, results and every taker trade.

    python research/scripts/c59_updown_pull.py [--days 30] [--data-dir research/data]

Question behind it (2026-12-22): late in a window, when the price is well away from where the window opened, is the leading side sold
cheaply enough to be worth buying? Taker trades carry real prices to the second, which the chart feed does not.
Writes <data-dir>/updown.duckdb:
    markets(slug PK, asset, win_min, t0, t1, condition_id, up_token, down_token, outcome, volume, description, pulled_ts)   outcome: 1 = Up won
    fills(condition_id, ts, price, size, side, token, label, wallet, tx)
Prices for the study come from the Binance candles already stored. Read-only, public data. Resumable: a finished market is not pulled again.
Stops at once if the newest markets cannot be found. One progress line; anything unusual goes to c59_updown_pull.log.
"""
import argparse, json, os, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo
import duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c7_hit_pull import GAMMA, fetch_fills, get
NY = ZoneInfo("America/New_York"); FULL = {"btc": "bitcoin", "eth": "ethereum", "sol": "solana", "xrp": "xrp"}

def slugs(asset, win, t0):
    """The current slug first, then the older hourly forms (used while hourly markets still settled on Binance)."""
    s = [f"{asset}-updown-1d-{t0}" if win == 1440 else f"{asset}-updown-{win // 60}h-{t0}"]
    if win == 60:
        d = datetime.fromtimestamp(t0, NY); h = f"{d.hour % 12 or 12}{'am' if d.hour < 12 else 'pm'}"; b = f"{FULL[asset]}-up-or-down-{d.strftime('%B').lower()}-{d.day}"
        s += [f"{b}-{d.year}-{h}-et", f"{b}-{h}-et"]
    return s

def js(v): return json.loads(v) if isinstance(v, str) else (v or [])

def find(asset, win, t0):
    for s in slugs(asset, win, t0):
        ev = get(f"{GAMMA}/events", {"slug": s})
        if not ev or not ev[0].get("markets"): continue
        if abs(datetime.fromisoformat(ev[0]["endDate"].replace("Z", "+00:00")).timestamp() - (t0 + win * 60)) > 6 * 3600: continue       # an older year's market under the same slug
        m = ev[0]["markets"][0]; outs, tok, pr = js(m.get("outcomes")), js(m.get("clobTokenIds")), js(m.get("outcomePrices"))
        if "Up" not in outs or len(tok) < 2: continue
        u = outs.index("Up"); p = float(pr[u]) if pr else 0.5
        return dict(slug=s, cid=m["conditionId"], up=tok[u], down=tok[1 - u], outcome=1 if p > 0.99 else 0 if p < 0.01 else None, vol=float(m.get("volumeNum") or m.get("volume") or 0), desc=(m.get("description") or ev[0].get("description") or "")[:1500])
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=30); ap.add_argument("--windows", default="60,240", help="window lengths in minutes to pull (60, 240, 1440); the check-in uses 240 only"); ap.add_argument("--assets", default="btc,eth"); ap.add_argument("--out", default="updown.duckdb", help="keep other coins and daily windows OUT of updown.duckdb: c62 reads it"); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); wins = a.windows.split(",")
    con = duckdb.connect(os.path.join(a.data_dir, a.out)); log = open(os.path.join(a.data_dir, "c59_updown_pull.log"), "a")
    con.execute("CREATE TABLE IF NOT EXISTS markets(slug TEXT PRIMARY KEY, asset TEXT, win_min INTEGER, t0 BIGINT, t1 BIGINT, condition_id TEXT, up_token TEXT, down_token TEXT, outcome INTEGER, volume DOUBLE, description TEXT, pulled_ts BIGINT)")
    con.execute("CREATE TABLE IF NOT EXISTS fills(condition_id TEXT, ts BIGINT, price DOUBLE, size DOUBLE, side TEXT, token TEXT, label TEXT, wallet TEXT, tx TEXT)")
    done = {tuple(r) for r in con.execute("SELECT asset, win_min, t0 FROM markets WHERE outcome IS NOT NULL").fetchall()}
    now = int(time.time()); last = (now - 7200) // 3600 * 3600; todo = []
    for t1 in range(last, last - a.days * 86400, -3600):                       # newest first; only windows that ended at least two hours ago
        for asset in a.assets.split(","):
            if "60" in wins: todo.append((asset, 60, t1 - 3600))
            if "240" in wins and datetime.fromtimestamp(t1 - 4 * 3600, NY).hour % 4 == 0: todo.append((asset, 240, t1 - 4 * 3600))
            if "1440" in wins and datetime.fromtimestamp(t1 - 86400, NY).hour == 12: todo.append((asset, 1440, t1 - 86400))
    todo = [x for x in todo if x not in done]; T = time.time(); found = {60: 0, 240: 0, 1440: 0}; nf = miss = err = 0
    for i, (asset, win, t0) in enumerate(todo):
        if i == 24 and not done and not sum(found.values()): sys.exit("\nSTOPPED: none of the 24 newest markets was found (the slug format may have changed). Tell Claude.")
        if i % 5 == 0:
            print(f"\r\033[K[{i * 100 // len(todo):3d}%] {i} of {len(todo)} markets, {sum(found.values())} found, about {(time.time() - T) / max(i, 1) * (len(todo) - i) / 60:.0f} min left", end="", flush=True)
        try:
            m = find(asset, win, t0)
            if m is None: miss += 1; log.write(f"not found {asset} {win} {t0}\n"); continue
            fl = fetch_fills(m["cid"])
        except Exception as e: err += 1; log.write(f"failed {asset} {win} {t0}: {type(e).__name__} {str(e)[:160]}\n"); continue
        con.execute("BEGIN"); con.execute("DELETE FROM fills WHERE condition_id = ?", [m["cid"]])
        if fl: con.executemany("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?)", fl)
        con.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [m["slug"], asset, win, t0, t0 + win * 60, m["cid"], m["up"], m["down"], m["outcome"], m["vol"], m["desc"], now]); con.execute("COMMIT")
        found[win] += 1; nf += len(fl); time.sleep(0.05)
    log.close(); con.close()
    print(f"\r\033[K[100%] {found[60]} hourly, {found[240]} 4-hour and {found[1440]} daily markets, {nf:,} trades; {miss} not found, {err} failed; {(time.time() - T) / 60:.0f} min")

if __name__ == "__main__": main()
