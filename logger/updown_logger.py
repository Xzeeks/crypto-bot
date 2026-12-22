#!/usr/bin/env python3
"""updown_logger.py — record the order books of Polymarket's 4-hour "Up or Down" markets (BTC, ETH) plus Binance spot, every minute.

Runs on the droplet as crypto-updown-logger. Public data only, places no orders, writes only its own database. The rule it serves lives in
research/scripts/c62_updown_paper.py; what is missing without this logger is how much is really on offer.

    python logger/updown_logger.py --db /root/crypto-bot/data/books_updown.sqlite --interval 60

Windows start at 0, 4, 8, 12, 16 and 20 o'clock New York; slug <btc|eth>-updown-4h-<start, unix seconds>. The UP token's book is stored; buying Down
at price p is the same as selling Up at 1 - p, so its offers are the Up bids.
Tables: markets(family, asset, t0, t1, condition_id, up_token, down_token, first_seen)   family is always 'updown4h'
        books(ts, family, asset, t0, t1, condition_id, spot, best_bid, best_bid_sz, best_ask, best_ask_sz, bids_json, asks_json)
        spot(ts, asset, price)
"""
import argparse, json, logging, sqlite3, time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
GAMMA = "https://gamma-api.polymarket.com"; CLOB = "https://clob.polymarket.com"; BINANCE = "https://data-api.binance.vision/api/v3/ticker/price"
NY = ZoneInfo("America/New_York"); SYMBOL = {"btc": "BTCUSDT", "eth": "ETHUSDT"}; FAMILY = "updown4h"; log = logging.getLogger("updown_logger")
S = requests.Session(); S.headers["User-Agent"] = "crypto-bot-updown-logger/0.1"

def get(url, params=None, timeout=15):
    r = S.get(url, params=params, timeout=timeout); r.raise_for_status(); return r.json()
def js(v): return json.loads(v) if isinstance(v, str) else (v or [])
def window_start(now):
    """The start of the 4-hour New York window that holds `now` (walks back whole hours, so clock-change days come out right)."""
    t = int(now) // 3600 * 3600
    while datetime.fromtimestamp(t, NY).hour % 4: t -= 3600
    return t
def init(db):
    con = sqlite3.connect(db, timeout=30); con.execute("PRAGMA journal_mode=WAL")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS markets(family TEXT, asset TEXT, t0 INTEGER, t1 INTEGER, condition_id TEXT, up_token TEXT, down_token TEXT, first_seen INTEGER, PRIMARY KEY(asset, t0));
    CREATE TABLE IF NOT EXISTS spot(ts INTEGER, asset TEXT, price REAL, PRIMARY KEY(ts, asset));
    CREATE TABLE IF NOT EXISTS books(ts INTEGER, family TEXT, asset TEXT, t0 INTEGER, t1 INTEGER, condition_id TEXT, spot REAL, best_bid REAL, best_bid_sz REAL, best_ask REAL, best_ask_sz REAL, bids_json TEXT, asks_json TEXT, PRIMARY KEY(ts, asset));""")
    con.commit(); return con
def market(con, asset, t0, now):
    r = con.execute("SELECT t1, condition_id, up_token FROM markets WHERE asset=? AND t0=?", (asset, t0)).fetchone()
    if r: return r
    ev = get(f"{GAMMA}/events", {"slug": f"{asset}-updown-4h-{t0}"})
    if not ev or not ev[0].get("markets"): return None
    m = ev[0]["markets"][0]; outs, tok = js(m.get("outcomes")), js(m.get("clobTokenIds"))
    if "Up" not in outs or len(tok) != 2: return None
    u = outs.index("Up"); t1 = int(datetime.fromisoformat(ev[0]["endDate"].replace("Z", "+00:00")).timestamp())
    if not 3 * 3600 <= t1 - t0 <= 5 * 3600: log.warning("%s %s: end %s does not fit a 4-hour window, using start + 4h", asset, t0, t1); t1 = t0 + 14400
    con.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?)", (FAMILY, asset, t0, t1, m["conditionId"], tok[u], tok[1 - u], int(now))); con.commit(); return t1, m["conditionId"], tok[u]
def tick(con, levels=25):
    n = 0
    for asset in SYMBOL:
        now = int(time.time())
        try:
            t0 = window_start(now); mk = market(con, asset, t0, now)
            if not mk: log.warning("%s: no market for the window starting %s", asset, datetime.fromtimestamp(t0, NY).strftime("%m-%d %H:%M")); continue
            if now >= mk[0]: continue
            try: spot = float(get(BINANCE, {"symbol": SYMBOL[asset]}, 10)["price"])
            except Exception as e: log.warning("spot %s: %s", asset, e); spot = None
            b = get(f"{CLOB}/book", {"token_id": mk[2]}); bids = sorted(((float(x["price"]), float(x["size"])) for x in b.get("bids", [])), reverse=True)[:levels]; asks = sorted((float(x["price"]), float(x["size"])) for x in b.get("asks", []))[:levels]
        except Exception as e: log.warning("%s: %s", asset, e); continue
        if spot is not None: con.execute("INSERT OR REPLACE INTO spot VALUES (?,?,?)", (now, asset, spot))
        bb, ba = bids[0] if bids else (None, None), asks[0] if asks else (None, None)
        con.execute("INSERT OR REPLACE INTO books VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (now, FAMILY, asset, t0, mk[0], mk[1], spot, *bb, *ba, json.dumps(bids), json.dumps(asks))); n += 1
        log.info("%s spot=%s min_left=%.0f bid=%s ask=%s books=1", asset, spot, (mk[0] - now) / 60, bb[0], ba[0])
    con.commit(); return n
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--db", required=True); ap.add_argument("--interval", type=int, default=60); ap.add_argument("--once", action="store_true"); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); con = init(a.db); log.info("updown_logger v1: interval=%ds", a.interval)
    while True:
        t = time.time()
        try: tick(con)
        except Exception as e: log.exception("tick failed: %s", e)
        if a.once: break
        time.sleep(max(1.0, a.interval - (time.time() - t)))
if __name__ == "__main__": main()
