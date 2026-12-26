#!/usr/bin/env python3
"""updown_logger.py — record the order books of Polymarket's 4-hour "Up or Down" markets (BTC, ETH) plus Binance spot, every minute.

Runs on the droplet as crypto-updown-logger. Public data only, places no orders, writes only its own database. The rule it serves lives in
research/scripts/c62_updown_paper.py; what is missing without this logger is how much is really on offer.

    python logger/updown_logger.py --db /root/crypto-bot/data/books_updown.sqlite --interval 60

Windows start at 0, 4, 8, 12, 16 and 20 o'clock New York; slug <btc|eth>-updown-4h-<start, unix seconds>. The UP token's book is stored; buying Down
at price p is the same as selling Up at 1 - p, so its offers are the Up bids.
A second copy (crypto-updown-more-logger, 2026-12-26) logs other series into ITS OWN database: --series "4h:sol,xrp 1d:btc,eth,sol,xrp" --max-left 150.
Never point it at books_updown.sqlite: trader/updown_trader.py reads that file, and a daily window that starts at noon would be mistaken for the noon 4-hour one.
Daily windows (1d) run from noon to noon New York; slug <coin>-updown-1d-<start>.
Tables: markets(family, asset, t0, t1, condition_id, up_token, down_token, first_seen)   family: 'updown4h' or 'updown1d'
        books(ts, family, asset, t0, t1, condition_id, spot, best_bid, best_bid_sz, best_ask, best_ask_sz, bids_json, asks_json)
        spot(ts, asset, price)
"""
import argparse, json, logging, sqlite3, time
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
GAMMA = "https://gamma-api.polymarket.com"; CLOB = "https://clob.polymarket.com"; BINANCE = "https://data-api.binance.vision/api/v3/ticker/price"
NY = ZoneInfo("America/New_York"); SYMBOL = {"btc": "BTCUSDT", "eth": "ETHUSDT", "sol": "SOLUSDT", "xrp": "XRPUSDT"}; FAM = {"4h": "updown4h", "1d": "updown1d"}; log = logging.getLogger("updown_logger")
S = requests.Session(); S.headers["User-Agent"] = "crypto-bot-updown-logger/0.1"

def get(url, params=None, timeout=15):
    r = S.get(url, params=params, timeout=timeout); r.raise_for_status(); return r.json()
def js(v): return json.loads(v) if isinstance(v, str) else (v or [])
def window_start(now, kind="4h"):
    """The start of the New York window that holds `now` (walks back whole hours, so clock-change days come out right)."""
    t = int(now) // 3600 * 3600; ok = (lambda h: h % 4 == 0) if kind == "4h" else (lambda h: h == 12)
    while not ok(datetime.fromtimestamp(t, NY).hour): t -= 3600
    return t
def init(db):
    con = sqlite3.connect(db, timeout=30); con.execute("PRAGMA journal_mode=WAL")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS markets(family TEXT, asset TEXT, t0 INTEGER, t1 INTEGER, condition_id TEXT, up_token TEXT, down_token TEXT, first_seen INTEGER, PRIMARY KEY(family, asset, t0));
    CREATE TABLE IF NOT EXISTS spot(ts INTEGER, asset TEXT, price REAL, PRIMARY KEY(ts, asset));
    CREATE TABLE IF NOT EXISTS books(ts INTEGER, family TEXT, asset TEXT, t0 INTEGER, t1 INTEGER, condition_id TEXT, spot REAL, best_bid REAL, best_bid_sz REAL, best_ask REAL, best_ask_sz REAL, bids_json TEXT, asks_json TEXT, PRIMARY KEY(ts, family, asset));""")
    con.commit(); return con
def market(con, asset, t0, now, kind="4h"):
    fam = FAM[kind]; span = 14400 if kind == "4h" else 86400; r = con.execute("SELECT t1, condition_id, up_token FROM markets WHERE family=? AND asset=? AND t0=?", (fam, asset, t0)).fetchone()
    if r: return r
    ev = get(f"{GAMMA}/events", {"slug": f"{asset}-updown-{kind}-{t0}"})
    if not ev or not ev[0].get("markets"): return None
    m = ev[0]["markets"][0]; outs, tok = js(m.get("outcomes")), js(m.get("clobTokenIds"))
    if "Up" not in outs or len(tok) != 2: return None
    u = outs.index("Up"); t1 = int(datetime.fromisoformat(ev[0]["endDate"].replace("Z", "+00:00")).timestamp())
    if not span - 3600 <= t1 - t0 <= span + 3600: log.warning("%s %s %s: end %s does not fit the window, using start + its length", asset, kind, t0, t1); t1 = t0 + span
    con.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?)", (fam, asset, t0, t1, m["conditionId"], tok[u], tok[1 - u], int(now))); con.commit(); return t1, m["conditionId"], tok[u]
def tick(con, levels=25, series=(("4h", "btc"), ("4h", "eth")), max_left=None):
    n = 0
    for kind, asset in series:
        now = int(time.time())
        try:
            t0 = window_start(now, kind)
            if max_left and (t0 + (14400 if kind == "4h" else 86400) - now) / 60 > max_left + 65: continue        # 65: a clock-change day is an hour longer or shorter
            mk = market(con, asset, t0, now, kind)
            if not mk: log.warning("%s: no market for the window starting %s", asset, datetime.fromtimestamp(t0, NY).strftime("%m-%d %H:%M")); continue
            if now >= mk[0] or (max_left and (mk[0] - now) / 60 > max_left): continue
            try: spot = float(get(BINANCE, {"symbol": SYMBOL[asset]}, 10)["price"])
            except Exception as e: log.warning("spot %s: %s", asset, e); spot = None
            b = get(f"{CLOB}/book", {"token_id": mk[2]}); bids = sorted(((float(x["price"]), float(x["size"])) for x in b.get("bids", [])), reverse=True)[:levels]; asks = sorted((float(x["price"]), float(x["size"])) for x in b.get("asks", []))[:levels]
        except Exception as e: log.warning("%s: %s", asset, e); continue
        if spot is not None: con.execute("INSERT OR REPLACE INTO spot VALUES (?,?,?)", (now, asset, spot))
        bb, ba = bids[0] if bids else (None, None), asks[0] if asks else (None, None)
        con.execute("INSERT OR REPLACE INTO books VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (now, FAM[kind], asset, t0, mk[0], mk[1], spot, *bb, *ba, json.dumps(bids), json.dumps(asks))); n += 1
        log.info("%s %s spot=%s min_left=%.0f bid=%s ask=%s books=1", asset, kind, spot, (mk[0] - now) / 60, bb[0], ba[0])
    con.commit(); return n
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--db", required=True); ap.add_argument("--interval", type=int, default=60); ap.add_argument("--series", default="4h:btc,eth"); ap.add_argument("--max-left", type=float, default=None, help="log only the last N minutes of each window"); ap.add_argument("--once", action="store_true"); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); con = init(a.db); series = [(p.split(":")[0], c) for p in a.series.split() for c in p.split(":")[1].split(",")]; log.info("updown_logger v2: interval=%ds series=%s", a.interval, series)
    while True:
        t = time.time()
        try: tick(con, series=series, max_left=a.max_left)
        except Exception as e: log.exception("tick failed: %s", e)
        if a.once: break
        time.sleep(max(1.0, a.interval - (time.time() - t)))
if __name__ == "__main__": main()
