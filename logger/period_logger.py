#!/usr/bin/env python3
"""period_logger.py — order-book logger for Polymarket's WEEKLY and MONTHLY touch ladders (BTC, ETH; SOL and XRP added 2026-12-13 for c49).

    python logger/period_logger.py --db /root/crypto-bot/data/books_period.sqlite --assets ethereum,bitcoin --interval 300
    python logger/period_logger.py --db /tmp/x.sqlite --once        # one refresh + one tick, then exit

A separate, slower companion to book_logger.py (which logs the DAILY ladders every minute and is not touched by this).
Every --interval seconds: the full Yes book (--levels per side) of every live barrier of every OPEN weekly / monthly
"What price will <asset> hit ..." event, plus the Binance spot price. The list of open events and their barriers is refreshed
every 30 minutes: Polymarket's series "<asset>-hit-price-<weekly|monthly>" is asked for its events, and the slugs for the
current and next week / month are tried directly as well. Year-long events in the monthly series are skipped (--max-days).

Tables (SQLite, WAL)
  markets(condition_id PK, family, asset, event_slug, direction, strike, yes_token, no_token, window_end, created_ts,
          first_seen, last_seen, gone_ts)                     family = hit_weekly | hit_monthly
  books(ts, condition_id, family, asset, event_slug, direction, strike, window_end, spot, best_bid, best_bid_sz, best_ask,
        best_ask_sz, bids_json, asks_json)                    PK (ts, condition_id);  Yes-token book, as book_logger
The key is the market (condition_id), not the level: within one month the same level is often listed again after it has been
touched, as a new market with its own start, so one event can hold several markets at the same level (one live at a time).
  spot(ts, asset, price)
A barrier that is touched resolves at once and its book disappears (HTTP 404): gone_ts = time of the first of two consecutive
404s. If every book of an asset is 404 in one tick it is treated as an exchange problem and nothing is marked.
"""
import argparse, json, logging, re, sqlite3, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests

GAMMA = "https://gamma-api.polymarket.com"; CLOB = "https://clob.polymarket.com"
BINANCE = "https://data-api.binance.vision/api/v3/ticker/price"
NY = ZoneInfo("America/New_York"); SYMBOL = {"ethereum": "ETHUSDT", "bitcoin": "BTCUSDT", "solana": "SOLUSDT", "xrp": "XRPUSDT", "dogecoin": "DOGEUSDT"}
NUM_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*([kKmM]\b)?")
log = logging.getLogger("period_logger")
S = requests.Session(); S.headers["User-Agent"] = "crypto-bot-period-logger/0.1"


def get(url, params=None, timeout=20):
    r = S.get(url, params=params, timeout=timeout); r.raise_for_status(); return r.json()


def parse(m):
    title = (m.get("groupItemTitle") or "").strip()
    for text in (title, m.get("question") or ""):
        t = text.lower()
        d = "↑" if ("↑" in text or "reach" in t or "rise to" in t) else ("↓" if ("↓" in text or "dip" in t or "fall to" in t or "drop to" in t) else None)
        mm = NUM_RE.search(text.replace("$", ""))
        if d and mm: return d, float(mm.group(1).replace(",", "")) * {"k": 1e3, "m": 1e6}.get((mm.group(2) or "").lower(), 1.0)
    return None


def iso_ts(s):
    try: return int(datetime.fromisoformat((s or "").replace("Z", "+00:00")).timestamp())
    except Exception: return None


def guess_slugs(asset, period, now):
    """slugs of the current and next week / month, in the wording Polymarket has used through 2026."""
    d = datetime.fromtimestamp(now, NY).date(); out = []
    if period == "monthly":
        for k in (0, 1):
            y, mth = (d.year, d.month + k) if d.month + k <= 12 else (d.year + 1, 1)
            out.append(f"what-price-will-{asset}-hit-in-{datetime(y, mth, 1).strftime('%B').lower()}-{y}")
    else:
        mon = d - timedelta(days=d.weekday())
        for k in (0, 1):
            a_, b_ = mon + timedelta(days=7 * k), mon + timedelta(days=7 * k + 6)
            m1, m2 = a_.strftime("%B").lower(), b_.strftime("%B").lower()
            out.append(f"what-price-will-{asset}-hit-{m1}-{a_.day}-{b_.day}-{b_.year}" if m1 == m2 else f"what-price-will-{asset}-hit-{m1}-{a_.day}-{m2}-{b_.day}-{b_.year}")
    return out


def init(db):
    con = sqlite3.connect(db, timeout=30); con.execute("PRAGMA journal_mode=WAL")
    con.execute("""CREATE TABLE IF NOT EXISTS markets(condition_id TEXT PRIMARY KEY, family TEXT, asset TEXT, event_slug TEXT, direction TEXT, strike REAL,
        yes_token TEXT, no_token TEXT, window_end INTEGER, created_ts INTEGER, first_seen INTEGER, last_seen INTEGER, gone_ts INTEGER)""")
    con.execute("""CREATE TABLE IF NOT EXISTS books(ts INTEGER, condition_id TEXT, family TEXT, asset TEXT, event_slug TEXT, direction TEXT, strike REAL, window_end INTEGER,
        spot REAL, best_bid REAL, best_bid_sz REAL, best_ask REAL, best_ask_sz REAL, bids_json TEXT, asks_json TEXT,
        PRIMARY KEY(ts, condition_id))""")
    con.execute("CREATE INDEX IF NOT EXISTS books_asset_ts ON books(asset, ts)")
    con.execute("CREATE TABLE IF NOT EXISTS spot(ts INTEGER, asset TEXT, price REAL, PRIMARY KEY(ts, asset))")
    con.commit(); return con


def refresh_markets(con, asset, now, max_days, dead):
    for period in ("weekly", "monthly"):
        family = f"hit_{period}"; slugs = set(guess_slugs(asset, period, now))
        try:
            r = get(f"{GAMMA}/series", {"slug": f"{asset}-hit-price-{period}"})
            for s in (r if isinstance(r, list) else [r]):
                for ev in (s or {}).get("events") or []:
                    if ev.get("slug") and not ev.get("closed"): slugs.add(ev["slug"])
        except Exception as e:
            log.warning("series %s %s: %s (using the dated slugs only)", asset, period, e)
        n_ev = n_new = n_live = 0
        for slug in sorted(slugs - dead):
            try: r = get(f"{GAMMA}/events", {"slug": slug})
            except Exception as e: log.warning("event %s: %s", slug, e); continue
            if not r: continue
            ev = r[0]; end = iso_ts(ev.get("endDate")); start = iso_ts(ev.get("startDate")) or iso_ts(ev.get("createdAt"))
            if not end or not start: continue
            if ev.get("closed") or end <= now or (end - start) / 86400 > max_days: dead.add(slug); continue
            n_ev += 1
            for m in ev.get("markets", []):
                po = parse(m)
                toks = m.get("clobTokenIds"); toks = json.loads(toks) if isinstance(toks, str) else (toks or [])
                cid = m.get("conditionId")
                if not po or len(toks) < 2 or not cid: continue
                outs = m.get("outcomes"); outs = json.loads(outs) if isinstance(outs, str) else (outs or ["Yes", "No"])
                yi = outs.index("Yes") if "Yes" in outs else 0
                cur = con.execute("""INSERT OR IGNORE INTO markets(condition_id, family, asset, event_slug, direction, strike, yes_token, no_token, window_end, created_ts, first_seen, last_seen)
                                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (cid, family, asset, slug, po[0], po[1], toks[yi], toks[1 - yi], end, iso_ts(m.get("createdAt")), now, now))
                n_new += cur.rowcount; n_live += not m.get("closed")
                if m.get("closed"):                      # already resolved on Polymarket's side (touched): stop polling it
                    con.execute("UPDATE markets SET gone_ts = COALESCE(gone_ts, ?) WHERE condition_id=?", (now, cid))
            time.sleep(0.1)
        log.info("refresh %s %s: %d open events, %d live barriers, %d markets new to the log", asset, period, n_ev, n_live, n_new)
    con.commit()


def fetch_spot(asset):
    try: return float(get(BINANCE, {"symbol": SYMBOL[asset]}, timeout=10)["price"])
    except Exception as e: log.warning("spot %s: %s", asset, e); return None


def fetch_book(token, levels):
    b = get(f"{CLOB}/book", {"token_id": token}, timeout=15)
    bids = sorted(((float(x["price"]), float(x["size"])) for x in b.get("bids", [])), reverse=True)[:levels]
    asks = sorted(((float(x["price"]), float(x["size"])) for x in b.get("asks", [])))[:levels]
    return bids, asks


def tick(con, assets, levels, miss):
    for asset in assets:
        now = int(time.time()); spot = fetch_spot(asset)
        if spot is not None: con.execute("INSERT OR REPLACE INTO spot VALUES (?,?,?)", (now, asset, spot))
        rows = con.execute("SELECT condition_id, family, event_slug, direction, strike, yes_token, window_end FROM markets WHERE asset=? AND gone_ts IS NULL AND window_end > ?", (asset, now - 3600)).fetchall()
        n = 0; notfound = []; label = {}
        for cid, family, slug, direction, strike, yes_token, wend in rows:
            key = cid; label[cid] = f"{slug} {direction}{strike:g}"
            try: bids, asks = fetch_book(yes_token, levels)
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 404: notfound.append((key, wend))
                else: log.warning("book %s %s%s: %s", slug, direction, strike, e)
                continue
            except Exception as e:
                log.warning("book %s %s%s: %s", slug, direction, strike, e); continue
            miss.pop(key, None)
            bb, bbs = (bids[0] if bids else (None, None)); ba, bas = (asks[0] if asks else (None, None))
            con.execute("INSERT OR REPLACE INTO books VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (now, cid, family, asset, slug, direction, strike, wend, spot, bb, bbs, ba, bas, json.dumps(bids), json.dumps(asks)))
            con.execute("UPDATE markets SET last_seen=? WHERE condition_id=?", (now, cid))
            n += 1; time.sleep(0.15)
        outage = n == 0 and sum(1 for _, wend in notfound if now < wend) >= 3
        if outage: log.warning("%s: all %d books returned 404 — treating as an exchange problem, nothing marked", asset, len(notfound))
        for key, wend in notfound:
            first = miss.setdefault(key, now)
            if now >= wend or (not outage and first < now):
                con.execute("UPDATE markets SET gone_ts=? WHERE condition_id=?", (first, key)); miss.pop(key, None)
                log.info("book gone: %s (%s)", label.get(key, key), "after its end" if now >= wend else "touched")
        con.commit()
        log.info("%s spot=%s books=%d", asset, spot, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True); ap.add_argument("--assets", default="ethereum,bitcoin")
    ap.add_argument("--interval", type=int, default=300); ap.add_argument("--levels", type=int, default=25)
    ap.add_argument("--max-days", type=float, default=45, help="skip events longer than this (the year-long ladder sits in the monthly series)")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    assets = [x.strip() for x in a.assets.split(",") if x.strip()]
    bad = [x for x in assets if x not in SYMBOL]
    if bad: raise SystemExit(f"unknown asset(s) {bad}: known are {sorted(SYMBOL)}")
    con = init(a.db)
    log.info("period_logger v2: levels=%d interval=%ds assets=%s", a.levels, a.interval, ",".join(assets))
    last_refresh = 0; miss = {}; dead = set()
    while True:
        t0 = time.time(); now = int(t0)
        try:
            if now - last_refresh > 1800:
                for asset in assets: refresh_markets(con, asset, now, a.max_days, dead)
                last_refresh = now
            tick(con, assets, a.levels, miss)
        except Exception as e:
            log.exception("tick failed: %s", e)
        if a.once: break
        time.sleep(max(5.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
