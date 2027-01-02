#!/usr/bin/env python3
"""live_trader.py — runs filter v1 on the live books the droplet's logger records, and (only when switched to live) places real orders.

    python trader/live_trader.py --books /root/crypto-bot/data/books.sqlite --db /root/crypto-bot/data/trader.sqlite
    python trader/live_trader.py --db ... --status          # print the ledger summary and exit
    python trader/live_trader.py --db ... --test-alert      # send one test message through Lark and exit

What it does every time the logger writes a new snapshot (once a minute per asset):
  1. reads that snapshot, asks trader/core.py (the rules, checked against the shadow review by replay_check.py) what to buy;
  2. DRY mode (the default): writes the order it WOULD have placed to the ledger, filled at the logged book;
     LIVE mode: puts a limit order, priced at the worst book level the rule would take, into the order queue; the order sidecar
     (crypto-clob-executor.service, the NBA bot's TypeScript sidecar pointed at this database) signs and posts it. After
     --fill-wait seconds whatever has not filled is cancelled. The ledger records what really filled.
  3. settles positions from Binance candles (touch rule / noon close), keeps running P&L, and sends alerts.

LIVE is on only while the file given by --mode-file contains the word live. Anything else, or no file, is DRY.
    echo live > /root/crypto-bot/data/trader_mode       # go
    rm /root/crypto-bot/data/trader_mode                # back to dry (open positions are still settled)
    touch /root/crypto-bot/KILL_CRYPTO                  # stop new orders at once, here and in the sidecar

Sell-upside takes no trades on Fed decision days (trader/fed_days.json).
Limits (all enforced here; the wallet is shared with the NBA bot, so nothing on Polymarket enforces them):
  --cap          $ per rule, per asset, per event-day                      (default 50)
  --bankroll     never more than this at stake, net of realised losses     (default 500)
  --compound     add realised PROFITS to the bankroll too, so more trades fit at once as the book grows (added 2026-12-14).
                 The size of each trade (--cap) and the halt do not change. Winnings must be claimed for the cash to be there.
  --halt-loss    stop opening trades once realised P&L is at or below -this (default 150)
  --min-shares   Polymarket rejects orders under 5 shares                  (default 5)
Automatic size (--auto-size, 2026-12-17; LIVE mode only, dry mode keeps --cap):
  size of a trade = --share x wallet / --slots, never above --cap-max, where wallet = the free cash the order sidecar last read + what this
  trader's own open trades cost. It is worked out again every minute, so it follows deposits, withdrawals, manual trades and the trader's own
  results. Winnings count only once they are claimed. Under --cap-min a trade, or with no wallet reading under 5 minutes old, nothing is ordered.
  --bankroll, --compound and --halt-loss are not used: the trader stops after ANY losing trade and stays stopped until the file --resume-file
  is created (touch it; the trader removes it and says so).
Second trades (--second-trades, 2026-12-21; LIVE mode with --auto-size): after the day's trade on a rule and asset, ONE more level of that rule and asset may be
  ordered that day: the first other level to pass the whole live rule on a later snapshot (section 15 of the shadow review; it can be nearer or further than
  the first). Same size as any trade (the wallet / --slots), paid from whatever cash is free, with the same cash check and last look. So it can use cash a later
  first trade would have had; that first trade is then reported as MISSED. Without the flag these levels are reported in Lark and never ordered.
Last look (--last-look, 2026-12-18; LIVE mode only): a snapshot is 10-15 seconds old by the time its order is queued, and a touch is only seen once
  its one-minute candle has finished. So just before an order is queued the trader reads (1) Binance's price now: the level must still be inside the
  rule's nearer distance limit and still at least the required typical moves away for the time now left, each with --last-look-slack (0.25) of tolerance for ordinary jitter; (2) Polymarket's book for the token now: it
  must still be on offer at or under the order's limit, and not more than --last-look-drop (3c) cheaper than in the snapshot (a sudden drop means
  something has happened). If either fails, or either cannot be read, nothing is ordered on this tick; the level stays available and the whole rule
  is run again on the next snapshot. One alert per level.
Wallet cash (2026-12-16): in LIVE mode an order is not sent if it costs more than the free cash the order sidecar last read from the wallet
(table clob_wallet_cash). The level stays available and is tried again each minute; one alert per 6 hours. With no fresh reading the guard is off.
Winning shares become cash only when they are claimed on polymarket.com; the trader cannot do that.
This program never sees the wallet key: only the sidecar reads the NBA bot's .env.
"""
import argparse, json, logging, math, os, sqlite3, sys, time
from datetime import datetime, timedelta, timezone
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trader.core import CELLS, Engine, NY, SHORT, WEEKDAYS, load_day_moves, load_fed_days, load_min_moves, load_rules, midnight, moves_away, need_moves, window_end
from trader import queue_schema

ap = argparse.ArgumentParser()
ap.add_argument("--books", default="/root/crypto-bot/data/books.sqlite"); ap.add_argument("--db", default="/root/crypto-bot/data/trader.sqlite")
ap.add_argument("--mode-file", default="/root/crypto-bot/data/trader_mode"); ap.add_argument("--kill-file", default="/root/crypto-bot/KILL_CRYPTO")
ap.add_argument("--lark", default=os.path.expanduser("~/.config/crypto_trader/lark.json"))
ap.add_argument("--assets", default="ethereum,bitcoin"); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--bankroll", type=float, default=500); ap.add_argument("--compound", action="store_true", help="realised profits are added to the bankroll (losses always reduce it)")
ap.add_argument("--halt-loss", type=float, default=150); ap.add_argument("--min-shares", type=float, default=5); ap.add_argument("--fee-rate", type=float, default=0.01, help="dry mode only; live fees come from the fills")
ap.add_argument("--auto-size", action="store_true", help="LIVE only: size each trade from the wallet (see the docstring)"); ap.add_argument("--slots", type=int, default=4); ap.add_argument("--share", type=float, default=1.0)
ap.add_argument("--cap-max", type=float, default=50); ap.add_argument("--cap-min", type=float, default=5); ap.add_argument("--resume-file", default="/root/crypto-bot/RESUME_CRYPTO")
ap.add_argument("--second-trades", action="store_true", help="LIVE with --auto-size only: order second trades (see the docstring); without it they are only reported")
ap.add_argument("--last-look", action="store_true", help="LIVE only: re-check the price and the book just before each order (see the docstring)"); ap.add_argument("--last-look-drop", type=float, default=0.03); ap.add_argument("--last-look-slack", type=float, default=0.25, help="how far inside the rule's limits (in % of price, and in typical moves) the fresh price may be before the order is held")
ap.add_argument("--fill-wait", type=float, default=8, help="seconds to leave a live order on the book before cancelling the rest")
ap.add_argument("--max-tick-age", type=float, default=90, help="ignore a logger snapshot older than this many seconds")
ap.add_argument("--status", action="store_true"); ap.add_argument("--test-alert", action="store_true")
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); log = logging.getLogger("trader")
BINANCE = "https://data-api.binance.vision/api/v3/klines"; SYMBOL = {"ethereum": "ETHUSDT", "bitcoin": "BTCUSDT"}
ASSETS = a.assets.split(","); STRATEGY = "crypto_v1"; FED = load_fed_days(); RULES = load_rules(); OFF = [c["code"] for c in CELLS if c["code"] not in RULES]; MOVES = load_min_moves(); DAYM = load_day_moves()
now = lambda: time.time()
iso = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
nyt = lambda t: datetime.fromtimestamp(t, NY).strftime("%m-%d %H:%M")


# ---------- alerts ----------
class Lark:
    def __init__(self, path): self.path, self.tok, self.tok_t, self.last = path, None, 0, {}
    def send(self, text, key=None, every=3600):
        """key: repeat the same kind of alert at most once per `every` seconds."""
        log.info("ALERT %s", text.replace("\n", " | "))
        if key is not None:
            if now() - self.last.get(key, 0) < every: return
            self.last[key] = now()
        if not os.path.exists(self.path): return
        try:
            cfg = json.load(open(self.path)); base = cfg.get("base_url", "https://open.feishu.cn").rstrip("/")
            kind = next(k for k in ("open_id", "user_id", "email") if cfg.get(k))
            if self.tok is None or now() - self.tok_t > 5400:
                r = requests.post(base + "/open-apis/auth/v3/tenant_access_token/internal", json={"app_id": cfg["app_id"], "app_secret": cfg["app_secret"]}, timeout=20).json()
                if r.get("code", 0) != 0: raise RuntimeError(f"auth code={r.get('code')} msg={r.get('msg')}")
                self.tok, self.tok_t = r["tenant_access_token"], now()
            j = requests.post(base + f"/open-apis/im/v1/messages?receive_id_type={kind}", headers={"Authorization": "Bearer " + self.tok},
                              json={"receive_id": cfg[kind], "msg_type": "text", "content": json.dumps({"text": "[crypto trader] " + text})}, timeout=20).json()
            if j.get("code", 0) != 0: raise RuntimeError(f"send code={j.get('code')} msg={j.get('msg')}")
        except Exception as e:
            log.warning("lark alert failed: %s", e)
ALERT = Lark(a.lark)


# ---------- prices: Binance 1m candles ----------
class Candles:
    def __init__(self): self.k = {s: {} for s in ASSETS}; self.dc = {s: {} for s in ASSETS}
    def _get(self, asset, start, limit=1000):
        for attempt in range(3):                             # a one-off server error or timeout is retried twice (2 s apart) before the tick is given up
            try:
                r = requests.get(BINANCE, params={"symbol": SYMBOL[asset], "interval": "1m", "startTime": int(start) * 1000, "limit": limit}, timeout=15); r.raise_for_status()
                return [(int(x[0]) // 1000, float(x[2]), float(x[3]), float(x[4])) for x in r.json()]
            except (requests.RequestException, ValueError):
                if attempt == 2: raise
                time.sleep(2)
    def ensure(self, asset, t0, t1):
        """Make sure every finished minute in [t0, t1) is held."""
        t0 = int(t0) // 60 * 60; k = self.k[asset]; t = t0
        while t <= t1 - 60:
            if t in k: t += 60; continue
            rows = self._get(asset, t)
            if not rows: break
            for o, h, l, c in rows:
                if o + 60 <= now(): k[o] = (h, l, c)
            if rows[-1][0] <= t: break
            t = rows[-1][0] if rows[-1][0] + 60 > now() else rows[-1][0] + 60
    def refresh(self, asset):
        k = self.k[asset]; t = now()
        self.ensure(asset, (max(k) + 60) if k else t - 29 * 3600, t)
        for o in [o for o in k if o < t - 4 * 86400]: del k[o]
    def fresh(self, asset): k = self.k[asset]; return bool(k) and max(k) >= now() - 240
    def close_at(self, asset, minute_ts):
        v = self.k[asset].get(int(minute_ts))
        if v is None:
            try: self.ensure(asset, minute_ts, minute_ts + 120); v = self.k[asset].get(int(minute_ts))
            except Exception as e: log.warning("candle %s %s: %s", asset, minute_ts, e)
        return None if v is None else v[2]
    def touch_state(self, asset, direction, strike, ws, ts):
        """True / False, or None when a finished minute in [ws, ts) is missing."""
        k = self.k[asset]; t = int(ws) // 60 * 60; end = int(ts) - 60
        if t < int(ws): t += 60
        while t <= end:
            v = k.get(t)
            if v is None: return None
            if (direction == "↑" and v[0] >= strike) or (direction == "↓" and v[1] <= strike): return True
            t += 60
        return False
    def touched(self, asset, direction, strike, ws, ts):
        s = self.touch_state(asset, direction, strike, ws, ts)
        if s is None: ALERT.send(f"{SHORT[asset]}: a Binance candle is missing, so {direction}{strike:g} is treated as touched (no trade)", key=("gap", asset))
        return s is not False                                  # unknown counts as touched: no entry on incomplete data
    def midnight_price(self, asset, d):
        """The 00:00 New York price of a day: the close of that minute's candle. If Binance was offline at midnight that candle never exists; then the last price before the
        outage is used (added 2026-12-27; before, one missing price left the 30-day volatility unknown, and the touch rules without a trade, for up to 30 days).
        Only when a LATER candle exists, so an outage still going on, or a slow answer, gives None and is asked again. Same rule in c11_shadow_review.py and replay_check.py."""
        dc = self.dc[asset]
        if d not in dc:
            m = int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())
            try:
                rows = self._get(asset, m, 1)
                if not rows: return None
                if rows[0][0] == m: dc[d] = rows[0][3]
                else:
                    prev = [r for r in self._get(asset, m - 1000 * 60, 1000) if r[0] < m]
                    if not prev: return None
                    dc[d] = prev[-1][3]; log.warning("%s: no Binance candle at midnight New York of %s; using the price %d min earlier", SHORT[asset], d, (m - prev[-1][0]) // 60)
            except Exception as e: log.warning("daily close %s %s: %s", asset, d, e); return None
        return dc[d]
    def seen_touch(self, asset, direction, strike, ws, ts):
        """For settling only: (level reached in the minutes Binance has, number of minutes missing), over the finished minutes in [ws, ts)."""
        k = self.k[asset]; t = -(-int(ws) // 60) * 60; hit = False; gap = 0
        while t <= int(ts) - 60:
            v = k.get(t); t += 60
            if v is None: gap += 1
            elif (direction == "↑" and v[0] >= strike) or (direction == "↓" and v[1] <= strike): hit = True
        return hit, gap
    def above_avg(self, asset, date):
        """Day's 00:00 New York price (close of that minute's candle) at or above the average of the last 30 such prices, itself included."""
        vals = []
        for i in range(30):
            d = date - timedelta(days=i)
            v = self.midnight_price(asset, d)
            if v is None: return None
            vals.append(v)
        return vals[0] >= sum(vals) / 30
    def rv(self, asset, date):
        """The past 30 days' volatility, annualised %, from the 31 daily 00:00 New York prices up to `date` (the review's 'rv': sample
        standard deviation of 30 daily log returns x sqrt(365) x 100, rounded to 0.1). None if a price is missing."""
        vals = []
        for i in range(31):
            d = date - timedelta(days=i)
            v = self.midnight_price(asset, d)
            if v is None: return None
            vals.append(v)
        if min(vals) <= 0: return None
        lr = [math.log(vals[i] / vals[i + 1]) for i in range(30)]; mu = sum(lr) / 30
        return round(math.sqrt(sum((x - mu) ** 2 for x in lr) / 29) * math.sqrt(365) * 100, 1)
PRICES = Candles()


# ---------- ledger ----------
db = sqlite3.connect(a.db, timeout=30, isolation_level=None)
db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA busy_timeout=30000")
for s in queue_schema.ALL: db.executescript(s)
db.executescript("""
CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, code TEXT, asset TEXT, event_date TEXT, direction TEXT, strike REAL, side TEXT, token TEXT,
    entry_ts INTEGER, spot REAL, r24 REAL, pct REAL, hours REAL, want_cost REAL, want_shares REAL, limit_px REAL, queue_id INTEGER, status TEXT,
    cost REAL DEFAULT 0, shares REAL DEFAULT 0, avg_px REAL, fee REAL DEFAULT 0, window_start INTEGER, resolve_ts INTEGER, outcome INTEGER, pnl REAL, settled_ts INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS events(ts TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
""")
def event(kind, **d): db.execute("INSERT INTO events VALUES (?,?,?)", (iso(), kind, json.dumps(d, default=str)))
def kv_get(k, default=None):
    r = db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone(); return default if r is None else r[0]
def kv_set(k, v): db.execute("INSERT INTO kv VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v)))
def realised(mode): return db.execute("SELECT COALESCE(SUM(pnl),0) FROM positions WHERE mode=? AND outcome IS NOT NULL", (mode,)).fetchone()[0]
def bankroll_now(mode): r = realised(mode); return a.bankroll + (r if a.compound else min(0.0, r))
CASH_MAX_AGE = 300; CASH_SAID = {}; WALLET_SEEN = {}; SETTLE_S = 15
CASH_MARGIN = 1.002      # an order needs its cost plus this margin in free cash (the taker fee is about 0.03% of the cost). It was 1% until 2026-12-21, which
                         # together with a size of exactly wallet / slots meant the LAST slot could never be filled at full size. The size now leaves 0.5% spare.
def wallet_state():
    """-> dict(free=, wallet=) from the order sidecar's latest reading of the wallet's cash (table clob_wallet_cash, refreshed every minute), or None when there
    is no reading or it is over 5 minutes old. wallet = free cash + what this trader's own open trades cost; it is what the automatic size is taken from.
    A reading taken around one of this trader's own fills is ambiguous: it may or may not show that fill yet. Guessing wrong either way mis-sizes the next
    trade (on 2026-12-17 a fill was taken off twice and the third trade came out a quarter too small). So a reading is only trusted when it was taken at
    least SETTLE_S seconds after this trader's latest fill and no order is working; the wallet figure from the last trusted reading is then carried through
    the ambiguous minute, because the trader's own fills do not change the wallet (cash becomes a position at cost). Free cash in that minute is the carried
    wallet less everything open. Outside changes (a deposit, a manual trade) are picked up at the next trusted reading, at most about a minute later."""
    try: r = db.execute("SELECT balance_usd, ts FROM clob_wallet_cash WHERE id=1").fetchone()
    except sqlite3.Error: return None
    try: t = datetime.fromisoformat(r[1].replace("Z", "+00:00")).timestamp(); bal = float(r[0])
    except Exception: return None
    if not (0 <= now() - t <= CASH_MAX_AGE): return None
    working = 0.0; last_fill = None
    for st_, want_, fin_, ets_ in db.execute("SELECT p.status, p.want_cost, o.final_ts, p.entry_ts FROM positions p LEFT JOIN clob_orders o ON o.id = p.queue_id WHERE p.mode='live' AND p.status IN ('working','filled') AND p.outcome IS NULL AND p.entry_ts >= ?", (t - 900,)):
        if st_ == "working": working += want_ or 0.0; continue
        try: ft = datetime.fromisoformat(fin_.replace("Z", "+00:00")).timestamp()
        except Exception: ft = (ets_ or 0) + 120                       # no finish time recorded: assume it filled within two minutes of the snapshot
        last_fill = ft if last_fill is None else max(last_fill, ft)
    open_ = open_cost("live")
    if working == 0 and (last_fill is None or t >= last_fill + SETTLE_S):
        WALLET_SEEN.update(wallet=bal + open_, at=t); return dict(free=bal, wallet=bal + open_, trusted=True)
    if WALLET_SEEN and now() - WALLET_SEEN["at"] <= 1800:
        return dict(free=WALLET_SEEN["wallet"] - open_, wallet=WALLET_SEEN["wallet"], trusted=False)
    # ambiguous and nothing to carry (the trader has just restarted): be cautious - take the recent fills off as if the reading did not show them
    recent = working + sum(c_ or 0.0 for c_, in db.execute("SELECT p.cost FROM positions p LEFT JOIN clob_orders o ON o.id = p.queue_id WHERE p.mode='live' AND p.status='filled' AND p.outcome IS NULL AND p.entry_ts >= ?", (t - 900,)))
    return dict(free=bal - recent, wallet=max(0.0, bal - recent) + open_, trusted=False)
def wallet_cash():
    """Free cash for the cash check, or None without a fresh reading (then that check is off)."""
    w = wallet_state(); return None if w is None else w["free"]
MISSED = set(); SECOND_SAID = set(); LOOK_SAID = set()
TICKER = "https://data-api.binance.vision/api/v3/ticker/price"; CLOB_BOOK = "https://clob.polymarket.com/book"
def live_spot(asset): return float(requests.get(TICKER, params={"symbol": SYMBOL[asset]}, timeout=5).json()["price"])
def live_best_ask(token):
    r = requests.get(CLOB_BOOK, params={"token_id": token}, timeout=5); r.raise_for_status(); asks = [float(x["price"]) for x in r.json().get("asks", []) if float(x.get("size", 0)) > 0]
    return min(asks) if asks else None
def last_look(it):
    """-> (ok, reason, details). Fresh price and fresh book just before a live order; see the docstring."""
    t0 = time.time(); d = {}
    try: spot = live_spot(it["asset"]); ask = live_best_ask(it["token"])
    except Exception as e: return False, f"could not read the price or the book ({type(e).__name__})", d
    c = next(x for x in CELLS if x["code"] == it["code"]); plo = (c["pct"][it["asset"]] if isinstance(c["pct"], dict) else c["pct"])[0]
    hours = (window_end(it["event_date"]) - now()) / 3600; pct = (it["strike"] - spot) / spot * 100 if it["direction"] == "↑" else (spot - it["strike"]) / spot * 100
    mv = moves_away(pct, hours, PRICES.rv(it["asset"], datetime.fromtimestamp(int(now()), NY).date())) if MOVES else None; need = need_moves(MOVES, DAYM, it["event_date"])
    d.update(spot=spot, ask=ask, pct=round(pct, 2), moves=None if mv is None else round(mv, 2), snap_spot=it["spot"], snap_px=it["best_px"], ms=round((time.time() - t0) * 1000))
    # a trade is taken the first minute it qualifies, so it starts on the edge of the rule and ordinary jitter (about 0.05% a minute) would push it back and forth:
    # the fresh price is allowed --last-look-slack inside each limit. A real move toward the level in those seconds is far bigger than that.
    sl = a.last_look_slack
    if pct < plo - sl - 1e-9: return False, f"the price moved toward the level: now {pct:.2f}% away against the rule's {plo:g}% (it was {it['pct']:.2f}% in the snapshot)", d
    if MOVES and (mv is None or mv < need - sl - 1e-9): return False, f"the price moved toward the level: now {'?' if mv is None else format(mv, '.2f')} typical moves away against the rule's {need:g}", d
    if ask is None: return False, "nothing is on offer in the book now", d
    if ask > it["limit_px"] + 1e-9: return False, f"the book moved away: now {ask:.3f}, above the order's limit {it['limit_px']:.3f}", d
    if ask < it["best_px"] - a.last_look_drop - 1e-9: return False, f"the price dropped suddenly: {ask:.3f} now against {it['best_px']:.3f} in the snapshot", d
    return True, "", d
def report_second(x, first=None):
    """REPORT ONLY (2026-12-18): a second level of a rule, asset and day that passes the whole live rule after the first trade. Never ordered. One alert per rule, asset and day,
    the same as section 15 of the shadow review, so that it can be judged in Lark before it is ever made real."""
    if x["cap_key"] in SECOND_SAID: return
    SECOND_SAID.add(x["cap_key"]); f = first or db.execute("SELECT direction, strike, avg_px FROM positions WHERE mode='live' AND code=? AND asset=? AND event_date=? AND cost>0 ORDER BY entry_ts LIMIT 1", (x["code"], x["asset"], x["event_date"])).fetchone()
    event("second_seen", cell=x["cell"], event_date=x["event_date"], direction=x["direction"], strike=x["strike"], price=round(x["best_px"], 4), pct=round(x["pct"], 2), hours=round(x["hours"], 2), moves=None if x["moves"] is None else round(x["moves"], 2))
    ALERT.send(f"SECOND TRADE, REPORT ONLY (not ordered): {x['cell']} {x['direction']}{x['strike']:g} ({x['event_date']}) - No at {x['best_px']:.3f}, {x['pct']:.1f}% away" + (f", {x['moves']:.2f} moves" if x["moves"] is not None else "") + f", {x['hours']:.1f}h left"
               + (f". Today's first trade on this rule: {f[0]}{f[1]:g} at {f[2]:.3f}." if f else "."))
def report_missed(engine, asset, rows, ts, why, size=None):
    """The trader may not order (no funds, no wallet reading, or halted) but keeps looking: say once per level what it would have bought.
    Nothing is ordered and nothing is used up: the level stays available, so it is ordered later if the block lifts while it still qualifies."""
    keep = engine.cap; engine.cap = max(a.cap_min, size or 0.0)
    try:
        for it in engine.candidates(asset, rows, ts):
            engine.fill(it, 0.0); engine.seen.discard(it["key"])
            if it["key"] in MISSED: continue
            MISSED.add(it["key"]); event("missed", why=why, cell=it["cell"], event_date=it["event_date"], direction=it["direction"], strike=it["strike"], price=round(it["best_px"], 4), pct=round(it["pct"], 2), hours=round(it["hours"], 2), moves=None if it["moves"] is None else round(it["moves"], 2))
            ALERT.send(f"MISSED ({why}): {it['cell']} {it['direction']}{it['strike']:g} ({it['event_date']}) - No at {it['best_px']:.3f}, {it['pct']:.1f}% away" + (f", {it['moves']:.2f} moves" if it["moves"] is not None else "") + f", {it['hours']:.1f}h left. "
                       "Not ordered. It will be ordered if that changes while the level still qualifies.")
        for x in list(engine.over):                                # a SECOND trade on a rule, asset and day that already has its first (added 2027-01-02: with the wallet under $20 in all it was skipped without a word)
            engine.seen.discard(x["key"])
            if not a.second_trades or x["key"] in MISSED or filled_today(x) != 1: continue
            MISSED.add(x["key"]); event("missed", why=why + " [second trade]", cell=x["cell"], event_date=x["event_date"], direction=x["direction"], strike=x["strike"], price=round(x["best_px"], 4), pct=round(x["pct"], 2), hours=round(x["hours"], 2), moves=None if x["moves"] is None else round(x["moves"], 2))
            ALERT.send(f"MISSED ({why}) [second trade]: {x['cell']} {x['direction']}{x['strike']:g} ({x['event_date']}) - No at {x['best_px']:.3f}, {x['pct']:.1f}% away" + (f", {x['moves']:.2f} moves" if x["moves"] is not None else "") + f", {x['hours']:.1f}h left. "
                       "Not ordered. It will be ordered if that changes while the level still qualifies.")
    finally: engine.cap = keep; engine.over.clear()
def missed_line(ed):
    n = db.execute("SELECT COUNT(*) FROM events WHERE kind IN ('missed', 'last_look_stop') AND detail LIKE ?", (f'%"event_date": "{ed}"%',)).fetchone()[0]
    n2 = db.execute("SELECT COUNT(*) FROM events WHERE kind='second_seen' AND detail LIKE ?", (f'%"event_date": "{ed}"%',)).fetchone()[0]
    return (f"\nMISSED (seen but not ordered): {n}" if n else "") + (f"\nSECOND TRADES seen (report only): {n2}" if n2 else "")
def auto_cap():
    """-> (size of a trade, wallet, free cash) from the latest wallet reading, or None without a fresh reading."""
    w = wallet_state()
    if w is None: return None
    return math.floor(min(a.cap_max, 0.995 * a.share * w["wallet"] / a.slots) * 100 + 1e-9) / 100, w["wallet"], w["free"]
def losses_since_resume(mode):
    return db.execute("SELECT COUNT(*), COALESCE(SUM(pnl),0) FROM positions WHERE mode=? AND outcome=0 AND cost>0 AND settled_ts > ?", (mode, float(kv_get("halt_reset", 0) or 0))).fetchone()
def open_cost(mode): return db.execute("SELECT COALESCE(SUM(CASE WHEN status='working' THEN want_cost ELSE cost END),0) FROM positions WHERE mode=? AND outcome IS NULL AND status IN ('working','filled','dry')", (mode,)).fetchone()[0]
def summary(mode):
    n, w, l, st, pnl = db.execute("SELECT COUNT(*), SUM(outcome=1), SUM(outcome=0), COALESCE(SUM(cost),0), COALESCE(SUM(pnl),0) FROM positions WHERE mode=? AND cost>0 AND outcome IS NOT NULL", (mode,)).fetchone()
    o, oc = db.execute("SELECT COUNT(*), COALESCE(SUM(cost),0) FROM positions WHERE mode=? AND cost>0 AND outcome IS NULL", (mode,)).fetchone()
    return f"{mode.upper()}: {n} settled ({w or 0} won, {l or 0} lost), staked ${st:,.2f}, net ${pnl:+,.2f}; open {o} (${oc:,.2f})"

def day_line(mode, ed):
    """One event-day's trades in a mode: how many, how they settled, stake and net."""
    n, w, l, o, st, pnl = db.execute("SELECT COUNT(*), SUM(outcome=1), SUM(outcome=0), SUM(outcome IS NULL), COALESCE(SUM(cost),0), COALESCE(SUM(pnl),0) FROM positions WHERE mode=? AND event_date=? AND cost>0", (mode, ed)).fetchone()
    if not n: return f"{mode.upper()}: no trades"
    return f"{mode.upper()}: {n} trade{'' if n == 1 else 's'} ({w or 0} won, {l or 0} lost" + (f", {o} not settled yet" if o else "") + f"), staked ${st:,.2f}, net ${pnl:+,.2f}"

if a.status:
    for m_ in ("live", "dry"): print(summary(m_))
    for r in db.execute("SELECT mode, code, asset, event_date, direction, strike, status, ROUND(cost,2), ROUND(avg_px,4), outcome, ROUND(pnl,2), note FROM positions ORDER BY id DESC LIMIT 25"): print(r)
    sys.exit(0)
if a.test_alert:
    if not os.path.exists(a.lark): sys.exit(f"no Lark config at {a.lark}: alerts go to the log only until it is there")
    ALERT.send("test alert: the Lark link works"); print("sent (check Lark; a failure is logged above)"); sys.exit(0)


def get_mode():
    try: return "live" if open(a.mode_file).read().strip().lower() == "live" else "dry"
    except OSError: return "dry"

def make_engine(mode):
    """Rebuild what has been entered, and how much of each cap is used, from this mode's ledger rows (last three event-days)."""
    e = Engine(PRICES, a.cap, a.min_shares, FED, RULES, MOVES, DAYM); since = (datetime.fromtimestamp(now(), NY).date() - timedelta(days=2)).isoformat()
    for code, asset, ed, d, k, st, cost, want in db.execute("SELECT code, asset, event_date, direction, strike, status, cost, want_cost FROM positions WHERE mode=? AND event_date>=?", (mode, since)):
        e.seen.add((code, asset, ed, d, float(k))); ck = (code, asset, ed); e.spent[ck] = e.spent.get(ck, 0.0) + (want if st == "working" else (cost or 0.0))
    for code, asset, ed, t0 in db.execute("SELECT code, asset, event_date, MIN(entry_ts) FROM positions WHERE mode=? AND event_date>=? AND cost>0 GROUP BY 1, 2, 3", (mode, since)): e.first_ts[(code, asset, ed)] = int(t0)
    return e

def sidecar_alive():
    r = db.execute("SELECT last_ts FROM clob_executor_heartbeat WHERE id=1").fetchone()
    try: return (datetime.now(timezone.utc) - datetime.fromisoformat(r[0].replace("Z", "+00:00"))).total_seconds() < 30
    except Exception: return False

TERMINAL = ("filled", "partially_filled", "canceled", "rejected", "expired")
def queue_row(qid): return db.execute("SELECT status, COALESCE(filled_size,0), avg_fill_price, COALESCE(fees_paid,0), error_msg FROM clob_orders WHERE id=?", (qid,)).fetchone()
def wait_terminal(qid, secs):
    t = now()
    while now() - t < secs:
        r = queue_row(qid)
        if r and r[0] in TERMINAL: return r
        time.sleep(0.25)
    return None
def request_cancel(qid): db.execute("UPDATE clob_orders SET status='cancel_requested' WHERE id=? AND status IN ('posted','partially_filled')", (qid,))

def finalise(pid, row, engine=None, intent=None):
    """Write a finished order's real fill to the ledger."""
    status, filled, avg, fees, err = row
    if filled > 0 and not avg:
        # The sidecar marks an order filled even when its look-up of the fill price failed, leaving the price empty. Book it at the order's limit
        # (the most it can have cost) so the position is still counted, settled and held against the bankroll, and say so.
        avg = db.execute("SELECT limit_px FROM positions WHERE id=?", (pid,)).fetchone()[0]; fees = fees or filled * a.fee_rate * avg * (1 - avg)
        err = ((err + "; ") if err else "") + "fill price not reported by the sidecar: booked at the limit price"
        ALERT.send(f"LIVE order (queue row of position {pid}) filled but the sidecar did not report the fill price: booked at the limit {avg:.4f}. Check the real price on polymarket.com.")
    cost = filled * (avg or 0.0)
    db.execute("UPDATE positions SET status=?, cost=?, shares=?, avg_px=?, fee=?, note=? WHERE id=?", ("filled" if filled > 0 else "none", cost, filled, avg, fees, (err or status)[:300], pid))
    if engine is not None and intent is not None: engine.fill(intent, cost)
    p = db.execute("SELECT code, asset, direction, strike, event_date, want_cost FROM positions WHERE id=?", (pid,)).fetchone()
    name = f"{SHORT[p[1]]} {p[0]} {p[2]}{p[3]:g} ({p[4]})" + (" [second trade]" if db.execute("SELECT COUNT(*) FROM positions WHERE mode='live' AND code=? AND asset=? AND event_date=? AND cost>0 AND id<?", (p[0], p[1], p[4], pid)).fetchone()[0] else "")
    if filled > 0: ALERT.send(f"LIVE order filled: {name}: ${cost:,.2f} at {avg:.4f} (wanted ${p[5]:,.2f}); fee ${fees:.3f}")
    else: ALERT.send(f"LIVE order not filled: {name}: {status}{(' - ' + err) if err else ''}")
    event("fill", pid=pid, status=status, filled=filled, avg=avg, fees=fees, err=err)

def place(mode, engine, it):
    name = f"{it['cell']} {it['direction']}{it['strike']:g} ({it['event_date']})" + (" [second trade]" if it.get("second") else "")
    base = (mode, it["code"], it["asset"], it["event_date"], it["direction"], it["strike"], it["side"], it["token"], it["ts"], it["spot"], it["r24"], it["pct"], it["hours"],
            it["cost"], it["shares"], it["limit_px"], it["window_start"], it["resolve_ts"])
    cols = "mode, code, asset, event_date, direction, strike, side, token, entry_ts, spot, r24, pct, hours, want_cost, want_shares, limit_px, window_start, resolve_ts"
    if mode == "dry":
        fee = it["shares"] * a.fee_rate * it["vwap"] * (1 - it["vwap"])
        db.execute(f"INSERT INTO positions({cols}, status, cost, shares, avg_px, fee) VALUES ({','.join('?' * 18)}, 'dry', ?, ?, ?, ?)", base + (it["cost"], it["shares"], it["vwap"], fee))
        log.info("DRY would buy %s: $%.2f at %.4f (limit %.4f)", name, it["cost"], it["vwap"], it["limit_px"]); event("dry_order", **{k: it[k] for k in ("cell", "event_date", "direction", "strike", "cost", "vwap", "limit_px", "r24")})
        return
    # every share is ordered at the worst price the rule would pay, so size it to cost no more than the planned dollars even if all of it fills there
    size = math.floor(min(it["shares"], it["cost"] / it["limit_px"]) * 100 + 1e-9) / 100
    if not it["token"] or size < a.min_shares:
        engine.fill(it, 0.0); event("skip", why="no token or under minimum size", cell=it["cell"], strike=it["strike"], shares=it["shares"]); return
    cur = db.execute("INSERT INTO clob_orders(espn_game_id, strategy_name, tier, side, token_id, price, size, order_type, expires_at, intent_ts, status) VALUES (?, ?, NULL, 'buy', ?, ?, ?, 'GTC', NULL, ?, 'pending')",
                     (f"crypto:{it['asset']}:{it['event_date']}:{it['code']}:{it['direction']}{it['strike']:g}", STRATEGY, it["token"], it["limit_px"], size, iso()))
    qid = cur.lastrowid
    pid = db.execute(f"INSERT INTO positions({cols}, queue_id, status) VALUES ({','.join('?' * 18)}, ?, 'working')", base + (qid,)).lastrowid
    log.info("LIVE order queued %s: %.2f shares at limit %.4f (about $%.2f), queue row %s", name, size, it["limit_px"], it["cost"], qid); event("live_order", pid=pid, qid=qid, cell=it["cell"], strike=it["strike"], size=size, limit=it["limit_px"])
    row = wait_terminal(qid, a.fill_wait)
    if row is None:
        request_cancel(qid); row = wait_terminal(qid, 10)
    if row is None:
        ALERT.send(f"LIVE order still open after cancel request: {name}, queue row {qid}. It will be checked again every minute."); return
    finalise(pid, row, engine, it)

def try_order(mode, engine, it):
    """The last steps before an order, the same for a first and a second trade: enough free cash, the last look, then place it. When a step stops it, nothing is
    ordered, the level's look is given back (it is tried again on the next snapshot while it still qualifies) and it is reported once per level."""
    tag = " [second trade]" if it.get("second") else ""
    cash = wallet_cash() if mode == "live" else None
    if cash is not None and it["cost"] * CASH_MARGIN > cash + 1e-6:      # the wallet is shared (manual trades, other bots): do not send an order it cannot pay for
        engine.fill(it, 0.0); engine.seen.discard(it["key"])
        if it["key"] not in MISSED:
            MISSED.add(it["key"]); event("missed", why="not enough free cash" + tag, cell=it["cell"], event_date=it["event_date"], direction=it["direction"], strike=it["strike"], price=round(it["best_px"], 4), pct=round(it["pct"], 2), hours=round(it["hours"], 2), moves=None if it["moves"] is None else round(it["moves"], 2))
            ALERT.send(f"MISSED (not enough free cash){tag}: {it['cell']} {it['direction']}{it['strike']:g} ({it['event_date']}) wants ${it['cost']:.2f} at {it['best_px']:.3f} but the wallet has ${max(cash, 0):.2f} free. "
                       "Not ordered. It will be ordered if the cash arrives while the level still qualifies (claim winnings or deposit).")
        return False
    if mode == "live" and a.last_look:
        ok, reason, det = last_look(it)
        if not ok:
            engine.fill(it, 0.0); engine.seen.discard(it["key"]); log.info("last look stopped %s %s%g%s: %s %s", it["cell"], it["direction"], it["strike"], tag, reason, det)
            if it["key"] not in LOOK_SAID:
                LOOK_SAID.add(it["key"]); event("last_look_stop", cell=it["cell"], event_date=it["event_date"], direction=it["direction"], strike=it["strike"], why=reason + tag, **det)
                ALERT.send(f"LAST LOOK stopped an order{tag}: {it['cell']} {it['direction']}{it['strike']:g} ({it['event_date']}) - {reason}. Not ordered now; the rule is run again on the next snapshot.")
            return False
        log.info("last look ok %s %s%g%s: %s", it["cell"], it["direction"], it["strike"], tag, det)
    place(mode, engine, it); return True
def filled_today(it):
    return db.execute("SELECT COUNT(*) FROM positions WHERE mode='live' AND code=? AND asset=? AND event_date=? AND (cost>0 OR status='working')", (it["code"], it["asset"], it["event_date"])).fetchone()[0]

def sweep_working(engine):
    """Orders that were not finished when place() returned: ask again for the cancel, and book them once the sidecar reports the end."""
    for pid, qid, ts in db.execute("SELECT id, queue_id, entry_ts FROM positions WHERE status='working'").fetchall():
        row = queue_row(qid)
        if row and row[0] in TERMINAL:
            finalise(pid, row)
            if engine is not None: engine.spent.clear(); engine.spent.update(make_engine("live").spent)
        else:
            request_cancel(qid)
            if now() - ts > 300: ALERT.send(f"LIVE order (queue row {qid}) has been unfinished for over 5 minutes: check the sidecar", key=("stuck", qid))

def settle():
    for pid, mode, code, asset, ed, d, k, side, cost, shares, fee, ws, rts in db.execute(
            "SELECT id, mode, code, asset, event_date, direction, strike, side, cost, shares, fee, window_start, resolve_ts FROM positions WHERE outcome IS NULL AND status IN ('filled','dry') AND cost>0").fetchall():
        t = now(); win = None; gap_note = ""
        if code == "carry":
            if t < rts + 90: continue
            c = PRICES.close_at(asset, rts - 60)
            if c is None: continue
            win = c > k                                           # the candle that closes at noon ET; Polymarket's own resolution is final
        else:
            we = window_end(ed); PRICES.ensure(asset, ws, min(t, we))
            s = PRICES.touch_state(asset, d, k, ws, min(t, we))
            if s is True: win = False
            elif s is False and t >= we + 120: win = True
            elif s is None:                                        # Binance was offline for part of the day: no trade happened there in those minutes, so the ones it has decide. A win waits 30 minutes, in case the candles are only late
                hit, gap = PRICES.seen_touch(asset, d, k, ws, min(t, we))
                if hit: win = False
                elif t >= we + 1800 and max(PRICES.k[asset], default=0) >= we: win = True      # only once Binance has data from after the day's end
                else: continue
                gap_note = f"\nBinance had no data for {gap} minute(s) of that day, so check this result on polymarket.com."
            else: continue
        pnl = (shares - cost - fee) if win else (-cost - fee)
        db.execute("UPDATE positions SET outcome=?, pnl=?, settled_ts=? WHERE id=?", (1 if win else 0, pnl, int(t), pid)); event("settle", pid=pid, win=win, pnl=pnl)
        msg = f"{mode.upper()} {'WON' if win else 'LOST'}: {SHORT[asset]} {code} {d}{k:g} ({ed}): ${pnl:+,.2f} on ${cost:,.2f}. {summary(mode)}" + gap_note
        if mode == "live" or not win: ALERT.send(msg + ("\nWinning shares turn into cash only after you claim them on polymarket.com." if mode == "live" and win else ""))
        else: log.info(msg)


def latest_tick(books, asset):
    """Newest snapshot time for the asset (both ladders are written with one timestamp per asset per tick)."""
    return max((books.execute("SELECT MAX(ts) FROM books WHERE family=? AND asset=? AND ts<=?", (f, asset, int(now()))).fetchone()[0] or 0) for f in ("hit", "above")) or None

def step(st):
    """One pass: mode and kill checks, unfinished orders, each asset's newest snapshot, settlement, daily summary."""
    books = st["books"]; m = get_mode()
    if m != st["mode"]:
        st["mode"] = m; st["engine"] = make_engine(m); ALERT.send(f"mode changed to {m.upper()}. {summary(m)}"); event("mode", mode=m)
    mode, engine = st["mode"], st["engine"]
    if os.path.exists(a.resume_file):
        try: os.remove(a.resume_file)
        except OSError: pass
        kv_set("halt_reset", now()); db.commit(); ALERT.send("resume file seen: earlier losses no longer hold the trader. It stops again after the next losing trade."); event("resume")
    killed = os.path.exists(a.kill_file)
    if killed: ALERT.send(f"kill file present ({a.kill_file}): no new orders", key="kill", every=6 * 3600)
    sweep_working(engine if mode == "live" else None)
    for asset in ASSETS:
        ts = latest_tick(books, asset)
        if ts is None or ts <= st["last_tick"][asset]:
            if ts is not None and now() - ts > 600: ALERT.send(f"no new {SHORT[asset]} book snapshot for 10 minutes: is the logger running?", key=("stale", asset))
            continue
        st["last_tick"][asset] = ts
        if now() - ts > a.max_tick_age: continue                          # old snapshot (start-up, or the logger was behind): never trade on it
        PRICES.refresh(asset)
        if not PRICES.fresh(asset): ALERT.send(f"{SHORT[asset]}: Binance candles are behind; skipping this minute", key=("candles", asset)); continue
        if MOVES and PRICES.rv(asset, datetime.fromtimestamp(int(now()), NY).date()) is None:
            ALERT.send(f"{SHORT[asset]}: the 30-day volatility cannot be worked out (a daily price is missing), so no touch trade can pass the distance rule", key=("rv", asset), every=6 * 3600)
        cur = books.execute("""SELECT b.family, b.event_date, b.direction, b.strike, b.resolve_ts, b.spot, b.best_bid, b.best_ask, b.bids_json, b.asks_json, m.yes_token, m.no_token, m.created_ts
                               FROM books b JOIN markets m ON m.family=b.family AND m.asset=b.asset AND m.event_date=b.event_date AND m.direction=b.direction AND m.strike=b.strike
                               WHERE b.asset=? AND b.ts=?""", (asset, ts))
        names = [c[0] for c in cur.description]; rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in rows: r["window_start"] = max(midnight(r["event_date"]), r.pop("created_ts") or 0)
        if killed: continue
        auto = a.auto_size and mode == "live"
        if auto:
            n_lost, lost = losses_since_resume(mode)
            if n_lost:
                ALERT.send(f"HALTED after a losing trade ({n_lost} lost, ${lost:+,.2f}). No new live trades until you have reviewed it. To resume: ssh nba-droplet \"touch {a.resume_file}\"", key=("halt", mode), every=12 * 3600)
                report_missed(engine, asset, rows, ts, "halted after a loss"); continue
        elif realised(mode) <= -a.halt_loss:
            ALERT.send(f"HALTED: realised P&L ${realised(mode):+,.2f} is at or below -${a.halt_loss:g}. No new {mode} trades until this is reviewed.", key=("halt", mode), every=12 * 3600); continue
        if mode == "live" and not sidecar_alive():
            ALERT.send("the order sidecar's heartbeat is stale: no live orders are being placed", key="sidecar"); continue
        if auto:
            ac = auto_cap()
            if ac is None:
                ALERT.send("no wallet reading under 5 minutes old: no live orders are being placed (the order sidecar publishes it every minute)", key="no_wallet", every=6 * 3600)
                report_missed(engine, asset, rows, ts, "no wallet reading"); continue
            if ac[0] < a.cap_min:
                # no standing notice (removed 2026-12-21 at Zack's request: it said nothing new); each trade that comes up is reported as MISSED
                report_missed(engine, asset, rows, ts, f"wallet too small: ${ac[1]:,.2f}"); continue
            if abs(ac[0] - st.get("cap_said", -1)) >= 0.05 * max(ac[0], 1): log.info("auto size: $%.2f a trade (wallet $%.2f, free cash $%.2f)", *ac); st["cap_said"] = ac[0]
            engine.cap = ac[0]
            for code_, ed_ in db.execute("SELECT DISTINCT code, event_date FROM positions WHERE mode='live' AND asset=? AND cost>0 AND outcome IS NULL", (asset,)):
                engine.spent[(code_, asset, ed_)] = max(engine.spent.get((code_, asset, ed_), 0.0), engine.cap)
        engine.over.clear()
        for it in engine.candidates(asset, rows, ts):
            if auto and db.execute("SELECT 1 FROM positions WHERE mode='live' AND code=? AND asset=? AND event_date=? AND cost>0 LIMIT 1", (it["code"], it["asset"], it["event_date"])).fetchone():
                engine.fill(it, 0.0); report_second(it); continue       # the size moved up after this rule's trade of the day: still one trade per rule, asset and day
            avail = float("inf") if auto else bankroll_now(mode) - open_cost(mode)      # with automatic size the wallet itself is the limit (the cash check below)
            if it["cost"] > avail + 1e-6:
                engine.fill(it, 0.0); ALERT.send(f"skipped {it['cell']} {it['direction']}{it['strike']:g}: ${it['cost']:.2f} wanted but only ${avail:.2f} of the bankroll is free", key=("bankroll", it["cell"])); continue
            try_order(mode, engine, it)
        if mode == "live":
            for x in list(engine.over):
                if not (auto and a.second_trades): report_second(x); continue
                if filled_today(x) != 1: continue                       # one second trade per rule, asset and day, and only after a real first trade
                engine.spent[x["cap_key"]] = engine.spent.get(x["cap_key"], 0.0) + x["cost"]      # provisional, as candidates() does for a first trade; fill() corrects it
                if x["key"] not in SECOND_SAID: SECOND_SAID.add(x["key"]); event("second_seen", cell=x["cell"], event_date=x["event_date"], direction=x["direction"], strike=x["strike"], price=round(x["best_px"], 4), pct=round(x["pct"], 2), hours=round(x["hours"], 2), moves=None if x["moves"] is None else round(x["moves"], 2), live=True)
                try_order(mode, engine, x)
        engine.over.clear()
    for asset in ASSETS:
        if not PRICES.k[asset]: PRICES.refresh(asset)
    settle()
    # daily summary at 00:10 New York for the event-day that ended at midnight: by then its touch-ladder trades have settled (they settle at 00:02).
    done = ((datetime.fromtimestamp(now(), NY) - timedelta(minutes=10)).date() - timedelta(days=1)).isoformat()
    if kv_get("summary_day") is None: kv_set("summary_day", done)                 # first start: nothing to report yet
    elif kv_get("summary_day") != done:
        ALERT.send(f"daily summary for {done}:\n{day_line('live', done)}\n{day_line('dry', done)}{missed_line(done)}\nto date:\n{summary('live')}\n{summary('dry')}"); kv_set("summary_day", done)
    today = datetime.fromtimestamp(now(), NY).date()
    if today.isoformat() in FED: ALERT.send(f"Fed decision day ({today}): sell-upside takes no trades today", key=("fed", today.isoformat()), every=86400)
    if not any(d > (today + timedelta(days=45)).isoformat() for d in FED):
        ALERT.send("the list of Fed decision days (trader/fed_days.json) ends within 45 days: add the next year's dates", key="fed_list", every=7 * 86400)
    kv_set("heartbeat", iso())

def start():
    mode = get_mode()
    st = dict(mode=mode, engine=make_engine(mode), last_tick={s: 0 for s in ASSETS}, books=sqlite3.connect(f"file:{a.books}?mode=ro", uri=True, timeout=30))
    today = datetime.fromtimestamp(now(), NY).date().isoformat(); nxt = min((d for d in FED if d >= today), default=None)
    ac = auto_cap() if a.auto_size else None
    sizing = (f"AUTOMATIC SIZE in live mode: {a.share:.0%} of the wallet / {a.slots} a trade, at most ${a.cap_max:g}" + ("; SECOND TRADES are ordered (one per rule, asset and day, from free cash)" if a.second_trades else "") + (f" (now ${ac[0]:.2f} a trade on a wallet of ${ac[1]:,.2f})" if ac else " (no wallet reading yet)") + f"; stops after any losing trade; dry mode ${a.cap:g} a trade"
              if a.auto_size else f"cap ${a.cap:g} per rule per asset per day, bankroll ${a.bankroll:g}{' + realised profit (now $%.2f)' % bankroll_now(mode) if a.compound else ''}, halt at -${a.halt_loss:g}")
    ALERT.send(f"started in {mode.upper()} mode: v1, {sizing}; "
               f"sell-upside stands down on Fed decision days (next: {nxt or 'none listed'}); rules on: {', '.join(sorted(RULES))}" + (f"; OFF: {', '.join(OFF)}" if OFF else "") + (f"; touch levels at least {MOVES:g} typical moves away" + "".join(f", {WEEKDAYS[k]} {v:g}" for k, v in sorted(DAYM[0].items())) if MOVES else "") + f".\n{summary('live')}\n{summary('dry')}")
    return st

def main():
    st = start()
    while True:
        try: step(st)
        except Exception as e:
            log.exception("loop error"); ALERT.send(f"error in the trader loop: {type(e).__name__}: {e}", key=("err", type(e).__name__))
        time.sleep(5)

if __name__ == "__main__":
    main()
