#!/usr/bin/env python3
"""updown_trader.py — trades the 4-hour "Up or Down" rule (BTC, ETH; with --coins also SOL and XRP) with its own switch, stake and halt. Separate from live_trader.py on purpose:
nothing here changes or restarts the trader of the daily "hit" ladders.

    python trader/updown_trader.py --rule price --coins btc,eth,sol,xrp --size 10 --stop-drop 60      # as crypto-updown-trader.service runs it
    python trader/updown_trader.py --status               # print the ledger and exit

TWO RULES, chosen with --rule. Both: 30-120 minutes left in a window, buy the side that is ahead, one trade per window, held to the end.
--rule price (live from 2026-12-31 at Zack's decision) is c78's rule P, frozen 2026-12-30 (research/scripts/c78_updown_two_paper.py; seven months of history in c81): the chance that the
leader still loses is estimated from its lead and the time left (risk() below, fitted on 2020-24 candles); buy when it is on offer at 1 - 2 x that risk or less, 60c to 99c, with a lead of
0.3+ typical moves on both measures. Traded as it is here, with the last look, it lost about one trade in 17 over seven months (c83), so it does NOT stop after each loss: it stops once it is
--stop-drop dollars below its high point since the last start or resume (c82). If the best offer is under 60c it does not trade: the market disagrees too much with the estimate.
--rule lead is the first live rule, c62's, frozen 2026-12-23 (research/scripts/c62_updown_paper.py): buy when the lead
is at least 1.5 typical moves for the time left on BOTH the 30-day and the last-240-minutes volatility, at 0.975 or less, the first
minute that qualifies. The lead is measured on Binance minutes from (high+low+close)/3 of the minute before the window opened.
LIVE only while --mode-file contains the word live (its own file, not live_trader's); anything else is DRY: the same steps, nothing sent.
    echo live > /root/crypto-bot/data/trader_mode_updown      # go
    rm /root/crypto-bot/data/trader_mode_updown               # back to dry (open positions are still settled)
    touch /root/crypto-bot/KILL_CRYPTO                        # stops new orders of BOTH traders, here and in the order sidecar
SOL and XRP (from January 2027, price rule only) follow the same rule with nothing refitted: 513 trades over seven months, 17 lost (c89). Their order books come from the second logger's file (--books-more),
which also holds daily windows: only family updown4h is read. The stop counts all coins together; with four coins the deepest fall in those months was $49 at $10 a trade, hence $60.
SAFEGUARDS: --size $ a trade; at most one filled trade per coin and window; after a stop (rule lead: ANY losing live trade; rule price: --stop-drop
dollars below its high point) nothing is ordered until --resume-file is touched; an order is
sent only if the wallet's last reading (under 5 minutes old) covers it; last look: Binance's price and Polymarket's book are read again just before each
order; no order without a complete 30 days of minutes, a fresh book snapshot and a live order sidecar. At most --tries orders per window.
Orders go into the same queue as live_trader's (clob_orders in trader.sqlite) and the same sidecar signs and posts them; this program never sees the key.
Positions are kept in their own table, ud_positions. They settle on POLYMARKET'S recorded result (these markets settle on Chainlink, not on Binance).
Winning shares become cash only when they are claimed on polymarket.com.
"""
import argparse, json, logging, math, os, sqlite3, sys, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trader import queue_schema
NY = ZoneInfo("America/New_York"); log = logging.getLogger("updown"); SYMBOL = {"btc": "BTCUSDT", "eth": "ETHUSDT", "sol": "SOLUSDT", "xrp": "XRPUSDT"}; MORE = ("sol", "xrp"); STRATEGY = "crypto_updown4h"
KLINES = "https://data-api.binance.vision/api/v3/klines"; TICKER = "https://data-api.binance.vision/api/v3/ticker/price"; CLOB_BOOK = "https://clob.polymarket.com/book"; GAMMA = "https://gamma-api.polymarket.com/events"
RISK = [-1.582734, -0.291154, -0.283241, -0.167624, -1.170186, -0.170716, -0.339977, 0.278742, -0.019051]      # c62's loss model, fitted on 2020-24 candles, frozen
PRICE = dict(k=2.0, look_k=1.75, lead=0.3, floor=0.60, top=0.99)      # rule price: pay up to 1 - k x risk; the last look allows 1 - look_k x risk on the fresh price, for ordinary jitter in those seconds
TERMINAL = ("filled", "partially_filled", "canceled", "rejected", "expired"); MONTH = 43200
def parser():
    ap = argparse.ArgumentParser(); D = "/root/crypto-bot/data/"
    ap.add_argument("--books", default=D + "books_updown.sqlite"); ap.add_argument("--books-more", default=D + "books_updown_more.sqlite", help="order books of SOL and XRP"); ap.add_argument("--coins", default="btc,eth"); ap.add_argument("--db", default=D + "trader.sqlite"); ap.add_argument("--mode-file", default=D + "trader_mode_updown"); ap.add_argument("--kill-file", default="/root/crypto-bot/KILL_CRYPTO")
    ap.add_argument("--resume-file", default="/root/crypto-bot/RESUME_UPDOWN"); ap.add_argument("--lark", default=os.path.expanduser("~/.config/crypto_trader/lark.json")); ap.add_argument("--size", type=float, default=10, help="$ a trade")
    ap.add_argument("--rule", choices=("lead", "price"), default="lead"); ap.add_argument("--stop-drop", type=float, default=40, help="rule price: stop once this many $ below the high point since the last start or resume")
    ap.add_argument("--k", type=float, default=1.5); ap.add_argument("--limit", type=float, default=0.975); ap.add_argument("--left", type=float, nargs=2, default=(30, 120)); ap.add_argument("--look-slack", type=float, default=0.25); ap.add_argument("--look-drop", type=float, default=0.03)
    ap.add_argument("--fill-wait", type=float, default=8); ap.add_argument("--max-tick-age", type=float, default=90); ap.add_argument("--tries", type=int, default=3); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--status", action="store_true"); return ap
now = lambda: time.time()
iso = lambda: datetime.fromtimestamp(now(), timezone.utc).isoformat(timespec="seconds")
age = lambda s: now() - datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

def risk(z30, z4, t0, left):
    """The chance that the side now ahead loses: c62's frozen model, from its lead in typical moves on both measures, the window's start and the minutes left."""
    ny = datetime.fromtimestamp(t0, NY); z30, z4 = min(max(z30, .02), 12), min(max(z4, .02), 12); v = (1, math.log(z30), math.log(z4), z30, z4, float(ny.weekday() >= 5), float(ny.hour == 20), math.log(left), math.log(left) ** 2)
    return 1 / (1 + math.exp(-sum(c * x for c, x in zip(RISK, v))))

class Lark:
    def __init__(s, path): s.path, s.tok, s.t, s.last = path, None, 0, {}
    def send(s, text, key=None, every=3600):
        log.info("ALERT %s", text.replace("\n", " | "))
        if key is not None:
            if now() - s.last.get(key, 0) < every: return
            s.last[key] = now()
        if not os.path.exists(s.path): return
        try:
            c = json.load(open(s.path)); base = c.get("base_url", "https://open.feishu.cn").rstrip("/"); kind = next(k for k in ("open_id", "user_id", "email") if c.get(k))
            if s.tok is None or now() - s.t > 5400:
                r = requests.post(base + "/open-apis/auth/v3/tenant_access_token/internal", json={"app_id": c["app_id"], "app_secret": c["app_secret"]}, timeout=20).json()
                if r.get("code", 0) != 0: raise RuntimeError(f"auth code={r.get('code')}")
                s.tok, s.t = r["tenant_access_token"], now()
            j = requests.post(base + f"/open-apis/im/v1/messages?receive_id_type={kind}", headers={"Authorization": "Bearer " + s.tok}, json={"receive_id": c[kind], "msg_type": "text", "content": json.dumps({"text": "[4-hour trader] " + text})}, timeout=20).json()
            if j.get("code", 0) != 0: raise RuntimeError(f"send code={j.get('code')} msg={j.get('msg')}")
        except Exception as e: log.warning("lark alert failed: %s", e)

class Minutes:
    """The last 30 days of finished Binance minutes per coin: {open time: (close, (high+low+close)/3)}."""
    def __init__(s): s.k = {x: {} for x in SYMBOL}
    def fetch(s, coin, start):
        for i in range(3):
            try:
                r = requests.get(KLINES, params={"symbol": SYMBOL[coin], "interval": "1m", "startTime": int(start) * 1000, "limit": 1000}, timeout=15); r.raise_for_status(); return [(int(x[0]) // 1000, float(x[2]), float(x[3]), float(x[4])) for x in r.json()]
            except (requests.RequestException, ValueError):
                if i == 2: raise
                time.sleep(2)
    def refresh(s, coin):
        k = s.k[coin]; last = int(now()) // 60 * 60 - 60; t = max(k) + 60 if k else last - (MONTH + 10) * 60
        while t <= last:
            rows = [r for r in s.fetch(coin, t) if r[0] <= last]
            if not rows: break
            for o, h, l, c in rows: k[o] = (c, (h + l + c) / 3)
            t = rows[-1][0] + 60
        if len(k) > MONTH + 1500:
            for o in [o for o in k if o < last - (MONTH + 10) * 60]: del k[o]
    def vols(s, coin, m):
        """(30-day, 240-minute) volatility of one minute, from the finished minutes up to the one that opened at m. None if too many are missing (as c62: gaps of up to 2 minutes are carried)."""
        k = s.k[coin]; p = None; gap = 0; tot = n = tot4 = n4 = 0.0; cut = m - 239 * 60
        for o in range(m - MONTH * 60, m + 60, 60):
            v = k.get(o)
            if v is None: gap += 1; c = p if gap <= 2 else None
            else: gap = 0; c = v[0]
            if c is not None and p is not None:
                x = math.log(c / p) ** 2 if o > m - MONTH * 60 else None
                if x is not None:
                    tot += x; n += 1
                    if o >= cut: tot4 += x; n4 += 1
            p = c
        return (math.sqrt(tot / n), math.sqrt(tot4 / n4)) if n >= 0.98 * MONTH and n4 >= 200 and tot > 0 and tot4 > 0 else None
    def lead(s, coin, t0, t1, t, spot=None):
        """-> dict(up, z30, z4, left, pct, px, ref) at minute mark t, or None. spot: use this price instead of the last finished minute (the last look)."""
        ref = s.k[coin].get(int(t0) - 60); m = int(t) // 60 * 60 - 60; cur = s.k[coin].get(m); L = (t1 - (t if spot else int(t) // 60 * 60)) / 60
        if ref is None or cur is None or L <= 0: return None
        v = s.vols(coin, m); px = spot or cur[0]; mv = math.log(px / ref[1])
        if v is None or mv == 0: return None
        return dict(up=mv > 0, z30=abs(mv) / (v[0] * math.sqrt(L)), z4=abs(mv) / (v[1] * math.sqrt(L)), left=L, pct=abs(mv) * 100, px=px, ref=ref[1])

SCHEMA = """
CREATE TABLE IF NOT EXISTS ud_positions(id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, asset TEXT, t0 INTEGER, t1 INTEGER, side TEXT, token TEXT, entry_ts INTEGER, spot REAL, ref REAL, pct REAL, mv30 REAL, mv4 REAL, min_left REAL,
    want_cost REAL, want_shares REAL, limit_px REAL, queue_id INTEGER, status TEXT, cost REAL DEFAULT 0, shares REAL DEFAULT 0, avg_px REAL, fee REAL DEFAULT 0, outcome INTEGER, pnl REAL, settled_ts INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS ud_events(ts TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""
class Trader:
    def __init__(s, a):
        s.a = a; s.px = Minutes(); s.lark = Lark(a.lark); s.db = sqlite3.connect(a.db, timeout=30, isolation_level=None); s.db.execute("PRAGMA journal_mode=WAL"); s.db.execute("PRAGMA busy_timeout=30000")
        for q in queue_schema.ALL: s.db.executescript(q)
        s.db.executescript(SCHEMA); have = [x[1] for x in s.db.execute("PRAGMA table_info(ud_positions)")]
        for c, ty in (("rule", "TEXT"), ("risk", "REAL")):
            if c not in have: s.db.execute(f"ALTER TABLE ud_positions ADD COLUMN {c} {ty}")
        s.mode = s.get_mode(); s.said = set(); s.last = {x: 0 for x in SYMBOL}; s.asked = {}; s.books = s.more = None; s.coins = [c for c in a.coins.split(",") if c]; bad = [c for c in s.coins if c not in SYMBOL or (c in MORE and a.rule != "price")]
        if bad or not s.coins: raise SystemExit(f"--coins {a.coins}: unknown, empty, or SOL/XRP without --rule price")
        s.names = ", ".join(c.upper() for c in s.coins)
    # ---- small helpers
    def get_mode(s):
        try: return "live" if open(s.a.mode_file).read().strip().lower() == "live" else "dry"
        except OSError: return "dry"
    def kv(s, k, v=None):
        if v is not None: s.db.execute("INSERT INTO kv VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, str(v))); return v
        r = s.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone(); return r[0] if r else None
    def event(s, kind, **d): s.db.execute("INSERT INTO ud_events VALUES (?,?,?)", (iso(), kind, json.dumps(d, default=str)))
    def once(s, kind, coin, t0, text, **d):
        if (kind, coin, t0) in s.said: return
        s.said.add((kind, coin, t0)); s.event(kind, asset=coin, t0=t0, why=text, **d); s.lark.send(text)
    def summary(s, mode):
        n, w, l, st, p = s.db.execute("SELECT COUNT(*), SUM(outcome=1), SUM(outcome=0), COALESCE(SUM(cost),0), COALESCE(SUM(pnl),0) FROM ud_positions WHERE mode=? AND cost>0 AND outcome IS NOT NULL", (mode,)).fetchone(); o = s.db.execute("SELECT COUNT(*) FROM ud_positions WHERE mode=? AND cost>0 AND outcome IS NULL", (mode,)).fetchone()[0]
        return f"{mode.upper()} to date: {n} settled ({w or 0} won, {l or 0} lost), staked ${st:,.2f}, net ${p:+,.2f}; open {o}"
    def losses(s): return s.db.execute("SELECT COUNT(*), COALESCE(SUM(pnl),0) FROM ud_positions WHERE mode='live' AND outcome=0 AND settled_ts > ?", (float(s.kv("ud_halt_reset") or 0),)).fetchone()
    def drop(s):
        """Rule price: (dollars below the high point, result) of the live trades settled since the last resume; the high point starts at 0."""
        c = hi = 0.0
        for (p,) in s.db.execute("SELECT pnl FROM ud_positions WHERE mode='live' AND rule='price' AND outcome IS NOT NULL AND settled_ts > ? ORDER BY settled_ts, id", (float(s.kv("ud_halt_reset") or 0),)): c += p; hi = max(hi, c)
        return hi - c, c
    def stopped(s):
        """The reason nothing may be ordered after losses, or None."""
        if s.a.rule == "lead": return "stopped after a loss" if s.losses()[0] else None
        return f"stopped: ${s.drop()[0]:.2f} below its high point" if s.drop()[0] >= s.a.stop_drop - 1e-9 else None
    def sidecar(s):
        try: return age(s.db.execute("SELECT last_ts FROM clob_executor_heartbeat WHERE id=1").fetchone()[0]) < 30
        except Exception: return False
    def cash(s):
        """Free cash at the sidecar's last reading, less this trader's own orders since then; None without a reading under 5 minutes old."""
        try: bal, ts = s.db.execute("SELECT balance_usd, ts FROM clob_wallet_cash WHERE id=1").fetchone(); g = age(ts)
        except Exception: return None
        if not -5 <= g <= 300: return None
        return bal - s.db.execute("SELECT COALESCE(SUM(CASE WHEN status='working' THEN want_cost ELSE cost END),0) FROM ud_positions WHERE mode='live' AND outcome IS NULL AND entry_ts > ?", (now() - g - 20,)).fetchone()[0]
    def spot(s, coin): return float(requests.get(TICKER, params={"symbol": SYMBOL[coin]}, timeout=5).json()["price"])
    def ask(s, token):
        r = requests.get(CLOB_BOOK, params={"token_id": token}, timeout=5); r.raise_for_status(); v = [float(x["price"]) for x in r.json().get("asks", []) if float(x.get("size", 0)) > 0]; return min(v) if v else None
    def result(s, coin, t0):
        """1 = Up won, 0 = Down won, None = Polymarket has not settled it yet."""
        r = requests.get(GAMMA, params={"slug": f"{coin}-updown-4h-{t0}"}, timeout=15); r.raise_for_status(); ev = r.json(); j = lambda v: json.loads(v) if isinstance(v, str) else (v or [])
        if not ev: return None
        m = ev[0]["markets"][0]; o, p = j(m.get("outcomes")), j(m.get("outcomePrices"))
        if not m.get("closed") or "Up" not in o or len(p) != 2: return None
        u = float(p[o.index("Up")]); return 1 if u > 0.99 else 0 if u < 0.01 else None
    # ---- the rule
    def top(s, g, t0, k=None):
        """The most the rule pays for this lead, and the risk behind it. None = no trade at any price."""
        if s.a.rule == "lead": return s.a.limit, None
        x = risk(g["z30"], g["z4"], t0, g["left"]); m = min(PRICE["top"], 1 - (k or PRICE["k"]) * x); return (m if m >= PRICE["floor"] else None), x
    def plan(s, levels, limit):
        """Walk the offers up to the limit -> (cost, shares, deepest price needed)."""
        c = sh = lim = 0.0
        if s.a.rule == "price" and (not levels or levels[0][0] < PRICE["floor"]): return c, sh, lim      # an order would fill at the cheapest offer first
        for p, z in levels:
            if p > limit + 1e-9 or p <= 0.5: continue
            u = min(p * z, s.a.size - c)
            if u <= 1e-9: break
            c += u; sh += u / p; lim = p
        return c, sh, round(lim, 4)
    def passes(s, g, slack=0.0):
        if s.a.rule == "price": return g is not None and min(g["z30"], g["z4"]) >= PRICE["lead"]
        return g is not None and g["z30"] >= s.a.k - slack and g["z4"] >= s.a.k - slack
    def look(s, coin, side, token, t0, t1, best, lim):
        try: sp = s.spot(coin); ask = s.ask(token)
        except Exception as e: return False, f"could not read the price or the book ({type(e).__name__})"
        g = s.px.lead(coin, t0, t1, now(), spot=sp)
        if g is None or g["up"] != (side == "Up") or not s.passes(g, s.a.look_slack): return False, "the lead shrank: now " + (f"{g['z30']:.2f} and {g['z4']:.2f} typical moves" + ("" if g["up"] == (side == "Up") else " the OTHER way") if g else "unreadable")
        if ask is None: return False, "nothing is on offer now"
        if s.a.rule == "price":
            m, x = s.top(g, t0, PRICE["look_k"])
            if m is None or ask > m + 1e-9: return False, f"the risk went up: now {x * 100:.1f}%, too much for a price of {ask:.3f}"
        if ask > lim + 1e-9: return False, f"the price moved away: now {ask:.3f}, above the order's limit {lim:.3f}"
        if ask < best - s.a.look_drop - 1e-9: return False, f"the price dropped suddenly: {ask:.3f} against {best:.3f} a moment ago"
        return True, ""
    def consider(s, coin, blocked):
        a = s.a; r = (s.more if coin in MORE else s.books).execute("SELECT b.ts, b.t0, b.t1, b.bids_json, b.asks_json, m.up_token, m.down_token FROM books b JOIN markets m ON m.family=b.family AND m.asset=b.asset AND m.t0=b.t0 WHERE b.asset=? AND b.family='updown4h' ORDER BY b.ts DESC LIMIT 1", (coin,)).fetchone()
        if r is None or r[0] <= s.last[coin]: return
        ts, t0, t1, bids, asks, up_t, dn_t = r; s.last[coin] = ts; t = now(); left = (t1 - int(t) // 60 * 60) / 60
        if t - ts > a.max_tick_age or not a.left[0] <= left <= a.left[1]: return
        if s.db.execute("SELECT 1 FROM ud_positions WHERE mode=? AND asset=? AND t0=? AND (cost>0 OR status='working')", (s.mode, coin, t0)).fetchone(): return
        s.px.refresh(coin); g = s.px.lead(coin, t0, t1, t)
        if g is None:
            k = s.px.k[coin]; m = int(t) // 60 * 60 - 60; r0 = k.get(int(t0) - 60)
            if r0 and m in k and k[m][0] == r0[1] and s.px.vols(coin, m): return      # exactly at the opening price: nobody is ahead (happens with SOL and XRP, whose prices move in larger steps)
            s.lark.send(f"{coin.upper()}: Binance minutes are missing, so the rule cannot be worked out", key=("gap", coin)); return
        if not s.passes(g): return
        side = "Up" if g["up"] else "Down"; token = up_t if g["up"] else dn_t; lv = sorted((float(p), float(z)) for p, z in json.loads(asks)) if g["up"] else sorted((round(1 - float(p), 4), float(z)) for p, z in json.loads(bids)); top, x = s.top(g, t0)
        if top is None: return
        cost, sh, lim = s.plan(lv, top)
        if cost <= 0: return
        size = math.floor(min(sh, cost / lim) * 100 + 1e-9) / 100
        if size < 5: return                                       # Polymarket's minimum order; a deeper book may come
        best = lv[0][0]; name = f"{coin.upper()} {side}, window {datetime.fromtimestamp(t0, NY):%m-%d %H:%M} New York"; info = f"{name}: {g['pct']:.2f}% ahead, {g['z30']:.2f} and {g['z4']:.2f} typical moves, {g['left']:.0f} min left, at {best:.3f}" + ("" if x is None else f" (risk {x * 100:.1f}%, pays up to {top:.3f})")
        d = dict(side=side, price=best, mv30=round(g["z30"], 2), mv4=round(g["z4"], 2), left=round(g["left"]), risk=None if x is None else round(x, 4))
        if blocked: s.once("missed", coin, t0, f"MISSED ({blocked}): {info}. Not ordered.", **d); return
        if s.mode == "live":
            if s.db.execute("SELECT COUNT(*) FROM ud_positions WHERE mode='live' AND asset=? AND t0=?", (coin, t0)).fetchone()[0] >= a.tries: s.once("tries", coin, t0, f"gave up on {name}: {a.tries} orders did not fill"); return
            c = s.cash()
            if c is None: s.once("missed", coin, t0, f"MISSED (no wallet reading under 5 minutes old): {info}. Not ordered.", **d); return
            if size * lim * 1.002 > c: s.once("missed", coin, t0, f"MISSED (not enough free cash: ${max(c, 0):.2f}): {info}. It will be ordered if cash arrives while it still qualifies.", **d); return
            ok, why = s.look(coin, side, token, t0, t1, best, lim)
            if not ok: s.once("last_look_stop", coin, t0, f"LAST LOOK stopped an order: {name} - {why}. The rule is run again next minute.", **d); return
        cols = "mode, asset, t0, t1, side, token, entry_ts, spot, ref, pct, mv30, mv4, min_left, want_cost, want_shares, limit_px, rule, risk"; v = (s.mode, coin, t0, t1, side, token, int(t), g["px"], g["ref"], g["pct"], g["z30"], g["z4"], g["left"], cost, size, lim, a.rule, x)
        if s.mode == "dry":
            p = cost / sh; s.db.execute(f"INSERT INTO ud_positions({cols}, status, cost, shares, avg_px, fee) VALUES ({','.join('?' * 18)}, 'dry', ?, ?, ?, ?)", v + (cost, sh, p, sh * a.fee_rate * p * (1 - p))); log.info("DRY would buy %s: $%.2f", info, cost); return
        q = s.db.execute("INSERT INTO clob_orders(espn_game_id, strategy_name, tier, side, token_id, price, size, order_type, expires_at, intent_ts, status) VALUES (?, ?, NULL, 'buy', ?, ?, ?, 'GTC', NULL, ?, 'pending')", (f"updown4h:{coin}:{t0}:{side}", STRATEGY, token, lim, size, iso())).lastrowid
        pid = s.db.execute(f"INSERT INTO ud_positions({cols}, queue_id, status) VALUES ({','.join('?' * 18)}, ?, 'working')", v + (q,)).lastrowid; log.info("LIVE order queued %s: %.2f shares at limit %.4f, queue row %s", info, size, lim, q)
        row = s.wait(q, a.fill_wait)
        if row is None: s.cancel(q); row = s.wait(q, 10)
        if row is None: s.lark.send(f"order still open after a cancel request: {name}, queue row {q}. Checked again every few seconds."); return
        s.book(pid, row)
    # ---- orders
    def row(s, q): return s.db.execute("SELECT status, COALESCE(filled_size,0), avg_fill_price, COALESCE(fees_paid,0), error_msg FROM clob_orders WHERE id=?", (q,)).fetchone()
    def cancel(s, q): s.db.execute("UPDATE clob_orders SET status='cancel_requested' WHERE id=? AND status IN ('posted','partially_filled')", (q,))
    def wait(s, q, secs):
        t = now()
        while now() - t < secs:
            r = s.row(q)
            if r and r[0] in TERMINAL: return r
            time.sleep(0.25)
        return None
    def book(s, pid, r):
        st, n, p, fee, err = r; coin, t0, side, lim, want = s.db.execute("SELECT asset, t0, side, limit_px, want_cost FROM ud_positions WHERE id=?", (pid,)).fetchone(); name = f"{coin.upper()} {side}, window {datetime.fromtimestamp(t0, NY):%m-%d %H:%M} New York"
        if n > 0 and not p: p = lim; fee = fee or n * s.a.fee_rate * p * (1 - p); err = "fill price not reported: booked at the limit"
        s.db.execute("UPDATE ud_positions SET status=?, cost=?, shares=?, avg_px=?, fee=?, note=? WHERE id=?", ("filled" if n > 0 else "none", n * (p or 0), n, p, fee, (err or st)[:300], pid)); s.event("fill", pid=pid, status=st, filled=n, avg=p, err=err)
        s.lark.send(f"LIVE order filled: {name}: ${n * p:,.2f} at {p:.4f} (wanted ${want:,.2f})" if n > 0 else f"LIVE order not filled: {name}: {st}{' - ' + err if err else ''}")
    def sweep(s):
        for pid, q, ts in s.db.execute("SELECT id, queue_id, entry_ts FROM ud_positions WHERE status='working'").fetchall():
            r = s.row(q)
            if r and r[0] in TERMINAL: s.book(pid, r)
            else:
                s.cancel(q)
                if now() - ts > 300: s.lark.send(f"order (queue row {q}) has been unfinished for over 5 minutes: check the sidecar", key=("stuck", q))
    def settle(s):
        for pid, mode, coin, t0, t1, side, cost, sh, fee in s.db.execute("SELECT id, mode, asset, t0, t1, side, cost, shares, fee FROM ud_positions WHERE outcome IS NULL AND status IN ('filled','dry') AND cost>0 AND t1 < ?", (now() - 60,)).fetchall():
            if now() - s.asked.get(pid, 0) < 60: continue
            s.asked[pid] = now()
            try: u = s.result(coin, t0)
            except Exception as e: log.warning("result %s %s: %s", coin, t0, e); u = None
            if u is None:
                if now() - t1 > 7200 and mode == "live": s.lark.send(f"{coin.upper()} window {datetime.fromtimestamp(t0, NY):%m-%d %H:%M}: Polymarket has not published a result 2 hours after the end", key=("late", pid), every=6 * 3600)
                continue
            win = int(u == (side == "Up")); pnl = (sh if win else 0.0) - cost - fee; s.db.execute("UPDATE ud_positions SET outcome=?, pnl=?, settled_ts=? WHERE id=?", (win, pnl, int(now()), pid)); m = f"{mode.upper()} {'WON' if win else 'LOST'}: {coin.upper()} {side}, window {datetime.fromtimestamp(t0, NY):%m-%d %H:%M} New York: ${pnl:+,.2f} on ${cost:,.2f}. {s.summary(mode)}"
            if mode == "live": s.lark.send(m + ("\nClaim the winnings on polymarket.com to turn them into cash." if win else s.after_loss()))
            else: log.info(m)
    def after_loss(s):
        how = f"To resume: ssh nba-droplet \"touch {s.a.resume_file}\""
        if s.a.rule == "lead": return "\nSTOPPED after this loss. " + how
        d, c = s.drop(); return f"\nSTOPPED: it is ${d:.2f} below its high point (the limit is ${s.a.stop_drop:g}). Look at it before restarting. {how}" if s.stopped() else f"\nStill trading: ${d:.2f} below its high point; it stops at ${s.a.stop_drop:g}. A loss like this is expected about every {'three' if len(s.coins) > 2 else 'five'} days."
    def logged_now(s, coin):
        """SOL and XRP are only logged in the last 150 minutes of a window: silence before that is normal."""
        if coin not in MORE: return True
        d = datetime.fromtimestamp(now(), NY); return 240 - (d.hour % 4 * 60 + d.minute) < 130
    # ---- one pass
    def step(s):
        a = s.a; m = s.get_mode()
        if m != s.mode: s.mode = m; s.said.clear(); s.lark.send(f"mode changed to {m.upper()}, ${a.size:g} a trade. {s.summary(m)}")
        if os.path.exists(a.resume_file):
            try: os.remove(a.resume_file)
            except OSError: pass
            s.kv("ud_halt_reset", now()); s.said.clear(); s.lark.send("resume file seen: trading again. " + ("It stops after the next losing trade." if a.rule == "lead" else f"It stops once it is ${a.stop_drop:g} below its high point from here."))
        s.sweep(); s.settle(); blocked = None
        if os.path.exists(a.kill_file): return
        if s.mode == "live":
            blocked = s.stopped()
            if blocked is None and not s.sidecar(): blocked = "the order sidecar is not responding"
        if s.books is None: s.books = sqlite3.connect(f"file:{a.books}?mode=ro", uri=True, timeout=30)
        for coin in s.coins:
            try:
                if coin in MORE and s.more is None: s.more = sqlite3.connect(f"file:{a.books_more}?mode=ro", uri=True, timeout=30)
                s.consider(coin, blocked)
            except sqlite3.Error as e:                              # one logger's file must not stop the other coins
                if coin not in MORE: raise
                log.warning("books of %s: %s", coin, e); s.lark.send(f"{coin.upper()}: its order books cannot be read ({e}); the other coins go on", key=("books", coin), every=6 * 3600); continue
            if s.last[coin] and now() - s.last[coin] > 900 and s.logged_now(coin): s.lark.send(f"no new {coin.upper()} 4-hour book snapshot for 15 minutes: is crypto-updown-{'more-' if coin in MORE else ''}logger running?", key=("stale", coin), every=6 * 3600)
        s.kv("ud_heartbeat", iso())
def main():
    a = parser().parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); T = Trader(a)
    if a.status:
        for m in ("live", "dry"): print(T.summary(m))
        for r in T.db.execute("SELECT mode, asset, datetime(t0,'unixepoch'), side, status, ROUND(cost,2), avg_px, outcome, ROUND(pnl,2), note FROM ud_positions ORDER BY id DESC LIMIT 20"): print(r)
        return
    for c in T.coins: T.px.refresh(c)
    T.lark.send(f"started in {T.mode.upper()} mode: 4-hour Up or Down, {T.names}, ${a.size:g} a trade, {a.left[0]:g}-{a.left[1]:g} min left, " + (f"lead {a.k:g}+ typical moves on both measures, {a.limit:g} or less; stops after any losing trade" if a.rule == "lead" else f"PRICE RULE: buys the leading side at 1 - {PRICE['k']:g} x its estimated risk or less, {PRICE['floor']:g} to {PRICE['top']:g}; stops ${a.stop_drop:g} below its high point (now ${T.drop()[0]:.2f} below)") + f". Minutes loaded: {', '.join(f'{c.upper()} {len(T.px.k[c]):,}' for c in T.coins)}.\n{T.summary('live')}")
    while True:
        try: T.step()
        except Exception as e: log.exception("loop error"); T.lark.send(f"error in the loop: {type(e).__name__}: {e}", key=("err", type(e).__name__))
        time.sleep(5)
if __name__ == "__main__": main()
