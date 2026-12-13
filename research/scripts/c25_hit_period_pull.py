#!/usr/bin/env python3
"""c25_hit_period_pull.py — backfill Polymarket's WEEKLY and MONTHLY one-touch ladders ("What price will Bitcoin hit November 23-29?",
"What price will Bitcoin hit in November?"): markets, outcomes, taker fills, and the 1-minute candles to check the touch rule.

    python research/scripts/c25_hit_period_pull.py --asset bitcoin  --period weekly  [--months 14]
    python research/scripts/c25_hit_period_pull.py --asset bitcoin  --period monthly
    python research/scripts/c25_hit_period_pull.py --asset ethereum --period weekly      (and monthly)
    python research/scripts/c25_hit_period_pull.py --asset solana   --period monthly --page   (also xrp, dogecoin; added 2026-12-13 for c47.
                                                                 --page finds the events by their names if the series lookup has none)

Output: research/data/<btc|eth>_hit_<weekly|monthly>.duckdb
  events(slug PK, title, period_start, period_end, created_at, closed, volume, n_markets)
  markets(market_id PK, event_slug, question, direction, strike, condition_id, yes_token, no_token, window_start, window_end,
          outcome, volume, created_at, closed)            window_start = later of the event's start and the market's own creation
  fills(condition_id, ts, price, size, side, token, outcome_label, wallet, tx)      taker fills, Data API v2
  klines(open_ts PK, open, high, low, close, volume)      copied from census_<a>.duckdb where it has them, topped up from Binance
  pulls(condition_id PK, pulled_ts, complete)             a market is refetched until it has been pulled once after it ended

Events are found through Polymarket's series "<asset>-hit-price-<weekly|monthly>": first by asking for the series itself, and if
that gives nothing, by paging the crypto tag month by month (largest events first) and keeping the events of that series.
Events longer than --max-days (default 45: this drops the year-long "hit before 2027" ladder, which sits in the monthly series)
are skipped unless --include-long. Rerun the same command to refresh: finished markets are not fetched again.
Ends with the touch-rule check: outcome "↑ X" should be Yes exactly when some Binance 1m HIGH >= X inside the window ("↓ X": LOW <= X).
"""
import argparse, json, os, re, time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import duckdb, pandas as pd, requests

GAMMA = "https://gamma-api.polymarket.com"; DATA = "https://data-api.polymarket.com"
BINANCE = "https://data-api.binance.vision/api/v3/klines"
NY = ZoneInfo("America/New_York"); NUM_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*([kKmM]\b)?")
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
S = requests.Session(); S.headers["User-Agent"] = "c25-hit-period-pull/0.1"
PRE = {"ethereum": "eth", "bitcoin": "btc", "solana": "sol", "xrp": "xrp", "dogecoin": "doge"}
SYMBOL = {"ethereum": "ETHUSDT", "bitcoin": "BTCUSDT", "solana": "SOLUSDT", "xrp": "XRPUSDT", "dogecoin": "DOGEUSDT"}


def get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429: time.sleep(2 + 2 * i); continue
            r.raise_for_status(); return r.json()
        except Exception:
            if i == tries - 1: raise
            time.sleep(1 + i)


def parse(m):
    title = (m.get("groupItemTitle") or "").strip()
    for text in (title, m.get("question") or ""):
        t = text.lower()
        d = "↑" if ("↑" in text or "reach" in t or "rise to" in t) else ("↓" if ("↓" in text or "dip" in t or "fall to" in t or "drop to" in t) else None)
        mm = NUM_RE.search(text.replace("$", ""))
        if d and mm:                                       # 2025 listings write "$93k"; later ones "$93,000"
            mult = {"k": 1e3, "m": 1e6}.get((mm.group(2) or "").lower(), 1.0)
            return d, float(mm.group(1).replace(",", "")) * mult
    return None


def iso_ts(s):
    try: return int(datetime.fromisoformat((s or "").replace("Z", "+00:00")).timestamp())
    except Exception: return None


def series_of(ev):
    s = ev.get("series")
    return (s[0].get("slug") if isinstance(s, list) and s else None) or ev.get("seriesSlug")


def in_family(ev, series, asset, period):
    """True if the event belongs to the ladder: tagged with the series, or its slug has the ladder's wording (a few are untagged)."""
    if series_of(ev) == series: return True
    slug = ev.get("slug") or ""
    pat = rf"^what-price-will-{asset}-hit-in-({MONTHS})" if period == "monthly" else rf"^what-price-will-{asset}-hit-({MONTHS})-\d"
    return re.match(pat, slug) is not None


def find_events(series, months, also_page=False, asset=None, period=None):
    """-> {slug: event dict or None}. None means: fetch the event by slug for its markets."""
    found = {}
    try:                                                   # 1. the series itself
        r = get(f"{GAMMA}/series", {"slug": series}, tries=2)
        for s in (r if isinstance(r, list) else [r]):
            for ev in (s or {}).get("events") or []:
                if ev.get("slug"): found[ev["slug"]] = None
        print(f"series lookup '{series}': {len(found)} events", flush=True)
    except Exception as e:
        print(f"series lookup '{series}' failed ({type(e).__name__}: {e}); falling back to paging the crypto tag", flush=True)
    if found and not also_page: return found
    now = datetime.now(timezone.utc)                       # 2. page the crypto tag: open events, then ended events month by month
    def page(params):
        out, off, order = [], 0, {"order": "volume", "ascending": "false"}
        while True:
            try: r = get(f"{GAMMA}/events", dict(params, limit=100, offset=off, **order), tries=2 if off else 1)
            except requests.exceptions.HTTPError as e:
                if off == 0 and order: order = {}; continue
                break                                      # Polymarket stops paging at about 2,000 events; the list is largest first
            if not r: break
            out += r; off += len(r)
            if len(r) < 100: break
            time.sleep(0.15)
        return out
    batches = [page({"tag_slug": "crypto", "closed": "false"})]
    for k in range(months + 1):
        hi = now - timedelta(days=30 * k); lo = hi - timedelta(days=30)
        b = page({"tag_slug": "crypto", "closed": "true", "end_date_min": lo.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_date_max": hi.strftime("%Y-%m-%dT%H:%M:%SZ")})
        batches.append(b); n = sum(1 for ev in b if in_family(ev, series, asset, period))
        print(f"  ended {lo:%Y-%m-%d} .. {hi:%Y-%m-%d}: {len(b)} crypto events paged, {n} in the ladder", flush=True)
    before = set(found)
    for b in batches:
        for ev in b:
            if in_family(ev, series, asset, period) and ev.get("slug"): found[ev["slug"]] = ev if ev.get("markets") else None
    print(f"tag paging: {len(found)} events in series '{series}' ({len(set(found) - before)} not in the series lookup)", flush=True)
    return found


def fetch_fills(cid, page=1000, max_pages=600):
    out, cursor = [], None
    for _ in range(max_pages):
        params = {"condition": cid, "limit": page, "taker_only": "true", "start": 1}
        if cursor: params["cursor"] = cursor
        try: r = get(f"{DATA}/v2/trades", params)
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code in (404, 410): break
            raise
        rows = r.get("data", r) if isinstance(r, dict) else r
        if not rows: break
        out += [(cid, int(t["timestamp"]), float(t["price"]), float(t["size"]), t.get("side"), t.get("token_id") or t.get("asset"),
                 t.get("outcome"), t.get("proxy_wallet") or t.get("proxyWallet"), t.get("transaction_hash") or t.get("transactionHash")) for t in rows]
        pg = r.get("pagination", {}) if isinstance(r, dict) else {}
        cursor = pg.get("next_cursor")
        if not pg.get("has_more") or not cursor: break
    return out


def fetch_klines(symbol, s, e):
    rows, cur = [], s * 1000
    while cur < e * 1000:
        b = get(BINANCE, {"symbol": symbol, "interval": "1m", "startTime": cur, "endTime": e * 1000, "limit": 1000})
        if not b: break
        rows += [(k[0] // 1000, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])) for k in b]
        cur = b[-1][0] + 60_000
        if len(b) < 1000: break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, choices=sorted(PRE)); ap.add_argument("--period", required=True, choices=["weekly", "monthly"])
    ap.add_argument("--out", default=None); ap.add_argument("--data-dir", default="research/data")
    ap.add_argument("--months", type=int, default=14, help="how far back to look for ended events when paging the tag")
    ap.add_argument("--max-days", type=float, default=45); ap.add_argument("--include-long", action="store_true")
    ap.add_argument("--page", action="store_true", help="also page the crypto tag month by month and merge (checks the series lookup is not missing older events)")
    ap.add_argument("--skip-fills", action="store_true"); ap.add_argument("--list-only", action="store_true", help="find the events and print them; store nothing else")
    a = ap.parse_args()
    symbol = SYMBOL[a.asset]
    out = a.out or os.path.join(a.data_dir, f"{PRE[a.asset]}_hit_{a.period}.duckdb")
    series = f"{a.asset}-hit-price-{a.period}"
    con = duckdb.connect(out)
    con.execute("CREATE TABLE IF NOT EXISTS events(slug TEXT PRIMARY KEY, title TEXT, period_start BIGINT, period_end BIGINT, created_at TEXT, closed BOOLEAN, volume DOUBLE, n_markets INTEGER)")
    con.execute("""CREATE TABLE IF NOT EXISTS markets(market_id TEXT PRIMARY KEY, event_slug TEXT, question TEXT, direction TEXT, strike DOUBLE, condition_id TEXT,
        yes_token TEXT, no_token TEXT, window_start BIGINT, window_end BIGINT, outcome INTEGER, volume DOUBLE, created_at TEXT, closed BOOLEAN)""")
    con.execute("CREATE TABLE IF NOT EXISTS fills(condition_id TEXT, ts BIGINT, price DOUBLE, size DOUBLE, side TEXT, token TEXT, outcome_label TEXT, wallet TEXT, tx TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS klines(open_ts BIGINT PRIMARY KEY, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE)")
    con.execute("CREATE TABLE IF NOT EXISTS pulls(condition_id TEXT PRIMARY KEY, pulled_ts BIGINT, complete BOOLEAN)")

    found = find_events(series, a.months, a.page, a.asset, a.period)
    for slug in [r[0] for r in con.execute("SELECT slug FROM events WHERE NOT closed").fetchall()]: found.setdefault(slug, None)   # refresh what was open last time
    n_ev = n_skip = 0
    for slug in sorted(found):
        ev = found[slug]
        if ev is None:
            r = get(f"{GAMMA}/events", {"slug": slug}); ev = r[0] if r else None
            time.sleep(0.1)
        if not ev: print(f"dropped {slug}: not returned by the event lookup"); continue
        end = iso_ts(ev.get("endDate")); start = iso_ts(ev.get("startDate")) or iso_ts(ev.get("createdAt"))
        if not end or not start: print(f"dropped {slug}: no start or end date"); continue
        if (end - start) / 86400 > a.max_days and not a.include_long: n_skip += 1; print(f"skip {slug}: {(end - start) / 86400:.0f} days long"); continue
        rows = []
        for m in ev.get("markets", []):
            po = parse(m)
            toks = m.get("clobTokenIds"); toks = json.loads(toks) if isinstance(toks, str) else (toks or [])
            if not po or len(toks) < 2: continue
            outs = m.get("outcomes"); outs = json.loads(outs) if isinstance(outs, str) else (outs or ["Yes", "No"])
            yi = outs.index("Yes") if "Yes" in outs else 0
            prices = m.get("outcomePrices"); prices = json.loads(prices) if isinstance(prices, str) else (prices or [])
            outcome = None
            if m.get("closed") and prices:
                try: py = float(prices[yi]); outcome = 1 if py > 0.99 else (0 if py < 0.01 else None)
                except Exception: pass
            cts = iso_ts(m.get("createdAt"))
            rows.append((str(m.get("id")), slug, m.get("question"), po[0], po[1], m.get("conditionId"), toks[yi], toks[1 - yi], max(start, cts or 0), end, outcome,
                         float(m.get("volumeNum") or m.get("volume") or 0), m.get("createdAt"), bool(m.get("closed"))))
        if not rows: print(f"dropped {slug}: no barrier could be read from its {len(ev.get('markets', []))} markets"); continue
        n_ev += 1
        con.execute("INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?,?)", [slug, ev.get("title"), start, end, ev.get("createdAt"), bool(ev.get("closed")), float(ev.get("volume") or 0), len(rows)])
        con.executemany("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        print(f"{datetime.fromtimestamp(start, NY):%Y-%m-%d} .. {datetime.fromtimestamp(end, NY):%Y-%m-%d %H:%M} NY  {len(rows):3d} barriers  ${float(ev.get('volume') or 0):>13,.0f}  {'closed' if ev.get('closed') else 'open  '}  {slug}", flush=True)
    print(f"events stored: {n_ev}; skipped as too long: {n_skip}")
    if a.list_only or n_ev == 0: con.close(); return

    if not a.skip_fills:
        now = int(time.time())
        stored = dict(con.execute("SELECT condition_id, COUNT(*) FROM fills GROUP BY 1").fetchall())
        pulled = dict(con.execute("SELECT condition_id, complete FROM pulls").fetchall())
        todo = con.execute("SELECT condition_id, question, window_end, closed, outcome FROM markets ORDER BY window_end, strike").fetchall()
        n_new = n_re = n_kept = 0
        for i, (cid, q, end, closed, outcome) in enumerate(todo, 1):
            if pulled.get(cid): continue
            try: fl = fetch_fills(cid)
            except requests.HTTPError as e:
                print(f"[{i}/{len(todo)}] {q[:55]:55s} fetch failed ({e.response.status_code if e.response is not None else '?'})", flush=True); continue
            had = stored.get(cid, 0)
            if len(fl) >= had:
                done = bool(end + 7200 < now) or bool(closed and outcome is not None)      # a touched barrier is closed for good before its window ends
                con.execute("BEGIN"); con.execute("DELETE FROM fills WHERE condition_id = ?", [cid])
                if fl:
                    df = pd.DataFrame(fl, columns=["condition_id", "ts", "price", "size", "side", "token", "outcome_label", "wallet", "tx"])
                    con.execute("INSERT INTO fills SELECT * FROM df")
                con.execute("INSERT OR REPLACE INTO pulls VALUES (?,?,?)", [cid, now, done]); con.execute("COMMIT")
                n_re += had > 0; n_new += had == 0
            else: n_kept += 1
            print(f"[{i}/{len(todo)}] {q[:55]:55s} fills={len(fl)}" + (f" (was {had})" if had else ""), flush=True); time.sleep(0.2)
        print(f"fills: {n_new} markets fetched for the first time, {n_re} refetched, {n_kept} left as stored (API returned fewer)")

    lo, hi = con.execute("SELECT MIN(window_start) - 2 * 86400, MAX(window_end) + 3600 FROM markets").fetchone()
    hi = min(hi, int(time.time()) - 120)
    census = os.path.join(a.data_dir, f"census_{PRE[a.asset]}.duckdb")
    if os.path.exists(census):
        try:
            con.execute(f"ATTACH '{census}' AS cen (READ_ONLY)")
            con.execute(f"INSERT OR IGNORE INTO klines SELECT open_ts, open, high, low, close, volume FROM cen.klines WHERE open_ts BETWEEN {lo} AND {hi}")
            con.execute("DETACH cen")
        except Exception as e: print(f"(could not copy candles from {census}: {e})")
    have_lo, have_hi = con.execute("SELECT MIN(open_ts), MAX(open_ts) FROM klines").fetchone()
    ranges = [(lo, hi)] if have_lo is None else [(lo, have_lo - 60), (have_hi, hi)]
    for s, e in ranges:
        if s < e:
            kl = [k for k in fetch_klines(symbol, s, e) if k[0] <= int(time.time()) - 60]
            if kl: con.executemany("INSERT OR REPLACE INTO klines VALUES (?,?,?,?,?,?)", kl)
            print(f"klines +{len(kl)} from Binance")
    n, k0, k1 = con.execute("SELECT COUNT(*), MIN(open_ts), MAX(open_ts) FROM klines").fetchone()
    print(f"klines stored: {n:,} ({datetime.fromtimestamp(k0, NY):%Y-%m-%d} .. {datetime.fromtimestamp(k1, NY):%Y-%m-%d %H:%M} NY); missing minutes inside that span: {(k1 - k0) // 60 + 1 - n:,}")

    chk = con.execute("""
        SELECT m.event_slug, m.direction, m.strike, m.outcome,
               CASE WHEN m.direction = '↑' THEN MAX(k.high) >= m.strike ELSE MIN(k.low) <= m.strike END AS rule
        FROM markets m JOIN klines k ON k.open_ts >= m.window_start AND k.open_ts < m.window_end
        WHERE m.outcome IS NOT NULL GROUP BY 1,2,3,4""").fetchall()
    bad = [r for r in chk if bool(r[3]) != bool(r[4])]
    print(f"\nresolution check: {len(chk)} resolved barriers, {len(bad)} disagree with the 1m high/low touch rule")
    for r in bad[:20]: print("  MISMATCH", r)
    print("\nwhat is stored:")
    print(con.execute("""SELECT COUNT(DISTINCT e.slug) AS events, SUM(CASE WHEN e.closed THEN 1 ELSE 0 END) AS closed_event_rows, strftime(to_timestamp(MIN(e.period_start)), '%Y-%m-%d') AS first,
                                strftime(to_timestamp(MAX(e.period_end)), '%Y-%m-%d') AS last FROM events e""").df().to_string(index=False))
    print(con.execute("""SELECT COUNT(*) AS barriers, COUNT(outcome) AS resolved, SUM(outcome) AS touched, ROUND(SUM(volume)) AS volume,
                                (SELECT COUNT(*) FROM fills) AS fills FROM markets""").df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
