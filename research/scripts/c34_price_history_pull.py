#!/usr/bin/env python3
"""c34_price_history_pull.py — backfill Polymarket's chart prices (the Yes price over time) for the stored daily markets.

    python research/scripts/c34_price_history_pull.py [--data-dir research/data] [--max-age-days 100] [--limit N] [--report-only]

The logger has full order books only since 2026-11-15. Polymarket's chart feed (Data API GET /v2/prices-history; the CLOB
/prices-history route was retired and answers 410) keeps older prices, but in tiers that get coarser with age: 1-minute points
for at least 7 days, 5-minute for at least 60, 30-minute for at least 90, and 3-hour points for good. Finer tiers expire, so pull
before they do. For each market in <asset>_hit.duckdb / <asset>_above.duckdb that ended within --max-age-days it asks for the
Yes token over the part of its life the rules trade in (touch: its whole event-day; close: the 36 hours before noon), at the
finest tier that still answers, and stores it in <data-dir>/price_history.duckdb:
    px(family, asset, condition_id, ts, p, res)   res = the point's bucket width in seconds (0 = an exact tick)
    px_pulls(condition_id, pulled_ts, n, note)
A market already pulled is skipped, so the run can be stopped and restarted. It first tries six markets (old and new) and stops
if none returns anything. Read-only. One progress line; details in c34_price_history.log.
The report (c34_price_history.txt) gives coverage by month and tier and, for markets the logger also recorded, how the chart price
sits against the logged book (midpoint and the price a taker pays), which is the correction later studies need.
"""
import argparse, os, sqlite3, sys, time
import duckdb, numpy as np, pandas as pd, requests
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--limit", type=int, default=0, help="pull at most this many markets (0 = all)")
ap.add_argument("--max-age-days", type=float, default=100, help="only markets that ended within this many days (0 = all; older ones have 3-hour points only)")
ap.add_argument("--report-only", action="store_true"); ap.add_argument("--pause", type=float, default=0.1); ap.add_argument("--books", default=None, help="logger database for the comparison (default <data-dir>/books.sqlite)")
a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n); API = "https://data-api.polymarket.com/v2/prices-history"; S = requests.Session(); PRE = {"ethereum": "eth", "bitcoin": "btc", "solana": "sol", "xrp": "xrp"}
def get(params, tries=6):
    """-> the parsed reply, or {"error": text}. Waits as told on 429/503."""
    for i in range(tries):
        try:
            r = S.get(API, params=params, timeout=40)
            if r.status_code in (429, 503):
                try: w = float(r.headers.get("Retry-After", 2 + 2 * i))
                except ValueError: w = 2 + 2 * i
                time.sleep(min(max(w, 1), 60)); continue
            if r.status_code >= 400: return {"error": f"HTTP {r.status_code}: {r.text[:160]}"}
            return r.json()
        except Exception as e:
            if i == tries - 1: return {"error": f"{type(e).__name__}: {e}"[:200]}
            time.sleep(1 + i)
    return {"error": "rate limited"}
TIERS = [(60, 21), (300, 120), (1800, 180), (10800, 1e9)]          # (bucket seconds, try it only for markets that ended within this many days)
def history(token, t0, t1):
    """-> ([(ts, price, bucket_seconds)], note). Tries the finest tier first; an explicit bucket width older than its retention answers empty."""
    age = (time.time() - t1) / 86400; err = None
    for width, max_age in TIERS:
        if age > max_age: continue
        rows, cur = [], None
        for _ in range(20):
            j = get({"cursor": cur} if cur else {"token_id": token, "start": int(t0), "end": int(t1), "bucket_seconds": width})
            if not isinstance(j, dict) or "error" in j: err = (j or {}).get("error", "bad reply") if isinstance(j, dict) else "bad reply"; break
            rows += [(int(x["timestamp"]), float(x["price"]), int(x.get("resolution_seconds") or 0)) for x in (j.get("data") or [])]
            cur = (j.get("pagination") or {}).get("next_cursor")
            if not cur: break
            time.sleep(a.pause)
        rows = [x for x in rows if t0 <= x[0] < t1]                 # drops the settlement point, which sits at the window end
        if rows: return rows, f"ok {width}s"
        time.sleep(a.pause)
    return [], f"empty{': ' + err if err else ''}"

con = duckdb.connect(P("price_history.duckdb"))
con.execute("CREATE TABLE IF NOT EXISTS px(family TEXT, asset TEXT, condition_id TEXT, ts BIGINT, p DOUBLE)")
con.execute("ALTER TABLE px ADD COLUMN IF NOT EXISTS res INTEGER")
con.execute("CREATE TABLE IF NOT EXISTS px_pulls(condition_id TEXT PRIMARY KEY, pulled_ts BIGINT, n INTEGER, note TEXT)")
M = []
for asset, pre in PRE.items():
    for fam in ("hit", "above"):
        p = P(f"{pre}_{fam}.duckdb")
        if not os.path.exists(p): continue
        d = duckdb.connect(p, read_only=True)
        q = ("SELECT condition_id, yes_token, CAST(event_date AS VARCHAR) AS event_date, direction, strike, window_start AS t0, window_end AS t1 FROM markets" if fam == "hit" else
             "SELECT condition_id, yes_token, CAST(event_date AS VARCHAR) AS event_date, '' AS direction, strike, resolve_ts - 36 * 3600 AS t0, resolve_ts AS t1 FROM markets")
        x = d.execute(q).df(); d.close(); x["asset"], x["family"] = asset, fam; M.append(x)
M = pd.concat(M, ignore_index=True); M["event_date"] = M.event_date.str[:10]; M = M[(M.t1 < time.time() - 3600) & ((a.max_age_days <= 0) | (M.t1 > time.time() - a.max_age_days * 86400))].sort_values(["event_date", "family", "asset", "strike"]).reset_index(drop=True)

if not a.report_only:
    con.execute("DELETE FROM px_pulls WHERE note LIKE '%Error%' OR note LIKE '%HTTP %' OR note LIKE '%rate limited%'")      # failed fetches are tried again; a plain 'empty' is final
    done = {r[0] for r in con.execute("SELECT condition_id FROM px_pulls").fetchall()}; todo = M[~M.condition_id.isin(done)]
    log = open(P("c34_price_history.log"), "a"); log.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {len(todo)} markets to pull, {len(done)} already done\n")
    def pull(r):
        h, note = history(r.yes_token, int(r.t0), int(r.t1))
        h = sorted({t: (p, w) for t, p, w in h}.items())
        con.execute("DELETE FROM px WHERE condition_id = ?", [r.condition_id])
        if h: con.executemany("INSERT INTO px VALUES (?,?,?,?,?,?)", [(r.family, r.asset, r.condition_id, t, p, w) for t, (p, w) in h])
        con.execute("INSERT OR REPLACE INTO px_pulls VALUES (?,?,?,?)", [r.condition_id, int(time.time()), len(h), note])
        log.write(f"{r.event_date} {r.asset} {r.family} {r.direction}{r.strike:g}: {len(h)} points, {note}\n"); return len(h)
    if len(todo) and not con.execute("SELECT COUNT(*) FROM px").fetchone()[0]:      # nothing stored yet: try a few old and new markets before committing to the whole list
        probe = pd.concat([todo[todo.family == "above"].head(2), todo[todo.family == "hit"].head(2), todo.tail(2)]); got = [pull(r) for r in probe.itertuples()]
        print("first six markets (two oldest close, two oldest touch, two newest): points returned " + ", ".join(str(g) for g in got))
        if not any(got): log.close(); sys.exit("none of them returned any price history: stopping. See research/data/c34_price_history.log and tell Claude.")
        log.flush()
        todo = todo[~todo.condition_id.isin(probe.condition_id)]
    if a.limit: todo = todo.head(a.limit)
    t0 = time.time(); empty = 0
    for i, r in enumerate(todo.itertuples()):
        if i % 10 == 0:
            el = time.time() - t0; eta = el / max(i, 1) * (len(todo) - i) / 60
            print(f"\r\033[K[{i * 100 // max(len(todo), 1):3d}%] {i} of {len(todo)} markets, {r.event_date}, about {eta:.0f} min left", end="", flush=True)
        empty += pull(r) == 0; time.sleep(a.pause)
    log.close(); print(f"\r\033[K[100%] pulled {len(todo)} markets in {int(time.time() - t0) // 60} min; {empty} returned nothing")

# ---------- report ----------
pl = con.execute("SELECT * FROM px_pulls").df()
if pl.empty: sys.exit("nothing pulled yet")
X = M.merge(pl, on="condition_id", how="left"); X["month"] = X.event_date.str[:7]; X["span_min"] = (X.t1 - X.t0) / 60
out = [f"##### chart price history: {int(X.n.notna().sum()):,} of {len(X):,} ended markets pulled; {int((X.n > 0).sum()):,} returned prices; {int(con.execute('SELECT COUNT(*) FROM px').fetchone()[0]):,} price points"]
X["tier"] = X.note.str.extract(r"ok (\d+)s")[0]
g = X[X.n.notna()].groupby(["family", "month"]).agg(markets=("n", "size"), with_prices=("n", lambda v: int((v > 0).sum())), median_points=("n", "median"),
                                                     at_1min=("tier", lambda v: int((v == "60").sum())), at_5min=("tier", lambda v: int((v == "300").sum())), at_30min=("tier", lambda v: int((v == "1800").sum())), at_3h=("tier", lambda v: int((v == "10800").sum()))).reset_index()
out += ["", "coverage by month (points per market; how many markets came back at each tier):", g.rename(columns={"with_prices": "with prices", "median_points": "median points"}).to_string(index=False)]
dd = X[X.n > 0].groupby("tier").event_date.agg(["min", "max", "nunique"]).rename(columns={"min": "first event-day", "max": "last event-day", "nunique": "event-days"}); out += ["", "event-days reached at each tier (bucket seconds):", dd.to_string()]
notes = X[X.n.notna()].note.str.slice(0, 60).value_counts().head(8); out += ["", "replies:", notes.to_string()]
bp = a.books or P("books.sqlite")
if os.path.exists(bp):
    lg = sqlite3.connect(f"file:{bp}?mode=ro", uri=True); rows = []
    samp = X[(X.n > 0) & (X.event_date >= "2026-11-16")]; samp = samp.sample(frac=1, random_state=1).groupby(["family", "asset"]).head(120)
    for r in samp.itertuples():
        b = pd.read_sql("SELECT ts, best_bid, best_ask FROM books WHERE family=? AND asset=? AND event_date=? AND direction=? AND strike=?", lg, params=(r.family, r.asset, r.event_date, r.direction, float(r.strike)))
        if b.empty: continue
        c = con.execute("SELECT ts, p FROM px WHERE condition_id = ? ORDER BY ts", [r.condition_id]).df()
        if c.empty: continue
        j = pd.merge_asof(c.sort_values("ts"), b.sort_values("ts"), on="ts", direction="nearest", tolerance=90).dropna(subset=["p", "best_bid", "best_ask"])      # each chart point against the book logged within 90 seconds of it
        if len(j): rows.append(j.assign(family=r.family, asset=r.asset))
    if rows:
        J = pd.concat(rows); J["mid"] = (J.best_bid + J.best_ask) / 2; J["spread"] = J.best_ask - J.best_bid
        J["d_mid"] = (J.p - J.mid) * 100; J["no_gap"] = ((1 - J.best_bid) - (1 - J.p)) * 100        # what a taker pays for No, above the chart's No price, in cents
        J["band"] = pd.cut(1 - J.p, [0, 0.9, 0.95, 0.975, 0.99, 1.0], labels=["No under 90c", "90-95c", "95-97.5c", "97.5-99c", "99c+"])
        t = J.groupby(["family", "band"], observed=True).agg(snapshots=("p", "size"), chart_minus_mid_median_c=("d_mid", "median"), abs_diff_median_c=("d_mid", lambda v: v.abs().median()), within_1c_pct=("d_mid", lambda v: (v.abs() <= 1).mean() * 100),
                                                               spread_median_c=("spread", lambda v: v.median() * 100), taker_no_above_chart_median_c=("no_gap", "median"), taker_no_above_chart_p90_c=("no_gap", lambda v: v.quantile(0.9))).round(2).reset_index()
        out += ["", f"chart price against the logged book, same minute ({samp.shape[0]} markets since 2026-11-16; cents). 'taker No above chart' = how much more a buyer of No paid than the chart's No price:", t.to_string(index=False)]
txt = "\n".join(out); open(P("c34_price_history.txt"), "w").write(txt + "\n"); print(f"report written to {P('c34_price_history.txt')}")
