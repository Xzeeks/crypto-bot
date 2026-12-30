#!/usr/bin/env python3
"""c80_history_pull.py — older Polymarket history for the loose/tight price question (asked 2026-12-30): real trades, public data, read-only.

    python research/scripts/c80_history_pull.py [--since 2026-06-01] [--data-dir research/data]

1. BTC and ETH 4-hour "Up or Down" windows back to --since -> updown_history.duckdb (same tables as c59; what updown.duckdb already holds is copied, not pulled again).
2. BTC and ETH daily 'hit' ladders BEFORE the first day we hold (18 August), if there were any -> hit_history.duckdb (tables markets and fills as in c7, plus asset).
Both go into files of their own: c62, c78 and the shadow review read updown.duckdb and *_hit.duckdb, and must not see these older days. Newest first; stop it at any time and run it again
to carry on. A part ends by itself once 10 days in a row have no such market. One progress line; details in c80_history_pull.log."""
import argparse, json, os, sys, time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c7_hit_pull import GAMMA, fetch_fills, get, iso_ts, parse
from c59_updown_pull import find
NY = ZoneInfo("America/New_York"); EMPTY = 10
UM = "CREATE TABLE IF NOT EXISTS markets(slug TEXT PRIMARY KEY, asset TEXT, win_min INTEGER, t0 BIGINT, t1 BIGINT, condition_id TEXT, up_token TEXT, down_token TEXT, outcome INTEGER, volume DOUBLE, description TEXT, pulled_ts BIGINT)"
UF = "CREATE TABLE IF NOT EXISTS fills(condition_id TEXT, ts BIGINT, price DOUBLE, size DOUBLE, side TEXT, token TEXT, label TEXT, wallet TEXT, tx TEXT)"
js = lambda v: json.loads(v) if isinstance(v, str) else (v or [])
mid = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())
def line(t): print("\r\033[K" + t, end="", flush=True)
def updown(a, log):
    con = duckdb.connect(os.path.join(a.data_dir, "updown_history.duckdb")); con.execute(UM); con.execute(UF); old = os.path.join(a.data_dir, "updown.duckdb")
    if os.path.exists(old):
        con.execute(f"ATTACH '{old}' AS o (READ_ONLY)"); con.execute("BEGIN"); con.execute("CREATE TEMP TABLE nw AS SELECT * FROM o.markets WHERE win_min = 240 AND outcome IS NOT NULL AND slug NOT IN (SELECT slug FROM markets)")
        con.execute("INSERT INTO fills SELECT f.* FROM o.fills f WHERE f.condition_id IN (SELECT condition_id FROM nw)"); con.execute("INSERT INTO markets SELECT * FROM nw"); con.execute("COMMIT"); con.execute("DETACH o")
    done = {tuple(r) for r in con.execute("SELECT asset, t0 FROM markets").fetchall()}; first = date.fromisoformat(a.since); day = (datetime.now(NY) - timedelta(days=1)).date(); days = []
    while day >= first: days.append(day); day -= timedelta(days=1)
    todo = [(d, [(s, int(datetime(d.year, d.month, d.day, h, tzinfo=NY).timestamp())) for h in (20, 16, 12, 8, 4, 0) for s in ("btc", "eth")]) for d in days]; left = sum((s, t) not in done for _, q in todo for s, t in q); T = time.time(); n = got = nf = err = empty = 0; stop = None
    for d, q in todo:
        hit = 0
        for s, t0 in q:
            if (s, t0) in done: hit += 1; continue
            n += 1
            try:
                m = find(s, 240, t0); fl = fetch_fills(m["cid"]) if m and m["outcome"] is not None else None
            except Exception as e: err += 1; hit += 1; log.write(f"failed {s} 240 {t0}: {type(e).__name__} {str(e)[:160]}\n"); continue
            if fl is None: log.write(f"not found or not settled {s} 240 {t0}\n"); continue
            con.execute("BEGIN"); con.execute("DELETE FROM fills WHERE condition_id = ?", [m["cid"]])
            if fl: con.executemany("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?)", fl)
            con.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [m["slug"], s, 240, t0, t0 + 14400, m["cid"], m["up"], m["down"], m["outcome"], m["vol"], m["desc"], int(time.time())]); con.execute("COMMIT"); hit += 1; got += 1; nf += len(fl); time.sleep(.05)
            if n % 3 == 0: line(f"[1 of 2] 4-hour markets: back to {d}, {n} of {left} checked, {got} new, about {(time.time() - T) / n * (left - n) / 60:.0f} min left for this part")
        empty = 0 if hit else empty + 1
        if empty >= EMPTY: stop = d; break
    k = con.execute("SELECT count(*), min(t0) FROM markets").fetchone(); con.close(); line(""); print(f"4-hour: {got} new windows, {nf:,} trades, {err} failed; {k[0]:,} held from {datetime.fromtimestamp(k[1], NY):%Y-%m-%d}" + (f" (none exist before about {stop + timedelta(days=EMPTY)})" if stop else "")) if k[0] else print("4-hour: nothing found")
    return err
def ladders(a, log):
    con = duckdb.connect(os.path.join(a.data_dir, "hit_history.duckdb")); con.execute("CREATE TABLE IF NOT EXISTS markets(asset TEXT, event_date DATE, market_id TEXT PRIMARY KEY, question TEXT, direction TEXT, strike DOUBLE, condition_id TEXT, yes_token TEXT, no_token TEXT, window_start BIGINT, window_end BIGINT, outcome INTEGER, volume DOUBLE, created_at TEXT, closed BOOLEAN)")
    con.execute("CREATE TABLE IF NOT EXISTS fills(condition_id TEXT, ts BIGINT, price DOUBLE, size DOUBLE, side TEXT, token TEXT, outcome_label TEXT, wallet TEXT, tx TEXT)"); first = date.fromisoformat(a.since); err = nm = nf = 0; msg = []
    for asset, pre in (("bitcoin", "btc"), ("ethereum", "eth")):
        o = duckdb.connect(os.path.join(a.data_dir, f"{pre}_hit.duckdb"), read_only=True); d = o.execute("SELECT min(event_date) FROM markets").fetchone()[0] - timedelta(days=1); o.close(); done = {r[0] for r in con.execute("SELECT DISTINCT event_date FROM markets WHERE asset = ?", [asset]).fetchall()}; empty = days = 0
        while d >= first and empty < EMPTY:
            if d in done: empty = 0; days += 1; d -= timedelta(days=1); continue
            line(f"[2 of 2] 'hit' ladders before 18 August: {asset} {d}, {nm} levels found so far")
            try:
                ev = get(f"{GAMMA}/events", {"slug": f"what-price-will-{asset}-hit-on-{d.strftime('%B').lower()}-{d.day}-{d.year}"}); rows, fills = [], []
                for m in (ev[0].get("markets", []) if ev else []):
                    po, tok = parse(m), js(m.get("clobTokenIds")); outs, pr = js(m.get("outcomes")) or ["Yes", "No"], js(m.get("outcomePrices"))
                    if not po or len(tok) < 2: continue
                    y = outs.index("Yes") if "Yes" in outs else 0; p = float(pr[y]) if pr else .5; rows.append([asset, d.isoformat(), str(m.get("id")), m.get("question"), po[0], po[1], m.get("conditionId"), tok[y], tok[1 - y], max(mid(d), iso_ts(m.get("createdAt") or "") or 0), mid(d + timedelta(days=1)), 1 if p > .99 else 0 if p < .01 else None, float(m.get("volumeNum") or m.get("volume") or 0), m.get("createdAt"), bool(m.get("closed"))]); fills += fetch_fills(m["conditionId"]); time.sleep(.05)
            except Exception as e: err += 1; log.write(f"failed ladder {asset} {d}: {type(e).__name__} {str(e)[:160]}\n"); d -= timedelta(days=1); continue
            if rows:
                con.execute("BEGIN"); con.executemany("INSERT OR REPLACE INTO markets VALUES (" + ",".join("?" * 15) + ")", rows)
                if fills: con.executemany("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?)", fills)
                con.execute("COMMIT"); nm += len(rows); nf += len(fills); days += 1; empty = 0
            else: empty += 1
            d -= timedelta(days=1)
        msg.append(f"{asset} {days} days" + ("" if days else " (none exist)"))
    con.close(); line(""); print(f"'hit' ladders before 18 August: {', '.join(msg)}; {nm} new levels, {nf:,} trades, {err} failed"); return err
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--since", default="2026-06-01"); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); log = open(os.path.join(a.data_dir, "c80_history_pull.log"), "a"); T = time.time()
    e = updown(a, log) + ladders(a, log); log.close(); print(f"HISTORY DONE in {(time.time() - T) / 60:.0f} min" + (f" - {e} failed: run the same command again to fill them in" if e else ""))
