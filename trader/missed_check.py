#!/usr/bin/env python3
"""missed_check.py — does the 'hit' trader say so in Lark whenever the wallet is too small for a trade? (added 2027-01-02). No network, no orders.
    python trader/missed_check.py research/data/books.sqlite [--data-dir research/data]
Runs live_trader.py itself over the logged evening of 7 December 2026 (a BTC first trade at 15:05 and a second one at 19:08 New York) with different wallets. The 4-hour trader's own
low-cash check is in updown_sim_check.py. Exits 1 on any failure."""
import argparse, os, sqlite3, sys, tempfile
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import duckdb, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--trader", default=None, help="another copy of live_trader.py to test"); A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); NY = ZoneInfo("America/New_York"); K = {}; BAD = []
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    P = {}
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb"): d = duckdb.connect(os.path.join(A.data_dir, n), read_only=True); P.update({r[0]: r for r in d.execute("SELECT open_ts, high, low, close FROM klines WHERE open_ts >= 1793000000").fetchall()}); d.close()
    t = sorted(P); K[asset] = (np.array(t), [P[x] for x in t])
def check(n, ok, d=""): print(("PASS  " if ok else "FAIL  ") + n + (f"  [{d}]" if d else "")); BAD.extend([] if ok else [n])
T0, T1 = (int(datetime(2026, 12, 7, h, m, tzinfo=NY).timestamp()) for h, m in ((14, 50), (20, 0)))
b = os.path.join(tempfile.mkdtemp(), "evening.sqlite"); c = sqlite3.connect(b); c.execute("ATTACH ? AS s", (A.db,)); [c.execute(f"CREATE TABLE {t} AS SELECT * FROM s.{t} WHERE {w}") for t, w in (("books", f"family='hit' AND ts BETWEEN {T0 - 300} AND {T1}"), ("markets", "event_date='2026-12-07'"))]; c.execute("CREATE INDEX i1 ON books(asset, ts)"); c.commit(); c.close()
def run(cash, after_first=None, assets="ethereum,bitcoin"):
    """One evening. cash: the wallet at the start; after_first: what is left of it once the first trade is filled (a manual trade took the rest)."""
    T = tempfile.mkdtemp(); sys.argv = ["live_trader.py", "--books", b, "--db", T + "/t.sqlite", "--mode-file", T + "/mode", "--kill-file", T + "/K", "--lark", T + "/none.json", "--resume-file", T + "/R", "--auto-size", "--slots", "4", "--share", "1.0", "--cap-max", "50", "--second-trades", "--last-look", "--assets", assets]; open(T + "/mode", "w").write("live\n")
    ns = {"__name__": "sim", "__file__": os.path.join(HERE, "live_trader.py")}; exec(compile(open(A.trader or os.path.join(HERE, "live_trader.py")).read(), "live_trader.py", "exec"), ns); clock = [T0]; said = []; ns["now"] = lambda: clock[0]; ns["log"].setLevel("CRITICAL"); ns["ALERT"].send = lambda m, key=None, every=0: said.append(m); ns["last_look"] = lambda it: (True, "", {}); db = ns["db"]; bal = [cash]
    def get(self, asset, start, limit=1000): t, v = K[asset]; i = int(np.searchsorted(t, int(start))); return [tuple(x) for x in v[i:i + limit] if x[0] <= clock[0]]
    def fill(q, secs):
        r = db.execute("SELECT price, size, status FROM clob_orders WHERE id=?", (q,)).fetchone()
        if r[2] == "pending": db.execute("UPDATE clob_orders SET status='filled', filled_size=?, avg_fill_price=?, fees_paid=0, final_ts=? WHERE id=?", (r[1], r[0], datetime.fromtimestamp(clock[0], timezone.utc).isoformat(), q)); bal[0] = after_first if after_first is not None else bal[0] - r[0] * r[1]
        return ns["queue_row"](q)
    ns["Candles"]._get = get; ns["wait_terminal"] = fill; db.execute("CREATE TABLE IF NOT EXISTS clob_wallet_cash(id INTEGER PRIMARY KEY, balance_usd REAL, raw TEXT, ts TEXT)"); ns["sidecar_alive"] = lambda: True; st = ns["start"]()
    for t in range(T0, T1, 30): clock[0] = t; db.execute("INSERT OR REPLACE INTO clob_wallet_cash VALUES (1, ?, '', ?)", (bal[0], datetime.fromtimestamp(t, timezone.utc).isoformat())); ns["step"](st)
    return [x for x in said if x.startswith("MISSED")], [x for x in said if "order filled" in x], db.execute("SELECT COUNT(*) FROM events WHERE kind='missed'").fetchone()[0]
m, f, n = run(400.0); check("enough cash: first and second trades are bought, nothing MISSED", len(f) >= 2 and any("[second trade]" in x for x in f) and not m, f"{len(f)} filled"); full = len(f)
m, f, n = run(0.65); check("an empty wallet: nothing bought, each level reported once", not f and m and len(m) == len(set(m)) == n, f"{len(m)} messages; first: {m[0][:110] if m else '-'}"); check("  with the wallet's size in the message", all("wallet too small: $0.65" in x for x in m))
m, f, n = run(60.0, after_first=0.5, assets="bitcoin"); check("the first trade is bought, then the cash is used elsewhere (wallet under $20 in all): the second is reported", len(f) == 1 and any("[second trade]" in x for x in m), f"{len(f)} filled; {[x[:95] for x in m][:3]}")
m, f, n = run(190.0, after_first=0.5, assets="bitcoin"); check("the same with a bigger first trade (wallet over $20 in all): reported as not enough free cash", len(f) == 1 and any("not enough free cash" in x and "[second trade]" in x for x in m), f"{[x[:95] for x in m][:3]}")
print("ALL PASS" if not BAD else f"FAILED: {BAD}"); sys.exit(bool(BAD))
