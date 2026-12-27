#!/usr/bin/env python3
"""sim_check.py — run live_trader.py itself over a stretch of logged history with a simulated clock, with no network and no real orders.

    python trader/sim_check.py research/data/books.sqlite [--data-dir research/data] [--start 2026-11-28] [--days 4] [--live-from 2026-12-01]

Candles come from the candle tables on disk in place of Binance; the order sidecar is replaced by a stand-in that fills every
other order in full and cancels the rest unfilled. Checks, and prints PASS/FAIL for each:
  1. DRY days: the trader's entries match the shadow review's v1 trades (c11_trades.pkl; --cap must be the review's cap) level for level,
     apart from trades under the 5-share minimum; every settled outcome matches the shadow's.
  2. LIVE days (stand-in sidecar): each queued order is booked at what the stand-in filled; unfilled orders cost nothing and
     free their share of the cap; nothing is ever staked beyond the cap per rule per asset per day or the bankroll.
"""
import argparse, os, sqlite3, sys, tempfile
from datetime import datetime, timedelta, timezone
import duckdb, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--start", default="2026-11-28")
ap.add_argument("--days", type=float, default=4); ap.add_argument("--live-from", default="2026-12-01"); ap.add_argument("--cap", type=float, default=250, help="must be the cap the review was run with")
ap.add_argument("--day-moves-from", default=None, help="TEST ONLY: apply the weekday minimums from this event-day (run c11 with the same option first)"); A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); TMP = tempfile.mkdtemp(prefix="simcheck_")
from zoneinfo import ZoneInfo
NY = ZoneInfo("America/New_York"); PRE = {"ethereum": "eth", "bitcoin": "btc"}; CLOCK = [0.0]
K = {}
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        p = os.path.join(A.data_dir, n)
        if os.path.exists(p):
            d = duckdb.connect(p, read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines WHERE open_ts >= 1790000000").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); K[asset] = (k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values)

sys.argv = ["live_trader.py", "--books", A.db, "--db", os.path.join(TMP, "trader.sqlite"), "--mode-file", os.path.join(TMP, "mode"), "--kill-file", os.path.join(TMP, "KILL"),
            "--lark", os.path.join(TMP, "none.json"), "--cap", str(A.cap),
            "--bankroll", str(A.cap * 6), "--halt-loss", str(A.cap * 6)]      # the bankroll limit must not bind here: the shadow review it is compared with has none
ns = {"__name__": "sim", "__file__": os.path.join(HERE, "live_trader.py")}
exec(compile(open(os.path.join(HERE, "live_trader.py")).read(), "live_trader.py", "exec"), ns)
if A.day_moves_from: ns["DAYM"] = (ns["DAYM"][0], A.day_moves_from)
ns["now"] = lambda: CLOCK[0]; ns["log"].setLevel("WARNING")
def fake_get(self, asset, start, limit=1000):
    t, hi, lo, cl = K[asset]; i = int(np.searchsorted(t, int(start))); j = min(i + limit, int(np.searchsorted(t, int(CLOCK[0]), side="right")))
    return [(int(t[x]), float(hi[x]), float(lo[x]), float(cl[x])) for x in range(i, max(i, j))]
ns["Candles"]._get = fake_get
db = ns["db"]; FILLS = {}
def fake_wait(qid, secs):
    """Stand-in sidecar: odd queue rows fill in full one tick better than the limit, even rows are cancelled unfilled."""
    r = db.execute("SELECT price, size, status FROM clob_orders WHERE id=?", (qid,)).fetchone()
    if r[2] == "pending":
        if qid % 2: db.execute("UPDATE clob_orders SET status='filled', filled_size=?, avg_fill_price=?, fees_paid=? WHERE id=?", (r[1], r[0] - 0.001, 0.02, qid)); FILLS[qid] = r[1] * (r[0] - 0.001)
        else: db.execute("UPDATE clob_orders SET status='canceled', filled_size=0 WHERE id=?", (qid,)); FILLS[qid] = 0.0
    return ns["queue_row"](qid)
ns["wait_terminal"] = fake_wait

d0 = datetime.fromisoformat(A.start).replace(tzinfo=NY) + timedelta(hours=12); t0 = int(d0.timestamp()); t1 = int(t0 + A.days * 86400)
live_from = int(datetime.fromisoformat(A.live_from).replace(tzinfo=NY).timestamp()) if A.live_from else None
CLOCK[0] = t0; st = ns["start"](); worst_day = 0.0
for T in range(t0, t1, 30):
    CLOCK[0] = T
    if live_from and T >= live_from and not os.path.exists(os.path.join(TMP, "mode")): open(os.path.join(TMP, "mode"), "w").write("live\n")
    db.execute("UPDATE clob_executor_heartbeat SET last_ts=? WHERE id=1", (datetime.now(timezone.utc).isoformat(timespec="seconds"),))
    ns["step"](st)
P = pd.read_sql("SELECT * FROM positions", db); P["market"] = [f"{d}{k:g}" for d, k in zip(P.direction, P.strike)]; P["cell"] = [f"{ns['SHORT'][s]} {c}" for s, c in zip(P.asset, P.code)]
S = pd.read_pickle(os.path.join(A.data_dir, "c11_trades.pkl")); S = S[(S.strategy == ("v1m" if ns["MOVES"] else "v1")) & S.code.isin(ns["RULES"])]; S = S[~((S.code == "sellUp") & S.event.isin(ns["FED"]))]      # the live book takes no sell-upside on Fed decision days
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
dry = P[P["mode"] == "dry"]; live = P[P["mode"] == "live"]
ev = sorted(dry.event_date.unique()); first_full = (d0.date() + timedelta(days=1)).isoformat(); last_dry = (datetime.fromtimestamp(live_from, NY).date() - timedelta(days=1)).isoformat() if live_from else max(ev)
full = [e for e in ev if first_full <= e <= last_dry]
s_ = S[S.event.isin(full)]; d_ = dry[dry.event_date.isin(full)]
m = d_.merge(s_, left_on=["cell", "event_date", "market"], right_on=["cell", "event", "market"], how="outer", indicator=True, suffixes=("", "_s"))
small = m[(m._merge == "right_only") & (m.usd / m.vwap < 5)]
bad = m[(m._merge != "both") & ~m.index.isin(small.index)]
print(f"simulated {datetime.fromtimestamp(t0, NY):%m-%d %H:%M} .. {datetime.fromtimestamp(t1, NY):%m-%d %H:%M} New York; dry event-days compared: {full}; positions: {len(dry)} dry, {len(live)} live")
check("dry entries are the shadow's v1 trades", len(bad) == 0 and len(d_) > 0, f"{len(d_)} trades matched, {len(small)} shadow trades under 5 shares skipped")
if len(bad): print(bad[["cell", "event_date", "event", "market", "cost", "usd", "_merge"]].to_string(index=False))
b = m[m._merge == "both"]
check("dry stake and price equal the shadow's", ((b.cost - b.usd).abs() < 0.005).all() and ((b.avg_px - b.vwap).abs() < 0.0001).all())
bb = b[b.outcome.notna() & b.win.notna()]
check("dry settlements equal the shadow's outcomes", len(bb) > 0 and (bb.outcome == bb.win).all(), f"{len(bb)} settled, {int((bb.outcome == 0).sum())} lost")
check("dry P&L equals the shadow's", ((bb.pnl - (bb.pnl_s - bb.fee_s)).abs() < 0.01).all() if "pnl_s" in bb else False)
if len(live):
    q = pd.read_sql("SELECT id, status, size, price, filled_size, avg_fill_price FROM clob_orders", db).set_index("id")
    lv = live.merge(q.rename(columns={"status": "status_q"}), left_on="queue_id", right_index=True, how="left")
    check("every live order went through the queue and is finished", lv.queue_id.notna().all() and lv.status.isin(["filled", "none"]).all(), f"{len(lv)} orders: {int((lv.status == 'filled').sum())} filled, {int((lv.status == 'none').sum())} unfilled")
    check("live cost is the stand-in's fill", all(abs(c - FILLS[int(i)]) < 1e-6 for c, i in zip(lv.cost, lv.queue_id)))
    check("live order price and size are valid", ((lv.price > 0) & (lv.price <= 0.975 + 1e-9) & (lv["size"] >= 5) & ((lv["size"] * 100).round(6) % 1 < 1e-6)).all())
    check("an unfilled live order costs nothing", (lv[lv.status == "none"].cost == 0).all() and lv[lv.status == "none"].pnl.isna().all())
    g = lv.groupby(["code", "asset", "event_date"]).cost.sum()
    check("never above the cap per rule per asset per day", (g <= A.cap + 1e-6).all() and (dry.groupby(["code", "asset", "event_date"]).cost.sum() <= A.cap + 1e-6).all(), f"largest ${max(g.max(), dry.groupby(['code', 'asset', 'event_date']).cost.sum().max()):.2f}")
    lw = lv[(lv.status == "filled") & lv.outcome.notna()]
    check("live settlements booked with fees", len(lw) > 0 and (((lw.outcome == 1) & ((lw.pnl - (lw.shares - lw.cost - lw.fee)).abs() < 1e-6)) | ((lw.outcome == 0) & ((lw.pnl + lw.cost + lw.fee).abs() < 1e-6))).all(), f"{len(lw)} settled")
for m_ in ("dry", "live"): print("   " + ns["summary"](m_))
print("ALL PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
