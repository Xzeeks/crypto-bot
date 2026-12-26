#!/usr/bin/env python3
"""updown_sim_check.py — offline checks of updown_trader.py. No network, no orders: prices, books, the order sidecar and the clock are stand-ins.
    python trader/updown_sim_check.py            (needs research/data: *_hit/_above.duckdb, updown.duckdb, books_updown.sqlite)
1 the signal equals the frozen paper rule's (c62) minute by minute; 2 dry run over every logged window; 3 the same run live with a fake sidecar;
4 the safeguards: loss -> stop -> resume, low cash, no wallet reading, dead sidecar, last look, unfilled order, kill file, mode switch, restart."""
import contextlib, io, json, os, random, runpy, sqlite3, sys, tempfile
import duckdb
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); from trader import updown_trader as U
D = os.path.join(R, "research/data"); P = lambda n: os.path.join(D, n); BAD = []
def check(n, ok, extra=""): print(("PASS " if ok else "FAIL ") + n + (f"  {extra}" if extra else "")); BAD.extend([] if ok else [n])
with contextlib.redirect_stdout(io.StringIO()): sys.argv = ["c62", "--data-dir", D]; C = runpy.run_path(os.path.join(R, "research/scripts/c62_updown_paper.py"))
ALL = {}
for c in U.SYMBOL:
    k = {}
    for f in (f"{c}_hit.duckdb", f"{c}_above.duckdb"):
        d = duckdb.connect(P(f), read_only=True); k.update({r[0]: (r[0], r[1], r[2], r[3]) for r in d.execute("SELECT open_ts, high, low, close FROM klines").fetchall()}); d.close()
    ALL[c] = k
CLK = [0.0]; U.now = lambda: CLK[0]; U.time.sleep = lambda x: CLK.__setitem__(0, CLK[0] + x) or HOOK[0](); HOOK = [lambda: None]
def fetch(self, coin, start): return [ALL[coin][t] for t in range(int(start), int(start) + 60000, 60) if t in ALL[coin] and t + 60 <= CLK[0]]
U.Minutes.fetch = fetch; d = duckdb.connect(P("updown.duckdb"), read_only=True); MK = d.execute("SELECT asset, t0, t1, outcome FROM markets WHERE win_min=240 ORDER BY t0").fetchall(); d.close(); OUT = {(x[0], x[1]): x[3] for x in MK}
# 1
rnd = random.Random(5); n = bad = 0; px = U.Minutes()
for a_, t0, t1, _ in rnd.sample([m for m in MK if m[2] < max(ALL["btc"]) - 60], 40):
    px.k[a_] = {t: (v[3], (v[1] + v[2] + v[3]) / 3) for t, v in ALL[a_].items() if t1 - 45000 * 60 < t < t1}
    for L in (120, 97, 61, 30):
        t = t1 - L * 60; w = C["K"][a_].signal(t0, t1, t); g = px.lead(a_, t0, t1, t + 20); n += 1; bad += not (w and g and w[0] == g["up"] and abs(w[1] - g["z30"]) < 1e-6 and abs(w[2] - g["z4"]) < 1e-6 and w[3] == g["left"])
check(f"signal equals the paper rule at {n} random minutes", bad == 0, f"{bad} differ")
bk = sqlite3.connect(f"file:{P('books_updown.sqlite')}?mode=ro", uri=True); TICKS = [x[0] for x in bk.execute("SELECT ts FROM books ORDER BY ts")]; END = max(ALL["btc"]) - 120; TICKS = [t for t in TICKS if t < END]; _w = dict(bk.execute("SELECT ts, t1 FROM books")); TICKS = [t for i, t in enumerate(TICKS) if 27 <= (_w[t] - t) / 60 <= 123 or i % 20 == 0]; WIN = bk.execute("SELECT DISTINCT asset, t0, t1 FROM books WHERE t1 < ? ORDER BY t0", (END,)).fetchall()
def book_at(token_t):
    tok, t = token_t; r = bk.execute("SELECT b.bids_json, b.asks_json, m.up_token FROM books b JOIN markets m ON m.asset=b.asset AND m.t0=b.t0 WHERE (m.up_token=? OR m.down_token=?) AND b.ts<=? ORDER BY b.ts DESC LIMIT 1", (tok, tok, t)).fetchone(); return min(p for p, z in json.loads(r[1])) if r[2] == tok else round(1 - max(p for p, z in json.loads(r[0])), 4)
class T(U.Trader):
    """stand-ins: the logged books cut at the clock, Polymarket's results, a sidecar that fills at the best price."""
    fill = "full"; outcome = {}; askpx = None; spotpx = None; msgs = None
    def spot(s, coin): return s.spotpx or ALL[coin][int(CLK[0]) // 60 * 60 - 60][3]
    def ask(s, token): return s.askpx or book_at((token, CLK[0]))
    def result(s, coin, t0): o = s.outcome.get((coin, t0), OUT.get((coin, t0))); return o if CLK[0] > t0 + 14400 + 90 else None
def make(mode="live", cash=100.0, size=10.0, db=None):
    tmp = tempfile.mkdtemp(); a = U.parser().parse_args(["--books", P("books_updown.sqlite"), "--db", db or tmp + "/t.sqlite", "--mode-file", tmp + "/mode", "--kill-file", tmp + "/kill", "--resume-file", tmp + "/resume", "--lark", tmp + "/none", "--size", str(size)])
    if mode == "live": open(a.mode_file, "w").write("live")
    t = T(a); t.msgs = []; t.lark.send = lambda text, key=None, every=3600: t.msgs.append(text) if key is None or key not in t.said and not t.said.add(key) else None; t.fakecash = cash; t.beat = True; t.db.execute("CREATE TABLE IF NOT EXISTS clob_wallet_cash(id INTEGER PRIMARY KEY, balance_usd REAL, raw TEXT, ts TEXT)"); return t
def sidecar(t):
    def go():
        if t.beat: t.db.execute("UPDATE clob_executor_heartbeat SET last_ts=?", (U.iso(),))
        if t.fakecash is not None: t.db.execute("INSERT OR REPLACE INTO clob_wallet_cash VALUES (1, ?, '', ?)", (t.fakecash, U.iso()))
        for q, tok, p, z in t.db.execute("SELECT id, token_id, price, size FROM clob_orders WHERE status='pending'").fetchall():
            if t.fill == "full": b = min(p, book_at((tok, CLK[0]))); t.db.execute("UPDATE clob_orders SET status='filled', filled_size=?, avg_fill_price=? WHERE id=?", (z, b, q)); t.fakecash = None if t.fakecash is None else t.fakecash - z * b
            elif t.fill == "none": t.db.execute("UPDATE clob_orders SET status='posted' WHERE id=?", (q,))
            else: t.db.execute("UPDATE clob_orders SET status='rejected', error_msg='test' WHERE id=?", (q,))
        t.db.execute("UPDATE clob_orders SET status='canceled' WHERE status='cancel_requested'")
    return go
class View:
    """the books database as it looked at the clock's time"""
    def execute(s, q, a): return bk.execute(q.replace("WHERE b.asset=?", "WHERE b.asset=? AND b.ts<=?"), a + (CLK[0],))
def play(t, t_from=None, t_to=None, hook=None):
    HOOK[0] = sidecar(t); t.books = View(); CLK[0] = (t_from or TICKS[0]) + 1
    for tk in [x for x in TICKS if (t_from or 0) <= x <= (t_to or 1e12)]:
        if CLK[0] < tk + 3: CLK[0] = tk + 3
        HOOK[0]();
        if hook: hook(t)
        t.step()
    CLK[0] = (t_to or END) + 400; t.asked.clear(); HOOK[0](); t.step(); return t
rows = lambda t: t.db.execute("SELECT asset, t0, side, cost, avg_px, outcome, pnl, status, min_left, mode FROM ud_positions WHERE cost>0 ORDER BY t0, asset").fetchall()
# 2
dry = play(make("dry", size=50)); X = rows(dry); print(f"\n{len(WIN)} logged windows, {len(TICKS):,} snapshots; dry trades at $50:"); [print("  ", x) for x in X]
pp = C.get("T2"); book2 = {(r.asset.lower(), int(r.t0) if hasattr(r, "t0") else None) for r in ()} ; import pandas as pd
B2 = {(r.asset.lower(), r.day, r.window): r for r in pp.itertuples()} if isinstance(pp, pd.DataFrame) else {}; mine = {(x[0], U.datetime.fromtimestamp(x[1], U.NY).strftime("%Y-%m-%d"), U.datetime.fromtimestamp(x[1], U.NY).strftime("%H:00")): x for x in X}
def together(key):
    """was there a snapshot at which the lead AND the price qualified? The paper record buys one snapshot AFTER the signal, so it can buy when the lead has just slipped under 1.5; the trader does not."""
    c, day, hh = key; t0 = int(U.datetime(*map(int, day.split("-")), int(hh[:2]), tzinfo=U.NY).timestamp())
    for ts, t1, b, a_ in bk.execute("SELECT ts, t1, bids_json, asks_json FROM books WHERE asset=? AND t0=?", (c, t0)):
        g = C["K"][c].signal(t0, t1, ts // 60 * 60)
        if C["ok"](g) and sum(p * z for p, z in (json.loads(a_) if g[0] else [(1 - p, z) for p, z in json.loads(b)]) if .5 < p <= .975 + 1e-9) >= 5: return True
    return False
miss = set(B2) - set(mine); check("it trades the paper record's windows, except where lead and price never qualified together", not any(together(k) for k in miss) and set(mine) <= set(B2), f"paper {len(B2)}, here {len(mine)}, left out {sorted(miss)}"); check("same side as the paper record", all(B2[k].side == mine[k][2] for k in set(B2) & set(mine))); check("one trade a window, nothing sent in dry mode", len(X) == len({(x[0], x[1]) for x in X}) and dry.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0)
check("results are Polymarket's", all(x[5] == int(OUT[(x[0], x[1])] == (x[2] == "Up")) for x in X if x[5] is not None and (x[0], x[1]) in OUT))
# 3
live = play(make("live", cash=100)); Y = rows(live); print("\nlive with the fake sidecar, $10:"); [print("  ", y) for y in Y]; print("   first messages:", *live.msgs[:4], sep="\n     ")
check("live takes the same windows as dry", {y[:3] for y in Y} == {x[:3] for x in X}, f"{len(Y)} against {len(X)}"); check("no trade costs more than $10", all(y[3] <= 10.0001 for y in Y)); q = live.db.execute("SELECT price, size, side, order_type FROM clob_orders").fetchall(); check("orders: buys, limit 0.975 or less, 5+ shares", q and all(p <= .975 + 1e-9 and z >= 5 and s == "buy" for p, z, s, o in q))
# 4
f = X[0]; w0, w1 = f[1], f[1] + 14400; later = [x for x in X if x[1] > f[1]]
t = make(); t.outcome = {(f[0], f[1]): int(f[2] != "Up")}; play(t); Z = rows(t); check("a loss stops it: no further live trades, later ones reported as MISSED", len([z for z in Z if z[1] > f[1]]) == 0 and any("STOPPED after this loss" in m for m in t.msgs) and any("MISSED (stopped after a loss)" in m for m in t.msgs), f"{len(Z)} trade(s), loss {Z[0][6]:.2f}")
def res(t):
    if CLK[0] > w1 + 1500 and not getattr(t, "r", 0): t.r = 1; open(t.a.resume_file, "w").close()
t = make(); t.outcome = {(f[0], f[1]): int(f[2] != "Up")}; play(t, hook=res); check("touching the resume file starts it again", len(rows(t)) > 1 and not os.path.exists(t.a.resume_file), f"{len(rows(t))} trades")
t = play(make(cash=3), w0, w1); check("low cash: no order, one MISSED message", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and sum("not enough free cash" in m for m in t.msgs) in (1, 2), str([m[:60] for m in t.msgs]))
t = play(make(cash=None), w0, w1); check("no wallet reading: no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("no wallet reading" in m for m in t.msgs))
t = make(); t.beat = False; play(t, w0, w1); check("dead sidecar: no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("sidecar is not responding" in m for m in t.msgs))
t = make(); t.askpx = 0.99; play(t, w0, w1); check("last look: price gone, no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("moved away" in m for m in t.msgs))
t = make(); t.askpx = 0.60; play(t, w0, w1); check("last look: sudden drop, no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("dropped suddenly" in m for m in t.msgs))
t = make(); t.spotpx = 1.0 if f[2] == "Up" else 9e9; play(t, w0, w1); check("last look: lead reversed, no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("lead shrank" in m for m in t.msgs))
for how, nm in (("none", "an order that does not fill is cancelled"), ("reject", "a rejected order")):
    t = make(); t.fill = how; play(t, w0, w1); n = t.db.execute("SELECT COUNT(*) FROM clob_orders WHERE status IN ('canceled','rejected')").fetchone()[0]; o = t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0]; check(f"{nm}; at most 3 tries a coin", n == o and 1 <= o <= 6 and not rows(t), f"{o} orders")
t = make(); open(t.a.kill_file, "w").close(); play(t, w0, w1); check("kill file: no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0)
t = make(); play(t, w0, w1 - 1900); n1 = len(rows(t)); t2 = make(db=t.a.db); play(t2, w1 - 6000, w1); check("a restart does not trade the same window twice", len(rows(t2)) == len({(r[0], r[1]) for r in rows(t2)}) and len(rows(t2)) >= n1, f"{n1} before, {len(rows(t2))} after")
t = make("dry"); t.hk = 0
def sw(t):
    if CLK[0] > w1 and not t.hk: t.hk = 1; open(t.a.mode_file, "w").write("live")
play(t, hook=sw); m_ = {(r[1] > w1, r[9]) for r in rows(t)}; check("switching the mode file goes live from the next window", (False, "live") not in m_ and any("mode changed to LIVE" in m for m in t.msgs), str(m_))
print("\nALL PASS" if not BAD else f"\nFAILED: {BAD}"); sys.exit(bool(BAD))
