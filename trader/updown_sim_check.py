#!/usr/bin/env python3
"""updown_sim_check.py — offline checks of updown_trader.py. No network, no orders: prices, books, the order sidecar and the clock are stand-ins.
    python trader/updown_sim_check.py            the first live rule (--rule lead)
    python trader/updown_sim_check.py --price    the price rule (--rule price), live from 2026-12-31            (needs research/data: *_hit/_above.duckdb, updown.duckdb, books_updown.sqlite)
1 the signal equals the frozen paper rule's (c62) minute by minute; 2 dry run over every logged window; 3 the same run live with a fake sidecar;
4 the safeguards: loss -> stop -> resume, low cash, no wallet reading, dead sidecar, last look, unfilled order, kill file, mode switch, restart."""
import contextlib, io, json, os, random, runpy, sqlite3, sys, tempfile
import duckdb
PRICE = "--price" in sys.argv; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); from trader import updown_trader as U
D = os.path.join(R, "research/data"); P = lambda n: os.path.join(D, n); BAD = []
def check(n, ok, extra=""): print(("PASS " if ok else "FAIL ") + n + (f"  {extra}" if extra else "")); BAD.extend([] if ok else [n])
with contextlib.redirect_stdout(io.StringIO()): sys.argv = ["c62", "--data-dir", D]; C = runpy.run_path(os.path.join(R, "research/scripts/c62_updown_paper.py"))
ALL = {}
for c in ("btc", "eth"):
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
def fast(self, coin, m):
    """The same two volatilities from the paper rule's arrays (check 1 has just shown they are equal): summing 30 days of minutes at every snapshot made this file take many minutes."""
    k = C["K"][coin]; j = (m - k.t0) // 60; return None if j < 0 or j >= k.n or not (k.s30[j] > 0 and k.s4[j] > 0) else (float(k.s30[j]), float(k.s4[j]))
U.Minutes.vols = fast
bk = sqlite3.connect(f"file:{P('books_updown.sqlite')}?mode=ro", uri=True); TICKS = [x[0] for x in bk.execute("SELECT ts FROM books ORDER BY ts")]; END = max(ALL["btc"]) - 120; TICKS = [t for t in TICKS if t < END]; _w = dict(bk.execute("SELECT ts, t1 FROM books")); TICKS = [t for i, t in enumerate(TICKS) if 27 <= (_w[t] - t) / 60 <= 123 or i % 20 == 0]; WIN = bk.execute("SELECT DISTINCT asset, t0, t1 FROM books WHERE t1 < ? ORDER BY t0", (END,)).fetchall()
def book_at(token_t):
    tok, t = token_t; r = bk.execute("SELECT b.bids_json, b.asks_json, m.up_token FROM books b JOIN markets m ON m.asset=b.asset AND m.t0=b.t0 WHERE (m.up_token=? OR m.down_token=?) AND b.ts<=? ORDER BY b.ts DESC LIMIT 1", (tok, tok, t)).fetchone(); return min(p for p, z in json.loads(r[1])) if r[2] == tok else round(1 - max(p for p, z in json.loads(r[0])), 4)
class T(U.Trader):
    """stand-ins: the logged books cut at the clock, Polymarket's results, a sidecar that fills at the best price."""
    fill = "full"; outcome = {}; askpx = None; spotpx = None; msgs = None
    def spot(s, coin): return s.spotpx or ALL[coin][int(CLK[0]) // 60 * 60 - 60][3]
    def ask(s, token): return s.askpx or book_at((token, CLK[0]))
    def result(s, coin, t0): o = s.outcome.get((coin, t0), OUT.get((coin, t0))); return o if CLK[0] > t0 + 14400 + 90 else None
def make(mode="live", cash=100.0, size=10.0, db=None, extra=()):
    tmp = tempfile.mkdtemp(); a = U.parser().parse_args(["--books", P("books_updown.sqlite"), "--db", db or tmp + "/t.sqlite", "--mode-file", tmp + "/mode", "--kill-file", tmp + "/kill", "--resume-file", tmp + "/resume", "--lark", tmp + "/none", "--size", str(size), "--rule", "price" if PRICE else "lead", *extra])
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
if PRICE:
    n = bad = 0
    for a_, t0, t1, _ in rnd.sample([m for m in MK if m[2] < max(ALL["btc"]) - 60], 60):
        for L in (120, 88, 45, 31):
            w = C["K"][a_].signal(t0, t1, t1 - L * 60)
            if w: ny = U.datetime.fromtimestamp(t0, U.NY); n += 1; bad += abs(U.risk(w[1], w[2], t0, w[3]) - C["loss"](w[1], w[2], float(ny.weekday() >= 5), float(ny.hour == 20), w[3])) > 1e-12
    check(f"risk equals the paper model at {n} minutes", bad == 0, f"{bad} differ"); import pandas as pd
    dry = play(make("dry", size=50)); X = rows(dry); print(f"\n{len(WIN)} logged windows; dry trades at $50:"); [print("  ", x) for x in X]; nk = lambda a_, t0: (a_, U.datetime.fromtimestamp(t0, U.NY).strftime("%Y-%m-%d"), U.datetime.fromtimestamp(t0, U.NY).strftime("%H:00")); pp = pd.read_pickle(P("c78_p_books.pkl")); lastday = nk("btc", END - 14400)[1]; B2 = {(r_.asset.lower(), r_.day, r_.window): r_ for r_ in pp.itertuples()}; mine = {nk(x[0], x[1]): x for x in X}
    LIM = lambda g, t0: min(.99, 1 - 2 * U.risk(g[1], g[2], t0, g[3]))
    def possible(key, sure=False):
        """a snapshot at which lead, risk and offer all qualified for the trader (best offer 60c or more, 5 shares inside the limit)"""
        c, day, hh = key; t0 = int(U.datetime(*map(int, day.split("-")), int(hh[:2]), tzinfo=U.NY).timestamp())
        for ts, t1, b, a_ in bk.execute("SELECT ts, t1, bids_json, asks_json FROM books WHERE asset=? AND t0=?", (c, t0)):
            h_ = []                                                    # as in together(): the trader may be on either minute mark when it sees a snapshot
            for o_ in (0, 3):
                g = C["K"][c].signal(t0, t1, (ts + o_) // 60 * 60)
                if not g or not 30 <= g[3] <= 120 or min(g[1], g[2]) < .3 or LIM(g, t0) < .6: h_.append(False); continue
                lv = sorted(json.loads(a_)) if g[0] else [(round(1 - p, 4), z) for p, z in sorted(json.loads(b), reverse=True)]; h_.append(bool(lv and lv[0][0] >= .6 and sum(z for p, z in lv if p <= LIM(g, t0) + 1e-9) >= 5.05))
            if (all(h_) if sure else any(h_)): return True
        return False
    miss, more = set(B2) - set(mine), set(mine) - set(B2); check("it trades every window in which lead, risk and offer qualified at the moment it looked (the paper record buys on a signal a minute old: see c83)", not any(possible(k, True) for k in miss), f"paper {len(B2)}, here {len(mine)}, shared {len(set(B2) & set(mine))}, only paper {sorted(miss)}, only here {sorted(more)}"); check("anything extra is a trade the rule allows", all(possible(k) for k in more)); check("same side as the paper record", all(B2[k].side == mine[k][2] for k in set(B2) & set(mine)))
    d_ = dry.db.execute("SELECT avg_px, limit_px, risk, min_left, mv30, mv4, rule FROM ud_positions").fetchall(); check("every price is 60c-99c and inside 1 - 2 x its risk", d_ and all(.6 <= x[0] <= x[1] + 1e-9 <= min(.99, 1 - 2 * x[2]) + 2e-9 and 30 <= x[3] <= 120 and min(x[4], x[5]) >= .3 and x[6] == "price" for x in d_)); check("one trade a window, nothing sent in dry mode", len(X) == len({(x[0], x[1]) for x in X}) and dry.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0); check("results are Polymarket's", all(x[5] == int(OUT[(x[0], x[1])] == (x[2] == "Up")) for x in X if x[5] is not None and (x[0], x[1]) in OUT))
    live = play(make("live", cash=1000)); Y = rows(live); print("\nlive with the fake sidecar, $10:"); [print("  ", y) for y in Y]; print("   first messages:", *live.msgs[:3], sep="\n     "); check("live takes the dry run's windows, unless the last look or the 5-share minimum said no", {y[:3] for y in Y} <= {x[:3] for x in X} | {y[:3] for y in Y if possible(nk(y[0], y[1]))} and len(Y) >= .7 * len(X), f"{len(Y)} against {len(X)}"); check("no trade costs more than $10", all(y[3] <= 10.0001 for y in Y)); q = live.db.execute("SELECT price, size, side, strategy_name FROM clob_orders").fetchall(); offered = {round(p, 4) for b, a_ in bk.execute("SELECT bids_json, asks_json FROM books") for p in [x[0] for x in json.loads(a_)] + [1 - x[0] for x in json.loads(b)]}; check("orders: buys, 60c-99c, 5+ shares, at prices that exist in the book", q and all(.6 <= p <= .99 and z >= 5 and s_ == "buy" and round(p, 4) in offered for p, z, s_, o in q))
    lose = {(x[0], x[1]): int(x[2] != "Up") for x in X} | {(y[0], y[1]): int(y[2] != "Up") for y in Y}
    t = make(cash=1000, extra=("--stop-drop", "25")); t.outcome = lose; play(t); Z = rows(t); k = next(i for i, m in enumerate(t.msgs) if "STOPPED: it is" in m); end3 = sorted(z[1] + 14400 for z in Z); check("ordinary losses do not stop it; it stops once down $25", any("Still trading" in m for m in t.msgs[:k]) and 3 <= len(Z) <= 5 and sum(z[6] for z in Z) <= -25, f"{len(Z)} losing trades, ${sum(z[6] for z in Z):.2f}"); check("then later trades are only reported as MISSED", any("MISSED (stopped: $" in m for m in t.msgs[k:]) and not any("order filled" in m for m in t.msgs[k + 2:])); print("     " + t.msgs[k].replace("\n", " | "))
    def res(t):
        if t.stopped() and not getattr(t, "r", 0): t.r = 1; open(t.a.resume_file, "w").close()
    t = make(cash=1000, extra=("--stop-drop", "25")); t.outcome = lose; play(t, hook=res); check("the resume file starts it again, counting from zero", len(rows(t)) > len(Z) and any("trading again" in m for m in t.msgs), f"{len(rows(t))} trades")
    f = Y[0]; w0, w1 = f[1], f[1] + 14400; nq = lambda t: t.db.execute("SELECT COUNT(*) FROM clob_orders WHERE token_id IN (SELECT token FROM ud_positions WHERE asset=?)", (f[0],)).fetchone()[0]
    t = play(make(cash=3), w0, w1); check("low cash: no order, MISSED", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("not enough free cash" in m for m in t.msgs)); t = make(); t.beat = False; play(t, w0, w1); check("dead sidecar: no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0 and any("sidecar is not responding" in m for m in t.msgs))
    t = make(); t.askpx = .995; play(t, w0, w1); check("last look: price gone, no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0); t = make(); t.spotpx = 1.0 if f[2] == "Up" else 9e9; play(t, w0, w1); check("last look: lead reversed, no order", nq(t) == 0 and any("lead shrank" in m for m in t.msgs))
    t = make(); L0 = f[8]; ref = C["K"][f[0]].ty[(w0 - C["K"][f[0]].t0) // 60 - 1]; t.spotpx = ref * (1.0006 if f[2] == "Up" else .9994); play(t, w1 - int(L0) * 60 - 60, w1 - int(L0) * 60 + 60); check("last look: lead nearly gone, the risk is worked out again and it stops", nq(t) == 0 and any("the risk went up" in m or "lead shrank" in m for m in t.msgs), str([m[-70:] for m in t.msgs if "LAST LOOK" in m][:1]))
    t = make(); g = dict(up=True, z30=2.0, z4=2.0, left=60.0); top, x_ = t.top(g, w0); check("best offer under 60c: no trade", t.plan([(.55, 100), (.7, 100)], top)[0] == 0 and t.plan([(.7, 100)], top)[0] > 0, f"pays up to {top:.3f} at risk {x_ * 100:.1f}%")
    t = make(); open(t.a.kill_file, "w").close(); play(t, w0, w1); check("kill file: no order", t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0)
    t = make(); play(t, w0, w1 - 1900); n1 = len(rows(t)); t2 = make(db=t.a.db); play(t2, w1 - 6000, w1); check("a restart does not trade the same window twice", len(rows(t2)) == len({(r_[0], r_[1]) for r_ in rows(t2)}) and len(rows(t2)) >= n1, f"{n1} before, {len(rows(t2))} after")
    tmp = tempfile.mkdtemp() + "/old.sqlite"; c_ = sqlite3.connect(tmp); c_.executescript(U.SCHEMA); c_.execute("INSERT INTO ud_positions(mode, asset, t0, t1, side, cost, shares, outcome, pnl, settled_ts, status) VALUES ('live','btc',1,2,'Up',10,11,0,-10,5,'filled')"); c_.commit(); c_.close(); t = make(db=tmp); check("the droplet's older ledger gets the new columns, and an old-rule loss does not count toward the new stop", t.drop()[0] == 0 and t.stopped() is None and {"rule", "risk"} <= {x[1] for x in t.db.execute("PRAGMA table_info(ud_positions)")})
    print("\nALL PASS" if not BAD else f"\nFAILED: {BAD}"); sys.exit(bool(BAD))
# 2
dry = play(make("dry", size=50)); X = rows(dry); print(f"\n{len(WIN)} logged windows, {len(TICKS):,} snapshots; dry trades at $50:"); [print("  ", x) for x in X]
pp = C.get("T2"); book2 = {(r.asset.lower(), int(r.t0) if hasattr(r, "t0") else None) for r in ()} ; import pandas as pd
B2 = {(r.asset.lower(), r.day, r.window): r for r in pp.itertuples()} if isinstance(pp, pd.DataFrame) else {}; mine = {(x[0], U.datetime.fromtimestamp(x[1], U.NY).strftime("%Y-%m-%d"), U.datetime.fromtimestamp(x[1], U.NY).strftime("%H:00")): x for x in X}
def together(key, sure=False):
    """was there a snapshot at which the lead AND the price qualified? The paper record buys one snapshot AFTER the signal, so it can buy when the lead has just slipped under 1.5; the trader does not."""
    c, day, hh = key; t0 = int(U.datetime(*map(int, day.split("-")), int(hh[:2]), tzinfo=U.NY).timestamp())
    for ts, t1, b, a_ in bk.execute("SELECT ts, t1, bids_json, asks_json FROM books WHERE asset=? AND t0=?", (c, t0)):
        hit = lambda g: C["ok"](g) and sum(z for p, z in (json.loads(a_) if g[0] else [(1 - p, z) for p, z in json.loads(b)]) if .5 < p <= .975 + 1e-9) >= 5
        h_ = [hit(C["K"][c].signal(t0, t1, (ts + o_) // 60 * 60)) for o_ in (0, 3)]      # snapshots land at :55-:58 and are seen up to 3 s later, so the trader may be on either minute mark; sure = it qualified on both
        if (all(h_) if sure else any(h_)): return True
    return False
miss = set(B2) - set(mine); check("it trades the paper record's windows, except where lead and price never qualified together", not any(together(k, True) for k in miss) and all(together(k) for k in set(mine) - set(B2)), f"paper {len(B2)}, here {len(mine)}, left out {sorted(miss)}"); check("same side as the paper record", all(B2[k].side == mine[k][2] for k in set(B2) & set(mine))); check("one trade a window, nothing sent in dry mode", len(X) == len({(x[0], x[1]) for x in X}) and dry.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0)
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
