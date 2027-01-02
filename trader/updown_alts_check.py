#!/usr/bin/env python3
"""updown_alts_check.py — offline checks of updown_trader.py with SOL and XRP added (--coins btc,eth,sol,xrp). No network, no orders.
    python trader/updown_alts_check.py        (needs research/data: sol_hit/xrp_hit/btc/eth candles, books_updown.sqlite, books_updown_more.sqlite)
The signal and the risk against a separate calculation from the same candles; the real logged books; then the same books with every offer set to 62c, so that there are trades to check."""
import json, math, os, sqlite3, sys, tempfile
import duckdb, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R); from trader import updown_trader as U
D = os.path.join(R, "research/data"); P = lambda n: os.path.join(D, n); BAD = []; COINS = ["btc", "eth", "sol", "xrp"]
def check(n, ok, extra=""): print(("PASS " if ok else "FAIL ") + n + (f"  {extra}" if extra else "")); BAD.extend([] if ok else [n])
ALL, ARR = {}, {}
for c in COINS:
    k = {}
    for f in (f"{c}_hit.duckdb", f"{c}_above.duckdb"):
        if os.path.exists(P(f)): d = duckdb.connect(P(f), read_only=True); k.update({r[0]: r for r in d.execute("SELECT open_ts, high, low, close FROM klines").fetchall()}); d.close()
    ALL[c] = k; t0 = min(k); x = pd.Series(np.nan, index=range(t0, max(k) + 60, 60)); x.loc[list(k)] = [v[3] for v in k.values()]; r2 = np.log(x.ffill(limit=2)).diff() ** 2; ARR[c] = (t0, np.sqrt(r2.rolling(43200, min_periods=42336).mean()).values, np.sqrt(r2.rolling(240, min_periods=200).mean()).values)
CLK = [0.0]; HOOK = [lambda: None]; U.now = lambda: CLK[0]; U.time.sleep = lambda x: CLK.__setitem__(0, CLK[0] + x) or HOOK[0](); U.Minutes.fetch = lambda s, c, a: [ALL[c][t] for t in range(int(a), int(a) + 60000, 60) if t in ALL[c] and t + 60 <= CLK[0]]
f = duckdb.connect(P("updown_more.duckdb"), read_only=True); MK = f.execute("SELECT asset, t0, t1, outcome FROM markets WHERE win_min = 240 ORDER BY t0").fetchall(); f.close(); OUT = {(a, t): o for a, t, _, o in MK}; f = duckdb.connect(P("updown.duckdb"), read_only=True); OUT.update({(a, t): o for a, t, o in f.execute("SELECT asset, t0, outcome FROM markets WHERE win_min = 240").fetchall()}); f.close()
px = U.Minutes(); n = bad = 0; full = U.Minutes.vols
for a, t0, t1, _ in [m for m in MK if m[2] < max(ALL["sol"]) - 60][-60::5]:
    px.k[a] = {t: (v[3], (v[1] + v[2] + v[3]) / 3) for t, v in ALL[a].items() if t1 - 45000 * 60 < t < t1}
    for L in (118, 75, 33):
        t = t1 - L * 60; g = px.lead(a, t0, t1, t + 20); b, s30, s4 = ARR[a]; j = (t - 60 - b) // 60; r = ALL[a][t0 - 60]; mv = math.log(ALL[a][t - 60][3] / ((r[1] + r[2] + r[3]) / 3)); n += 1; bad += not (g and g["up"] == (mv > 0) and abs(g["z30"] - abs(mv) / s30[j] / math.sqrt(L)) < 1e-6 and abs(g["z4"] - abs(mv) / s4[j] / math.sqrt(L)) < 1e-6)
check(f"SOL/XRP signal equals a separate calculation at {n} moments", n >= 30 and bad == 0, f"{bad} differ")
def fast(s, c, m): b, s30, s4 = ARR[c]; j = (m - b) // 60; return None if not 0 <= j < len(s30) or not (s30[j] > 0 and s4[j] > 0) else (float(s30[j]), float(s4[j]))
U.Minutes.vols = fast; B = {k: sqlite3.connect(f"file:{P(n)}?mode=ro", uri=True) for k, n in (("books", "books_updown.sqlite"), ("more", "books_updown_more.sqlite"))}; lo = B["more"].execute("SELECT MIN(ts) FROM books WHERE family='updown4h'").fetchone()[0]; END = min(max(ALL[c]) for c in COINS) - 120
T4 = sorted({x for x, in B["more"].execute("SELECT ts FROM books WHERE family='updown4h' AND t1 - ts BETWEEN 1700 AND 7300")}); T4 = [t for t in T4 if t < END]; TK = [t for i, t in enumerate(T4) if i == 0 or t - T4[i - 1] > 20]; TOK = {}; FILL = [x for x, in B["books"].execute("SELECT DISTINCT ts FROM books WHERE asset='btc' AND ts BETWEEN ? AND ? ORDER BY ts", (TK[0], END))][::8]; ALLT = sorted(set(TK) | {t for t in FILL if min(abs(t - x) for x in TK[max(0, np.searchsorted(TK, t) - 1):np.searchsorted(TK, t) + 1]) > 60})
for k, b in B.items():
    for fam, a, t0, u, d in b.execute("SELECT family, asset, t0, up_token, down_token FROM markets"): TOK[u], TOK[d] = (fam, a, t0, "Up"), (fam, a, t0, "Down")
class View:
    """a logger's file as it looked at the clock's time; cheap: every offer on both sides is 62c"""
    def __init__(s, b, cheap): s.b, s.cheap = b, cheap
    def execute(s, q, a):
        r = s.b.execute(q.replace("WHERE b.asset=?", "WHERE b.asset=? AND b.ts<=?"), a + (CLK[0],)).fetchone()
        if r and s.cheap: r = (*r[:3], "[[0.38, 500]]", "[[0.62, 500]]", *r[5:])
        return type("C", (), dict(fetchone=lambda _: r))()
class T(U.Trader):
    lose = False; cheap = True
    def spot(s, c): return ALL[c][int(CLK[0]) // 60 * 60 - 60][3]
    def ask(s, tok): return .62
    def result(s, c, t0):
        if CLK[0] < t0 + 14490: return None
        if s.lose: z = s.db.execute("SELECT side FROM ud_positions WHERE asset=? AND t0=? AND cost>0", (c, t0)).fetchone(); return int(z[0] != "Up")
        return OUT.get((c, t0))
def make(mode="live", cash=1000., extra=()):
    d = tempfile.mkdtemp(); a = U.parser().parse_args(["--db", d + "/t.sqlite", "--mode-file", d + "/mode", "--kill-file", d + "/kill", "--resume-file", d + "/resume", "--lark", d + "/none", "--rule", "price", "--coins", ",".join(COINS), "--size", "10", "--stop-drop", "60", *extra])
    if mode == "live": open(a.mode_file, "w").write("live")
    t = T(a); t.msgs = []; t.seen = set(); t.lark.send = lambda x, key=None, every=3600: None if key is not None and (key in t.seen or t.seen.add(key)) else t.msgs.append(x); t.cash0 = cash; t.db.execute("CREATE TABLE IF NOT EXISTS clob_wallet_cash(id INTEGER PRIMARY KEY, balance_usd REAL, raw TEXT, ts TEXT)"); return t
def side(t):
    def go():
        t.db.execute("UPDATE clob_executor_heartbeat SET last_ts=?", (U.iso(),)); t.db.execute("INSERT OR REPLACE INTO clob_wallet_cash VALUES (1, ?, '', ?)", (t.cash0, U.iso()))
        for q, p, z in t.db.execute("SELECT id, price, size FROM clob_orders WHERE status='pending'").fetchall(): t.db.execute("UPDATE clob_orders SET status='filled', filled_size=?, avg_fill_price=? WHERE id=?", (z, .62, q)); t.cash0 -= z * .62
    return go
def play(t, ticks, cheap=True, more=None):
    HOOK[0] = side(t); t.books, t.more = View(B["books"], cheap), None if more == "missing" else more or View(B["more"], cheap)
    for k in ticks: CLK[0] = max(CLK[0], k + 3) if k != ticks[0] else k + 3; HOOK[0](); t.step()
    t.early = list(t.msgs); CLK[0] = ticks[-1] + 9000;      # a jump of the clock, only to settle what is open
    t.asked.clear(); HOOK[0](); t.step(); return t
rows = lambda t: t.db.execute("SELECT asset, t0, side, token, cost, avg_px, risk, outcome, pnl, limit_px, t1, entry_ts FROM ud_positions WHERE cost>0 ORDER BY t0, asset").fetchall()
t = play(make("dry"), ALLT, cheap=False); X = rows(t); print(f"   real logged books since {U.datetime.fromtimestamp(lo, U.NY):%m-%d}: " + (", ".join(f"{x[0]} {U.datetime.fromtimestamp(x[1], U.NY):%m-%d %H:00} {x[2]} at {x[5]:.3f}" for x in X) or "no trades")); check("real books: every trade inside its limit, no order sent in dry mode", all(.6 <= x[5] <= min(.99, 1 - 2 * x[6]) + 1e-9 for x in X) and t.db.execute("SELECT COUNT(*) FROM clob_orders").fetchone()[0] == 0); check("no alarm about silent loggers or unreadable books", not any("snapshot for 15" in m or "cannot be read" in m or "minutes are missing" in m for m in t.early), str(t.early[:2]))
t = play(make(), TK); Y = rows(t); cnt = {c: sum(y[0] == c for y in Y) for c in COINS}; check("62c offers: all four coins trade", all(cnt.values()), str(cnt)); check("each order is for the right coin, window and side, and never a daily market", all(TOK[y[3]] == ("updown4h", y[0], y[1], y[2]) for y in Y)); check("one trade a coin and window, $10 or less, 4-hour windows, 30-120 minutes left", len({y[:2] for y in Y}) == len(Y) and all(y[4] <= 10.0001 and y[10] - y[1] == 14400 and 1740 <= y[10] - y[11] <= 7260 for y in Y)); noon = [y for y in Y if U.datetime.fromtimestamp(y[1], U.NY).hour == 12 and y[0] in U.MORE]; check("the noon window, where a daily market starts at the same second, is read from the 4-hour market", len(noon) > 0, f"{len(noon)} trades"); st = [y for y in Y if y[7] is not None]; check("results are Polymarket's", len(st) > 10 and all(y[7] == int(OUT[(y[0], y[1])] == (y[2] == "Up")) for y in st), f"{len(st)} settled")
w = max({y[1] for y in Y}, key=lambda z: sum(y[1] == z for y in Y)); tk = [k for k in TK if w < k < w + 14400]; t = play(make(cash=25.), tk); Z = rows(t); check("$25 in the wallet: two trades, the rest reported as MISSED", len(Z) == 2 and sum("not enough free cash" in m for m in t.msgs) >= 1, f"{len(Z)} trades, messages: {sum('MISSED' in m for m in t.msgs)}")
t = make(); t.lose = True; play(t, TK); Z = rows(t); tot = -sum(z[8] for z in Z); check("all losing: it stops, all coins together, once $60 down (orders of the same window can add to that)", 60 <= tot <= 100 and any("STOPPED: it is" in m for m in t.msgs) and any("MISSED (stopped: $" in m for m in t.msgs), f"{len(Z)} losses, ${-tot:.2f}"); print("   " + next(m for m in t.msgs if "Still trading" in m).replace("\n", " | "))
class Broken:
    def execute(s, *a): raise sqlite3.OperationalError("unable to open database file")
t = play(make(), TK[:400], more=Broken()); c_ = {y[0] for y in rows(t)}; check("the second logger's file unreadable: BTC and ETH go on, and it says so once a coin", c_ <= {"btc", "eth"} and len(c_) > 0 and sum("cannot be read" in m for m in t.msgs) == 2, str(c_))
t = play(make(extra=("--books-more", "/nowhere/x.sqlite")), TK[:400], more="missing"); c_ = {y[0] for y in rows(t)}; check("the second logger's file not there at all: the same", c_ <= {"btc", "eth"} and len(c_) > 0 and sum("cannot be read" in m for m in t.msgs) == 2, str(c_))
t = make(extra=("--coins", "btc,eth")); play(t, TK[:400]); check("--coins btc,eth trades only those two", {y[0] for y in rows(t)} == {"btc", "eth"})
q = t.logged_now; a_ = []
for hh, mm, want in ((8, 30, False), (9, 45, False), (10, 5, True), (11, 30, True)): CLK[0] = U.datetime(2026, 12, 30, hh, mm, tzinfo=U.NY).timestamp(); a_.append(q("sol") == want and q("btc"))
check("silence of SOL/XRP books is only an alarm in the part of a window that is logged", all(a_))
for bad_ in (["--coins", "btc,doge"], ["--rule", "lead"]):
    try: make(extra=bad_); ok = False
    except SystemExit: ok = True
    check(f"refuses to start with {' '.join(bad_)}", ok)
t = make(); CLK[0] = TK[5] + 3; HOOK[0] = side(t); t.books, t.more = View(B["books"], True), View(B["more"], True); t0 = B["more"].execute("SELECT t0 FROM books WHERE asset='sol' AND family='updown4h' AND ts<=? ORDER BY ts DESC LIMIT 1", (TK[5],)).fetchone()[0]; m_ = int(CLK[0]) // 60 * 60 - 60; old = ALL["sol"][t0 - 60]; z = ALL["sol"][m_][3]; ALL["sol"][t0 - 60] = (t0 - 60, z, z, z); t.consider("sol", None); tie = list(t.msgs); ALL["sol"][t0 - 60] = old
check("price exactly at the opening price: no trade and no false alarm", not tie and not rows(t), str(tie)); t = make(); t.books, t.more = View(B["books"], True), View(B["more"], True); old = ALL["sol"].pop(t0 - 60); t.consider("sol", None); ALL["sol"][t0 - 60] = old; check("the opening minute really missing: no trade, and it says so", not rows(t) and any("minutes are missing" in m for m in t.msgs))
print("\nALL PASS" if not BAD else f"\nFAILED: {BAD}"); sys.exit(bool(BAD))
