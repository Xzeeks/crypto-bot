#!/usr/bin/env python3
"""c78_updown_two_paper.py — two PAPER candidates on the 4-hour "Up or Down" markets (BTC, ETH), frozen 2026-12-30 after c77_both_regimes.py.

    python research/scripts/c78_updown_two_paper.py [--data-dir research/data] > research/data/c78_updown_two_paper.txt

THE RULES (do not edit after the freeze; a changed rule is a new candidate). Both: 30-120 minutes left, at most one trade per window, up to $50, held to the end, no orders placed.
The risk is c62's frozen loss model (fitted on 2020-24 candles): the chance that the side now leading loses, from its lead on the 30-day and 4-hour measures and the time left.
  P  PRICE RULE     no fixed lead (0.3+ typical moves on both measures) and no fixed 97.5c limit. Buy the leading side at 60c or more when it is on offer at or below
                    1 - 2 x risk (never above 99c). First minute that qualifies. Taker, 0.01 fee.
  R  RESTING ORDER  a lead of 0.75+ on both measures. Each minute, rest a buy on the leading side at 1 - 3 x risk (60c to 98.5c, rounded down to a valid price: whole cents below
                    96c, tenths above) for one minute. Filled only for the dollars that really traded THROUGH it (at a worse price for the seller), $5 or more. No maker fee.
What to compare with: today's live rule (c62) over the same days. BOOK 1 uses real trades printed 15-75 s after the minute. BOOK 2 uses the logged order books: P walks what was on offer one
snapshot later; R only counts if the order would really have rested (the best offer was above it), then needs the same trades through it.
c77 tried several multiples (P: 1.25, 1.5, 2, 2.5, 3; R: 1.5, 2, 3), so the days before the freeze flatter these two.
P is weaker here than in c77 (+$121 against +$277 on the same days): c77 took a minute only when its AVERAGE price was inside the limit; here, as in c62 and as a real limit order
would, any trade inside the limit fills. Four extra $50 losers make the difference, so P's edge before the freeze is fragile. The stricter version is the one frozen."""
import contextlib, io, json, math, runpy, sqlite3, sys, os
import duckdb, numpy as np, pandas as pd
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args(); P_ = lambda n: os.path.join(a.data_dir, n)
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
Q = dict(left=(30, 120), cap=50.0, least=5.0, floor=.60, P=dict(lead=.3, k=2.0, top=.99), R=dict(lead=.75, k=3.0, top=.985), delay=15, span=60, frozen="2026-12-30")
sys.argv = ["c62", "--data-dir", a.data_dir]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "c62_updown_paper.py"))
K, M, loss, T0 = (g[k] for k in ("K", "M", "loss", "T1"))
F = duckdb.connect(P_("updown.duckdb"), read_only=True).execute("SELECT f.condition_id c, f.ts, f.price, f.size, f.side, f.label FROM fills f JOIN markets m USING (condition_id) WHERE m.win_min = 240 AND f.ts BETWEEN m.t1 - 7300 AND m.t1 - 1700 ORDER BY f.ts").df()
F["buyup"] = ((F.side == "BUY") == (F.label == "Up")).astype(float); F["pu"] = np.where(F.label == "Up", F.price, 1 - F.price); FG = {c: x[["ts", "pu", "size", "buyup"]].to_numpy(float) for c, x in F.groupby("c")}
def valid(p): return math.floor(p * 100 + 1e-9) / 100 if p < .96 else math.floor(p * 1000 + 1e-9) / 1000
def at(m, t):
    """The state at minute mark t: (leading side is Up, lead30, lead4, min left, lead %, risk) or None."""
    s = K[m.asset].signal(m.t0, m.t1, t)
    if not s or not Q["left"][0] <= s[3] <= Q["left"][1]: return None
    ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); return (*s, loss(s[1], s[2], float(ny.day_of_week >= 5), float(ny.hour == 20), s[3]))
def limP(s): x = min(Q["P"]["top"], 1 - Q["P"]["k"] * s[5]); return x if min(s[1], s[2]) >= Q["P"]["lead"] and x >= Q["floor"] else None
def bidR(s): x = valid(min(Q["R"]["top"], 1 - Q["R"]["k"] * s[5])); return x if min(s[1], s[2]) >= Q["R"]["lead"] and x >= Q["floor"] else None
def prints(c, t, up, taker_buys):
    """Prints 15-75 s after t as (price of the leading side, size): takers buying it, or takers giving it up."""
    f = FG.get(c)
    if f is None: return []
    i, j = np.searchsorted(f[:, 0], t + Q["delay"]), np.searchsorted(f[:, 0], t + Q["delay"] + Q["span"]); w = f[i:j]; w = w[(w[:, 3] == up) == taker_buys]; return [(q if up else 1 - q, z) for q, z in w[:, 1:3]]
def take(lv, lim):
    st = sh = 0.0
    for p, z in lv:
        if p > lim + 1e-9 or p < Q["floor"]: continue
        u = min(p * z, Q["cap"] - st)
        if u <= 1e-9: break
        st += u; sh += u / p
    return st, sh
def through(c, t, up, bid): return min(Q["cap"], sum(p * z for p, z in prints(c, t, up, False) if p < bid - 1e-9))
def row(m, s, px, st, fee):
    ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); f = st / px * .01 * px * (1 - px) if fee else 0.0; win = np.nan if m.outcome is None or m.outcome != m.outcome else float((m.outcome == 1) == s[0]); p = s[5]
    return dict(asset=m.asset.upper(), day=ny.strftime("%Y-%m-%d"), window=ny.strftime("%H:00"), side="Up" if s[0] else "Down", left=round(s[3]), lead30=round(s[1], 2), lead4=round(s[2], 2), price=round(px, 4), stake=round(st, 2), risk=round(p, 4), win=win, net=st * (win / px - 1) - f, exp_net=st * ((1 - p) / px - 1) - f)
def summary(T):
    if not len(T): return "no trades yet"
    T = T[T.net.notna()]; fw = T.day > Q["frozen"]; rows = []
    for lab, q in (("22 Nov - 14 Dec (used to pick it, loose prices)", T[T.day < "2026-12-15"]), (f"15 - 30 Dec (used to pick it, tight prices)", T[(T.day >= "2026-12-15") & ~fw]), (f"FORWARD (after {Q['frozen']})", T[fw]), ("  forward, BTC", T[fw & (T.asset == "BTC")]), ("  forward, ETH", T[fw & (T.asset == "ETH")])):
        if q.empty: rows.append({"book": lab, "trades": 0}); continue
        d = q.groupby("day").net.sum(); rows.append({"book": lab, "trades": len(q), "lost": int((q.win == 0).sum()), "expected lost": round(q.risk.sum(), 1), "avg price": round(q.price.mean(), 3), "avg stake $": round(q.stake.mean()), "net $": round(q.net.sum(), 2), "net/$ %": round(q.net.sum() / q.stake.sum() * 100, 2), "expected net $": round(q.exp_net.sum(), 2), "days": len(d), "worst day $": round(d.min(), 2)})
    return pd.DataFrame(rows).to_string(index=False)
A1, B1 = [], []
for m in M.itertuples():
    if (int(m.t1) - K[m.asset].t0) // 60 > K[m.asset].n or m.condition_id not in FG: continue
    dp = dr = False
    for L in range(Q["left"][1], Q["left"][0] - 1, -1):
        t = m.t1 - L * 60; s = at(m, t)
        if s is None: continue
        if not dp and (x := limP(s)) is not None:
            st, sh = take(prints(m.condition_id, t, s[0], True), x)
            if st >= Q["least"]: A1.append(row(m, s, st / sh, st, True)); dp = True
        if not dr and (x := bidR(s)) is not None:
            st = through(m.condition_id, t, s[0], x)
            if st >= Q["least"]: B1.append(row(m, s, x, st, False)); dr = True
        if dp and dr: break
A2, B2, cross = [], [], 0; b = P_("books_updown.sqlite"); nb = 0
if os.path.exists(b):
    c = sqlite3.connect(f"file:{b}?mode=ro", uri=True); Bk = pd.read_sql("SELECT ts, asset, t0, t1, condition_id, bids_json, asks_json FROM books WHERE t1 - ts BETWEEN 1500 AND 7500 ORDER BY asset, t0, ts", c); c.close(); oc = dict(zip(M.condition_id, M.outcome)); nb = Bk.condition_id.nunique()
    for (asset, t0, t1, cid), g_ in Bk.groupby(["asset", "t0", "t1", "condition_id"]):
        if (int(t1) - K[asset].t0) // 60 > K[asset].n: continue
        m = type("m", (), dict(asset=asset, t0=t0, t1=t1, outcome=oc.get(cid))); rs = list(g_.itertuples()); dp = dr = False; ask = lambda r, up: sorted(json.loads(r.asks_json)) if up else [(1 - p, z) for p, z in sorted(json.loads(r.bids_json), reverse=True)]
        for r, nx in zip(rs, rs[1:]):
            t = r.ts // 60 * 60; s = at(m, t)
            if s is None or nx.ts - r.ts > 150: continue
            if not dp and (x := limP(s)) is not None:
                st, sh = take(ask(nx, s[0]), x)
                if st >= Q["least"]: A2.append(row(m, s, st / sh, st, True)); dp = True
            if not dr and (x := bidR(s)) is not None:
                lv = ask(r, s[0])
                if lv and lv[0][0] <= x + 1e-9: cross += 1; continue      # it would have bought at once instead of resting: not this rule
                st = through(cid, t, s[0], x)
                if st >= Q["least"]: B2.append(row(m, s, x, st, False)); dr = True
A1, B1, A2, B2 = (pd.DataFrame(x) for x in (A1, B1, A2, B2)); SHOW = ["asset", "day", "window", "side", "left", "lead30", "lead4", "price", "stake", "risk", "win", "net"]
print(f"##### c78 two 4-hour up-or-down PAPER candidates, frozen {Q['frozen']}. No orders are placed. {len(M)} windows to {pd.Timestamp(int(M.t1.max()), unit='s')} UTC, {nb} of them with logged order books")
T0 = T0.assign(risk=T0.exp_loss); print("\n=== for comparison: TODAY'S LIVE RULE (c62), real trades ==="); print(summary(T0))
for nm, x, y in (("P  PRICE RULE: pay up to 1 - 2 x risk", A1, A2), ("R  RESTING ORDER at 1 - 3 x risk", B1, B2)):
    print(f"\n\n================ {nm} ================\n=== BOOK 1: real trades ==="); print(summary(x)); print("\n=== BOOK 2: logged order books (from 22 December) ==="); print(summary(y))
    if nm[0] == "R": print(f"minutes in which the order would have bought at once instead of resting (left out): {cross}")
    for lab, z in (("BOOK 1", x), ("BOOK 2", y)): f = z[z.day > Q["frozen"]] if len(z) else z; print(f"\nforward trades, {lab}:"); print(f[SHOW].tail(60).round(3).to_string(index=False) if len(f) else "none yet")
key = lambda x: set(zip(x.asset, x.day, x.window)) if len(x) else set(); print(f"\nwindows traded so far (BOOK 1): today's rule {len(key(T0))}, price rule {len(key(A1))} ({len(key(A1) & key(T0))} shared with today's rule), resting {len(key(B1))} ({len(key(B1) & key(T0))} shared, {len(key(B1) & key(A1))} shared with the price rule)")
for n, x in (("p_trades", A1), ("r_trades", B1), ("p_books", A2), ("r_books", B2)): x.to_pickle(P_(f"c78_{n}.pkl"))
