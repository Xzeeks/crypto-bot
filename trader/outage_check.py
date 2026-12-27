#!/usr/bin/env python3
"""outage_check.py — what live_trader.py does when Binance goes offline (added 2026-12-27). No network, no orders.
    python trader/outage_check.py [--data-dir research/data]
Uses the real outages of 2020-21 and made-up ones, on real candles, with a simulated clock. Prints PASS/FAIL and exits 1 on any failure."""
import argparse, math, os, sqlite3, sys, tempfile
from datetime import date, datetime, timedelta
import duckdb, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--trader", default=None, help="another copy of live_trader.py to test"); A = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); T = tempfile.mkdtemp(prefix="outage_"); CLOCK = [0.0]; K = {}
for asset, pre in (("bitcoin", "btc"), ("ethereum", "eth")): d = duckdb.connect(os.path.join(A.data_dir, f"census_{pre}.duckdb"), read_only=True); k = d.execute("SELECT open_ts, high, low, close FROM klines ORDER BY 1").df(); d.close(); K[asset] = [k[c].values for c in ("open_ts", "high", "low", "close")]
b = os.path.join(T, "books.sqlite"); sqlite3.connect(b).close()
sys.path.insert(0, os.path.dirname(HERE)); sys.argv = ["live_trader.py", "--books", b, "--db", T + "/t.sqlite", "--mode-file", T + "/mode", "--kill-file", T + "/K", "--lark", T + "/none.json", "--resume-file", T + "/R", "--auto-size", "--second-trades", "--last-look"]
src = A.trader or os.path.join(HERE, "live_trader.py"); ns = {"__name__": "sim", "__file__": os.path.join(HERE, "live_trader.py")}; exec(compile(open(src).read(), "live_trader.py", "exec"), ns); ns["now"] = lambda: CLOCK[0]; ns["log"].setLevel("CRITICAL"); NY = ns["NY"]; P = ns["PRICES"]; db = ns["db"]; CUT = []; SAID = []; FROZEN = [None]
ns["ALERT"].send = lambda m, **k: SAID.append(m)
def fake(asset, start, limit=1000):
    t, h, l, c = K[asset]; end = min(CLOCK[0], FROZEN[0] or 9e18); i = int(np.searchsorted(t, int(start))); out = []
    while i < len(t) and t[i] <= end and len(out) < limit:
        if not any(x <= t[i] < y for x, y in CUT): out.append((int(t[i]), float(h[i]), float(l[i]), float(c[i])))
        i += 1
    return out
P._get = fake; ok = True
def reset(): [P.k[a].clear() for a in P.k]; [P.dc[a].clear() for a in P.dc]; CUT.clear(); SAID.clear(); FROZEN[0] = None
def check(n, c, d=""): global ok; ok &= bool(c); print(("PASS  " if c else "FAIL  ") + n + (f"  [{d}]" if d else ""))
at = lambda *a: int(datetime(*a, tzinfo=NY).timestamp())
# 1. no outage: the volatility is what it always was
def plain(asset, d):
    t, _, _, c = K[asset]; v = []
    for i in range(31): x = d - timedelta(days=i); m = at(x.year, x.month, x.day); j = np.searchsorted(t, m); assert t[j] == m; v.append(c[j])
    r = np.diff(np.log(v[::-1])); return round(float(r.std(ddof=1)) * math.sqrt(365) * 100, 1)
reset(); CLOCK[0] = at(2026, 11, 27, 18); ds = [date(2026, 11, 27) - timedelta(days=i) for i in range(60)]; check("no outage: volatility unchanged on 60 days, both assets", all(P.rv(a, d) == plain(a, d) for a in P.k for d in ds))
# 2. the real outages at New York midnight (on 2021-02-11 Binance was back exactly at midnight, so that price exists)
for y, m, dd in ((2020, 4, 25), (2020, 6, 28), (2021, 4, 20), (2021, 8, 13)):
    reset(); CLOCK[0] = at(y, m, dd, 18) + 29 * 86400; v = [P.rv("bitcoin", date(y, m, dd) + timedelta(days=i)) for i in range(30)]; mp = P.midnight_price("bitcoin", date(y, m, dd)) if hasattr(P, "midnight_price") else None; j = np.searchsorted(K["bitcoin"][0], at(y, m, dd)) - 1
    check(f"outage of {y}-{m:02d}-{dd:02d}: volatility known on all of the next 30 days", None not in v and mp == K["bitcoin"][3][j], f"unknown on {sum(x is None for x in v)} days; {v[0]}..{v[-1]}")
# 3. an outage still going on is not papered over
reset(); m0 = at(2026, 11, 20); CUT.append((m0 - 1800, m0 + 7200)); CLOCK[0] = m0 + 3600; check("outage still going on: volatility stays unknown", P.rv("bitcoin", date(2026, 11, 20)) is None); CLOCK[0] = m0 + 7500; check("  and is known once Binance is back", P.rv("bitcoin", date(2026, 11, 20)) is not None)
# 4. no new trade on an event day with missing minutes; the next day is normal
P.refresh("bitcoin"); CLOCK[0] = m0 + 18 * 3600; P.refresh("bitcoin"); check("event day with missing minutes: no new trade", P.touched("bitcoin", "↑", 9e9, m0, CLOCK[0])); m1 = at(2026, 11, 21); CLOCK[0] = m1 + 18 * 3600; P.refresh("bitcoin"); check("  the next event day: trades again", P.touched("bitcoin", "↑", 9e9, m1, CLOCK[0]) is False)
# 5. settling an open trade across an outage
def pos(k_, d_): db.execute("DELETE FROM positions"); db.execute("INSERT INTO positions (mode, code, asset, event_date, direction, strike, side, status, cost, shares, fee, window_start, entry_ts) VALUES ('live', ?, 'bitcoin', ?, ?, ?, 'no', 'filled', 50, 52.6, 0.02, ?, ?)", ("sellUp" if d_ == "↑" else "sellDn", D.isoformat(), d_, k_, m0, m0 + 15 * 3600))
res = lambda: db.execute("SELECT outcome FROM positions").fetchone()[0]
t, h, l, c = K["bitcoin"]
for i in range(1, 60):                                             # the latest day whose high came after 17:00 New York
    D = date(2026, 11, 27) - timedelta(days=i); m0, e0 = at(D.year, D.month, D.day), at(*(D + timedelta(days=1)).timetuple()[:3]); w = (t >= m0) & (t < e0); hi = float(h[w].max()); tmax = int(t[w][np.argmax(h[w])])
    if tmax > m0 + 17 * 3600: break
print(f"      (settling checks on {D}: BTC high {hi:,.0f} at {datetime.fromtimestamp(tmax, NY):%H:%M} New York)")
def run(k_, d_, cut, clocks, frozen=None):
    reset(); pos(k_, d_); CUT.extend(cut); FROZEN[0] = frozen; o = []
    for x in clocks: CLOCK[0] = x; P.refresh("bitcoin"); ns["settle"](); o.append(res())
    return o
gap = [(m0 + 16 * 3600, m0 + 16.5 * 3600)]
r = run(hi * 1.05, "↑", gap, [e0 + 150, e0 + 1700, e0 + 1900]); check("not reached, 30 minutes missing: waits, then WON", r == [None, None, 1], str(r)); check("  the message says to check it on Polymarket", any("no data for 30 minute" in x for x in SAID))
r = run(hi, "↑", gap, [tmax + 130]); check("reached after the outage: LOST at once", r == [0], str(r)); check("  and the loss stop sees it", ns["losses_since_resume"]("live")[0] == 1 if "losses_since_resume" in ns else db.execute("SELECT COUNT(*) FROM positions WHERE mode='live' AND outcome=0 AND cost>0").fetchone()[0] == 1)
r = run(hi * 1.05, "↑", [], [e0 + 60, e0 + 150]); check("no outage: settles 2 minutes after the day, as before", r == [None, 1], str(r)); check("  with no note", not any("no data for" in x for x in SAID))
r = run(hi * 1.05, "↑", [], [e0 + 3600, e0 + 9000], frozen=e0 - 7200); check("price feed frozen before the day ended: never booked as a win", r == [None, None], str(r))
print("ALL PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
