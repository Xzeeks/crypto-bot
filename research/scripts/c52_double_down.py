#!/usr/bin/env python3
"""c52_double_down.py — after the live rule has bought No, the market moves against it and No gets cheaper: buy more? (asked 2026-12-17)

    python research/scripts/c52_double_down.py > research/data/c52_double_down.txt

Same data and preparation as c38 / c50 / c51 (Polymarket chart prices, about 3 months; 7 years of candles for the odds), with c38's price
filter lifted so the path after an entry can be followed. Base book = the live rule: v1's windows and 24h conditions, level inside v1's
band and at least 2.25 typical moves away, No at 0.975 or less, first qualifying snapshot, one trade per asset, rule and day, $50.
ADD-ON: after the base entry, the first later snapshot of the SAME level (not yet touched) where No is at least d cents cheaper than the
base price. One add-on of $50 per base trade. Shown for every d, and split by where the level stands at that moment:
   'still passes'  it is still at least 2.25 typical moves away for the time now left (the rule would take it afresh)
   'too close'     it is nearer than that (the rule itself would refuse it)
'expected' = the add-on legs at their prices, each with its chance of losing taken from 7 years (touch rate of a level that many moves
away, from a window of about that many hours, under the rule's 24h condition) - as in c51.
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
here = os.path.dirname(os.path.abspath(__file__)); fp = os.path.join(here, "c38_vol_scaled_distance.py"); src = open(fp).read()
for o, n in (("Q = Q[(Q.no > 0.5) & (Q.no <= 0.975 + 1e-9)]", "Q = Q[(Q.no > 0.02) & (Q.no <= 0.999)]"), ("        for H in (9, 6):", "        for H in (9, 6, 4, 3, 2, 1):")):
    assert src.count(o) == 1, o; src = src.replace(o, n)
ns = {"__name__": "__main__", "__file__": fp}; argv = sys.argv; sys.argv = [argv[0]]
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "c38", "exec"), ns)
sys.argv = argv; Q, A, a, FED = ns["Q"], ns["A"], ns["a"], ns["FED"]; K = 2.25; HS = np.array([1, 2, 3, 4, 6, 9])
RULES = {"SELL UPSIDE": dict(up=True, band=(3, 7), hrs=(3, 9), r24=(-4, 2)), "SELL DOWNSIDE": dict(up=False, band=(4, 7), hrs=(2, 6), r24=(-2, 99))}
CUR = {(nm, H): np.sort((((X := A[(A.H == H) & (A.r24 >= R["r24"][0]) & (A.r24 <= R["r24"][1])]).up if R["up"] else X.dn) / X.tm).values) for nm, R in RULES.items() for H in HS}
def p_loss(nm, z, h): r = CUR[(nm, HS[np.argmin(np.abs(HS - h))])]; return 1 - np.searchsorted(r, z, side="left") / len(r)
net = lambda no, win: a.cap * ((1 / no - 1 if win else -1.0) - a.fee_rate * (1 - no))
BASE = []; ADD = []
for nm, R in RULES.items():
    w = (Q.up == R["up"]) & (Q.hours >= R["hrs"][0]) & (Q.hours <= R["hrs"][1]) & (Q.r24 >= R["r24"][0]) & (Q.r24 <= R["r24"][1]) & (Q.pct >= R["band"][0]) & (Q.pct <= R["band"][1]) & (Q.z >= K) & (Q.no <= 0.975 + 1e-9)
    if R["up"]: w &= ~Q.event_date.isin(FED)
    b = Q[w.values].groupby(["asset", "direction", "event_date"], as_index=False).first(); b["rule"] = nm; b["win"] = 1 - b.outcome; b["net"] = [net(n_, w_) for n_, w_ in zip(b.no, b.win)]; BASE.append(b)
    G = {k_: g for k_, g in Q[Q.condition_id.isin(b.condition_id)].groupby("condition_id")}
    for r in b.itertuples():
        g = G[r.condition_id]; g = g[g.ts > r.ts]; lowest = g.no.min() if len(g) else np.nan
        for d in (1, 2, 3, 5, 8, 12, 20):
            h = g[g.no <= r.no - d / 100 + 1e-9]
            if h.empty: continue
            x = h.iloc[0]; ADD.append(dict(rule=nm, asset=r.asset, event_date=r.event_date, strike=r.strike, d=d, base_no=r.no, no=x.no, hours=x.hours, pct=x.pct, z=x.z, win=r.win, mins_after=(x.ts - r.ts) / 60,
                                           passes=bool(x.z >= K and x.pct >= R["band"][0] and x.no <= 0.975), p=float(p_loss(nm, x.z, x.hours)), net=net(x.no, r.win), base_net=r.net))
B = pd.concat(BASE, ignore_index=True); D = pd.DataFrame(ADD); D["ev"] = a.cap * ((1 - D.p) * (1 / D.no - 1) - D.p - a.fee_rate * (1 - D.no))
days = sorted(Q.event_date.unique()); print(f"##### c52 double down. Chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}); ${a.cap:g} a leg")
print(f"\nBASE BOOK (the live rule): {len(B)} trades, {int((B.win == 0).sum())} lost, net ${B.net.sum():+.1f}")
def tab(x):
    return pd.Series({"add-ons": len(x), "% of base trades": round(len(x) / len(B) * 100), "lost": int((x.win == 0).sum()), "loss %": round((x.win == 0).mean() * 100, 1), "avg add price": round(x.no.mean(), 3), "break-even loss %": round((1 - x.no.mean()) * 100, 1),
                      "median moves away then": round(x.z.median(), 2), "median hrs left": round(x.hours.median(), 1), "realised net $": round(x.net.sum(), 1), "7y loss %": round(x.p.mean() * 100, 1), "expected net $": round(x.ev.sum(), 1)})
print("\n=== 1. ADD-ON at the first snapshot where No is d cents cheaper than the base price: all of them ===")
print(D.groupby("d").apply(tab, include_groups=False).to_string())
print("\n=== 2. split by whether the level STILL PASSES the rule at that moment ===")
print(D.assign(state=np.where(D.passes, "still passes (2.25+ moves)", "too close")).groupby(["d", "state"]).apply(tab, include_groups=False).to_string())
print("\n=== 3. by how close the level has come (all d of 2c or more, one row per add-on) ===")
x = D[D.d >= 2].copy(); x["zb"] = pd.cut(x.z, [-9, 1, 1.5, 2, 2.25, 3, 99], labels=["under 1 move", "1-1.5", "1.5-2", "2-2.25", "2.25-3", "3+"]); print(x.groupby("zb", observed=True).apply(tab, include_groups=False).drop(columns=["% of base trades"]).to_string())
print("\n=== 4. the base trades that LOST: was there an add-on signal first? ===")
L = B[B.win == 0]
if L.empty: print("none of the base trades lost in this sample, so the worst case of doubling down (twice the loss) never occurred here. Section 1's '7y loss %' is the guide to how often it would.")
else: print(L[["rule", "asset", "event_date", "strike", "no", "z"]].to_string(index=False)); print(D[D.event_date.isin(L.event_date) & (D.win == 0)].to_string(index=False))
print("\n=== 5. how far against it did winning base trades go? (lowest later No price minus the entry price, cents) ===")
low = []
for nm, R in RULES.items():
    b = B[B.rule == nm]; G = {k_: g for k_, g in Q[Q.condition_id.isin(b.condition_id)].groupby("condition_id")}
    for r in b.itertuples():
        g = G[r.condition_id]; g = g[g.ts > r.ts]; low.append((r.no - g.no.min()) * 100 if len(g) else 0.0)
s = pd.Series(low).clip(lower=0); print("share of base trades whose No price later fell by at least: " + "; ".join(f"{c}c: {(s >= c).mean() * 100:.0f}%" for c in (1, 2, 3, 5, 8, 12, 20)))
