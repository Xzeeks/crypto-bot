#!/usr/bin/env python3
"""c53_exit_and_reenter.py — sell a winning position at 98-99c to free the cash, and use it for a second trade the same day? (asked 2026-12-17)

    python research/scripts/c53_exit_and_reenter.py > research/data/c53_exit_reenter.txt

Same data and preparation as c52 (Polymarket chart prices, about 3 months; 7 years of candles for the odds). Base book = the live rule,
$50 a trade, held to the end. Chart prices are mid-prices: a purchase is priced at mid + half the usual spread, a SALE at mid - half the
usual spread (c38's spread table), plus the taker fee on both.
  PART 1  what selling early costs: the first later moment the position could be SOLD at X or better, for X = 0.98 / 0.985 / 0.99
  PART 2  second trades: after the base trade, another level of the same rule, asset and day that passes the whole live rule later on
          (a) taken as well as the first (needs the cash for both)   (b) taken only after the first was sold at X (the cash is reused)
  PART 3  the books side by side
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
here = os.path.dirname(os.path.abspath(__file__)); fp = os.path.join(here, "c38_vol_scaled_distance.py"); src = open(fp).read()
for o, n in (("Q = Q[(Q.no > 0.5) & (Q.no <= 0.975 + 1e-9)]", "Q = Q[(Q.no > 0.02) & (Q.no <= 0.9999)]"), ("        for H in (9, 6):", "        for H in (9, 6, 4, 3, 2, 1):")):
    assert src.count(o) == 1, o; src = src.replace(o, n)
ns = {"__name__": "__main__", "__file__": fp}; argv = sys.argv; sys.argv = [argv[0]]
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "c38", "exec"), ns)
sys.argv = argv; Q, A, a, FED, gap = ns["Q"], ns["A"], ns["a"], ns["FED"], ns["gap"]; K = 2.25; HS = np.array([1, 2, 3, 4, 6, 9])
Q["mid"] = 1 - Q.p; Q["bid"] = Q.mid - gap(Q.mid.values)
RULES = {"SELL UPSIDE": dict(up=True, band=(3, 7), hrs=(3, 9), r24=(-4, 2)), "SELL DOWNSIDE": dict(up=False, band=(4, 7), hrs=(2, 6), r24=(-2, 99))}
CUR = {(nm, H): np.sort((((X := A[(A.H == H) & (A.r24 >= R["r24"][0]) & (A.r24 <= R["r24"][1])]).up if R["up"] else X.dn) / X.tm).values) for nm, R in RULES.items() for H in HS}
def p_loss(nm, z, h): r = CUR[(nm, HS[np.argmin(np.abs(HS - h))])]; return 1 - np.searchsorted(r, z, side="left") / len(r)
fee = lambda px: a.fee_rate * (1 - px)                                    # per $ of stake at price px (shares x rate x p x (1-p) / cost)
def net(no, win): return a.cap * ((1 / no - 1 if win else -1.0) - fee(no))
def mask(nm):
    R = RULES[nm]; w = (Q.up == R["up"]) & (Q.hours >= R["hrs"][0]) & (Q.hours <= R["hrs"][1]) & (Q.r24 >= R["r24"][0]) & (Q.r24 <= R["r24"][1]) & (Q.pct >= R["band"][0]) & (Q.pct <= R["band"][1]) & (Q.z >= K) & (Q.no <= 0.975 + 1e-9)
    return (w & ~Q.event_date.isin(FED)) if R["up"] else w
XS = (0.98, 0.985, 0.99); BASE = []; EX = []; SEC = []
for nm in RULES:
    ok = Q[mask(nm).values]; b = ok.groupby(["asset", "direction", "event_date"], as_index=False).first(); b["rule"] = nm; b["win"] = 1 - b.outcome; b["net"] = [net(n_, w_) for n_, w_ in zip(b.no, b.win)]; BASE.append(b)
    G = {k_: g for k_, g in Q[Q.condition_id.isin(b.condition_id)].groupby("condition_id")}; OK = {k_: g for k_, g in ok.groupby(["asset", "event_date"])}
    for r in b.itertuples():
        g = G[r.condition_id]; g = g[g.ts > r.ts]; sh = a.cap / r.no; tx = {}
        for X in XS:
            h = g[g.bid >= X - 1e-9]
            if h.empty: continue
            x = h.iloc[0]; tx[X] = x.ts; sold = sh * x.bid * (1 - a.fee_rate * (1 - x.bid)); EX.append(dict(rule=nm, asset=r.asset, event_date=r.event_date, strike=r.strike, X=X, entry_no=r.no, sold_at=x.bid, mins_held=(x.ts - r.ts) / 60, hrs_left=x.hours, z_then=x.z,
                                                                                                    exit_net=sold - a.cap - a.cap * fee(r.no), hold_net=r.net, win=r.win, p_then=float(p_loss(nm, x.z, x.hours))))
        o = OK[(r.asset, r.event_date)]; o = o[(o.strike != r.strike) & (o.ts > r.ts)]
        for lab, t0 in [("as well as the first", r.ts)] + [(f"after selling at {X}", tx[X]) for X in XS if X in tx]:
            s = o[o.ts > t0]
            if s.empty: continue
            x = s.iloc[0]; w2 = 1 - x.outcome; SEC.append(dict(rule=nm, asset=r.asset, event_date=r.event_date, how=lab, first_strike=r.strike, strike=x.strike, no=x.no, hours=x.hours, pct=x.pct, z=x.z, win=w2, net=net(x.no, w2), p=float(p_loss(nm, x.z, x.hours)), mins_after_first=(x.ts - r.ts) / 60))
B = pd.concat(BASE, ignore_index=True); E = pd.DataFrame(EX); S = pd.DataFrame(SEC); S["ev"] = a.cap * ((1 - S.p) * (1 / S.no - 1) - S.p - fee(S.no))
days = sorted(Q.event_date.unique()); print(f"##### c53 exit and re-enter. Chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}); ${a.cap:g} a trade")
print(f"\nBASE BOOK (the live rule, held to the end): {len(B)} trades, {int((B.win == 0).sum())} lost, net ${B.net.sum():+.1f}, average profit per winning trade ${B[B.win == 1].net.mean():.2f}")
print("\n=== PART 1. SELLING EARLY: the first moment the position could be sold at X or better ===")
def t1(x): return pd.Series({"trades that reach it": len(x), "% of base": round(len(x) / len(B) * 100), "median minutes held": round(x.mins_held.median()), "median hrs left then": round(x.hrs_left.median(), 1), "avg sale price": round(x.sold_at.mean(), 4),
                             "net if sold $": round(x.exit_net.sum(), 1), "net if held $": round(x.hold_net.sum(), 1), "given up $": round((x.hold_net - x.exit_net).sum(), 1), "given up, % of the profit": round((1 - x.exit_net.sum() / x.hold_net.sum()) * 100),
                             "7y chance it still loses, %": round(x.p_then.mean() * 100, 2), "what the sale price implies, %": round((1 - x.sold_at.mean()) * 100, 2), "median $-hours freed per trade": round((a.cap * x.hrs_left).median())})
print(E.groupby("X").apply(t1, include_groups=False).T.to_string())
print("\n=== PART 2. SECOND TRADES the same day (another level, same rule and asset, passing the whole live rule) ===")
def t2(x): return pd.Series({"second trades": len(x), "% of base": round(len(x) / len(B) * 100), "lost": int((x.win == 0).sum()), "avg price": round(x.no.mean(), 4), "median % away": round(x.pct.median(), 1), "median moves": round(x.z.median(), 2), "median hrs left": round(x.hours.median(), 1),
                             "median min after the first": round(x.mins_after_first.median()), "realised net $": round(x.net.sum(), 1), "7y loss %": round(x.p.mean() * 100, 2), "break-even %": round((1 - x.no.mean()) * 100, 2), "expected net $": round(x.ev.sum(), 1)})
print(S.groupby("how").apply(t2, include_groups=False).to_string())
x = S[S.how == "as well as the first"]; print("   second level relative to the first: " + f"further from the price {int(((x.strike > x.first_strike) == (x.rule == 'SELL UPSIDE')).sum())}, nearer {int(((x.strike < x.first_strike) == (x.rule == 'SELL UPSIDE')).sum())}")
print("\n=== PART 3. THE BOOKS SIDE BY SIDE ===")
rows = [dict(book="live rule: one trade per rule, asset and day, held", trades=len(B), lost=int((B.win == 0).sum()), net=round(B.net.sum(), 1), peak_cash_per_slot=a.cap)]
x = S[S.how == "as well as the first"]; rows.append(dict(book="+ a second trade, both held (needs twice the cash)", trades=len(B) + len(x), lost=int((B.win == 0).sum() + (x.win == 0).sum()), net=round(B.net.sum() + x.net.sum(), 1), peak_cash_per_slot=2 * a.cap))
for X in XS:
    e = E[E.X == X]; x = S[S.how == f"after selling at {X}"]; rows.append(dict(book=f"sell at {X} when possible, then a second trade with the same cash", trades=len(B) + len(x), lost=int((x.win == 0).sum()), net=round(B.net.sum() - (e.hold_net - e.exit_net).sum() + x.net.sum(), 1), peak_cash_per_slot=a.cap))
    rows.append(dict(book=f"sell at {X} when possible, no second trade", trades=len(B), lost=0, net=round(B.net.sum() - (e.hold_net - e.exit_net).sum(), 1), peak_cash_per_slot=a.cap))
print(pd.DataFrame(rows).to_string(index=False))
