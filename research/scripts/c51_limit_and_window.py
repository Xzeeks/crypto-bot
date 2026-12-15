#!/usr/bin/env python3
"""c51_limit_and_window.py — would the live rule find more good trades with a higher price limit or an earlier start? (asked 2026-12-15)

    python research/scripts/c51_limit_and_window.py > research/data/c51_limit_window.txt

The live rule (v1's windows and 24h conditions, level inside v1's % band AND at least 2.25 typical moves away, No at 0.975 or less)
took nothing on two quiet days: the far levels cost 98-99c. Two ways to find more trades, tested on the same data as c38 / c50
(c38's preparation is run as is, with only its price ceiling lifted to 0.995 and more window lengths added to its 7-year table):
  PART 1  a higher price limit, same windows
  PART 2  an earlier start (more hours left), with the % band's upper edge lifted so a level 2.25+ moves away can exist that early
  PART 3  both
One trade per asset, rule and event-day at the FIRST snapshot that qualifies, $50 a trade, after fees.
'expected' = the same trades at the same prices, each with its chance of losing taken from seven years of candles: how often a level
z typical moves away was touched from a window of about that many hours (nearest of 6/9/12/15/18/24h), under the rule's 24h condition.
Note a looser rule also changes WHEN existing trades are entered (earlier / dearer), so rows are whole books, not additions.
"""
import io, os, sys, contextlib
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
here = os.path.dirname(os.path.abspath(__file__)); fp = os.path.join(here, "c38_vol_scaled_distance.py"); src = open(fp).read()
for o, n in (("Q = Q[(Q.no > 0.5) & (Q.no <= 0.975 + 1e-9)]", "Q = Q[(Q.no > 0.5) & (Q.no <= 0.995 + 1e-9)]"), ("        for H in (9, 6):", "        for H in (9, 6, 12, 15, 18, 24):"), ("for x in dl[31:-1]:", "for x in dl[32:-1]:")):
    assert src.count(o) == 1, o; src = src.replace(o, n)
ns = {"__name__": "__main__", "__file__": fp}; argv = sys.argv; sys.argv = [argv[0]]
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src, "c38", "exec"), ns)
sys.argv = argv; Q, A, a, FED = ns["Q"], ns["A"], ns["a"], ns["FED"]; K = 2.25; HS = np.array([6, 9, 12, 15, 18, 24])
RULES = {"SELL UPSIDE": dict(up=True, band=(3, 7), hrs=(3, 9), r24=(-4, 2)), "SELL DOWNSIDE": dict(up=False, band=(4, 7), hrs=(2, 6), r24=(-2, 99))}
CUR = {}
for nm, R in RULES.items():
    for H in HS:
        X = A[(A.H == H) & (A.r24 >= R["r24"][0]) & (A.r24 <= R["r24"][1])]; CUR[(nm, H)] = np.sort(((X.up if R["up"] else X.dn) / X.tm).values)
def p_loss(nm, z, hours):
    out = np.empty(len(z))
    for i, (z_, h_) in enumerate(zip(z, hours)):
        r = CUR[(nm, HS[np.argmin(np.abs(HS - h_))])]; out[i] = 1 - np.searchsorted(r, z_, side="left") / len(r)
    return out
def book(nm, limit=0.975, hmax=None, bmax=None, k=K):
    R = RULES[nm]; hmax = hmax or R["hrs"][1]; bmax = bmax or R["band"][1]
    w = (Q.up == R["up"]) & (Q.hours >= R["hrs"][0]) & (Q.hours <= hmax) & (Q.r24 >= R["r24"][0]) & (Q.r24 <= R["r24"][1]) & (Q.pct >= R["band"][0]) & (Q.pct <= bmax) & (Q.z >= k) & (Q.no <= limit + 1e-9)
    if R["up"]: w &= ~Q.event_date.isin(FED)
    x = Q[w.values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["win"] = 1 - x.outcome
    x["net"] = a.cap * (np.where(x.win == 1, 1 / x.no - 1, -1.0) - a.fee_rate * (1 - x.no)); x["p"] = p_loss(nm, x.z.values, x.hours.values); x["ev"] = a.cap * ((1 - x.p) * (1 / x.no - 1) - x.p - a.fee_rate * (1 - x.no)); return x
def line(lab, x):
    if x.empty: return {"book": lab, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"book": lab, "trades": len(x), "days traded": len(d), "losses": int((x.win == 0).sum()), "avg price": round(x.no.mean(), 4), "median hrs left": round(x.hours.median(), 1), "median % away": round(x.pct.median(), 1), "realised net $": round(x.net.sum(), 1),
            "7y loss %": round(x.p.mean() * 100, 2), "break-even %": round((1 - x.no.mean()) * 100, 2), "expected losses": round(x.p.sum(), 2), "expected net $": round(x.ev.sum(), 1), "worst day $": round(d.min(), 1)}
def both(lab, **kw): return line(lab, pd.concat([book(nm, **kw) for nm in RULES]))
days = sorted(Q.event_date.unique()); print(f"##### c51 price limit and entry window. Chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}); ${a.cap:g} a trade; threshold {K:g} moves unless stated")
print("\n=== PART 1. A HIGHER PRICE LIMIT (same windows, same band) ===")
for nm in list(RULES) + ["BOTH"]:
    rows = [(both if nm == "BOTH" else lambda lab, **kw: line(lab, book(nm, **kw)))(f"limit {l_:.3f}" + (" (live)" if l_ == 0.975 else ""), limit=l_) for l_ in (0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995)]
    print(f"-- {nm}"); print(pd.DataFrame(rows).to_string(index=False))
base = pd.concat([book(nm) for nm in RULES]); kb = set(zip(base.asset, base.direction, base.event_date))
for l_ in (0.98, 0.985, 0.99):
    x = pd.concat([book(nm, limit=l_) for nm in RULES]); new = x[[t not in kb for t in zip(x.asset, x.direction, x.event_date)]]; same = x[[t in kb for t in zip(x.asset, x.direction, x.event_date)]]
    print(f"   limit {l_}: {len(new)} trades the live rule did not have ({int((new.win == 0).sum())} lost, realised ${new.net.sum():+.1f}, expected ${new.ev.sum():+.1f}, avg price {new.no.mean():.3f}, 7y loss {new.p.mean() * 100:.1f}% vs break-even {(1 - new.no.mean()) * 100:.1f}%); the {len(same)} it shared now make ${same.net.sum():+.1f} against ${base.net.sum():+.1f} (entered earlier and dearer)")
print("\n=== PART 2. AN EARLIER START (limit 0.975; the band's upper edge lifted to 12% so far levels can qualify) ===")
for nm, hs in (("SELL UPSIDE", (9, 12, 15, 18, 24)), ("SELL DOWNSIDE", (6, 9, 12, 15, 18, 24))):
    rows = [line(f"live: up to {RULES[nm]['hrs'][1]}h left, band to {RULES[nm]['band'][1]}%", book(nm))] + [line(f"up to {h_}h left, band to 12%, {k_:g}+ moves", book(nm, hmax=h_, bmax=12, k=k_)) for k_ in (2.25, 2.5, 3.0) for h_ in hs]
    print(f"-- {nm}"); print(pd.DataFrame(rows).to_string(index=False))
    for h_ in hs[1:]:
        x = book(nm, hmax=h_, bmax=12); b0 = book(nm); k0 = set(zip(b0.asset, b0.event_date)); new = x[[t not in k0 for t in zip(x.asset, x.event_date)]]; early = x[(x.hours > RULES[nm]["hrs"][1])]
        print(f"   up to {h_}h: {len(new)} asset-days the live rule did not trade ({int((new.win == 0).sum())} lost, realised ${new.net.sum():+.1f}, expected ${new.ev.sum():+.1f}); trades entered before the live window opens: {len(early)} ({int((early.win == 0).sum())} lost, avg price {early.no.mean():.3f}, 7y loss {early.p.mean() * 100:.1f}% vs break-even {(1 - early.no.mean()) * 100:.1f}%, realised ${early.net.sum():+.1f}, expected ${early.ev.sum():+.1f})")
print("\n=== PART 3. BOTH TOGETHER (both rules) ===")
rows = [both("live rule")] + [both(f"limit {l_}, upside to {hu}h / downside to {hd}h, band to 12%", limit=l_, bmax=12) if False else line(f"limit {l_}, upside to {hu}h / downside to {hd}h, band to 12%", pd.concat([book("SELL UPSIDE", limit=l_, hmax=hu, bmax=12), book("SELL DOWNSIDE", limit=l_, hmax=hd, bmax=12)])) for l_ in (0.975, 0.98, 0.985) for hu, hd in ((9, 6), (12, 9), (15, 12), (18, 18))]
print(pd.DataFrame(rows).to_string(index=False))
print("\n=== PART 4. Would any of this have traded on the last quiet days? trades per event-day over the final 10 days of the sample ===")
last = days[-10:]; cols = {"live": pd.concat([book(nm) for nm in RULES]), "limit 0.985": pd.concat([book(nm, limit=0.985) for nm in RULES]), "limit 0.99": pd.concat([book(nm, limit=0.99) for nm in RULES]), "up to 15h/12h": pd.concat([book("SELL UPSIDE", hmax=15, bmax=12), book("SELL DOWNSIDE", hmax=12, bmax=12)])}
print(pd.DataFrame({k_: v[v.event_date.isin(last)].groupby("event_date").size() for k_, v in cols.items()}).reindex(last).fillna(0).astype(int).to_string())
