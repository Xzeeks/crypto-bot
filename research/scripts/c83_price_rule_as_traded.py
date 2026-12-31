#!/usr/bin/env python3
"""c83_price_rule_as_traded.py — the price rule over seven months, traded the way the live bot trades it (asked 2026-12-31, before the switch).
    python research/scripts/c83_price_rule_as_traded.py > research/data/c83_price_rule_as_traded.txt
c78 and c81 buy up to 75 seconds after the signal at the price limit the signal gave, even if BTC has moved against it in between. The live bot works the risk out again on the fresh
price just before it orders. Same real trades as c81, with that check added:
  fresh   the purchase must also be inside the limit worked out one minute later (1 - 2 x risk then)
  look    as the bot: inside 1 - 1.75 x the later risk (its tolerance for jitter), same side, and not more than 3c under the signal minute's own price
The later minute ends inside the 15-75 s in which the trades are taken, so for the earliest of them it knows up to 45 s too much; 'look, first 45 s after' uses only trades printed
60-105 s after the signal, when the later minute is already known. Also run on today's first rule, for comparison."""
import contextlib, io, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path("research/scripts/c81_updown_history.py")
M, K, G, boot, days = h["M"], h["K"], h["G"], h["boot"], h["days"]; gl = G["at"].__globals__; at, limP, prints, take, row, Q, FG = G["at"], G["limP"], G["prints"], G["take"], G["row"], gl["Q"], gl["FG"]; ok = h["ok"]; NEW = h["NEWDAY"]
def pr(c, t, up, a, b):
    f = FG.get(c)
    if f is None: return []
    w = f[np.searchsorted(f[:, 0], t + a):np.searchsorted(f[:, 0], t + b)]; w = w[w[:, 3] == up]; return [(q if up else 1 - q, z) for q, z in w[:, 1:3]]
V = {n: [] for n in ("as backtested", "fresh", "look", "look, 60-105 s after", "first rule as backtested", "first rule, look")}
for m in M.itertuples():
    if (int(m.t1) - K[m.asset].t0) // 60 > K[m.asset].n: continue
    got = set(); S = {L: at(m, m.t1 - L * 60) for L in range(120, 28, -1)}
    for L in range(120, 29, -1):
        t = m.t1 - L * 60; s = S[L]
        if s is None: continue
        n = K[m.asset].signal(m.t0, m.t1, t + 60); n = None if not n else (*n, gl["loss"](n[1], n[2], float(pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York").day_of_week >= 5), float(pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York").hour == 20), n[3])) if L == 120 or True else None
        same = n is not None and n[0] == s[0] and min(n[1], n[2]) >= .3; x = limP(s); P1 = pr(m.condition_id, t, s[0], 15, 75)
        for name, lim, P in (("as backtested", x, P1), ("fresh", None if x is None or not same else min(x, 1 - 2 * n[5]), P1), ("look", None if x is None or not same else min(x, 1 - 1.75 * n[5]), P1), ("look, 60-105 s after", None if x is None or not same else min(x, 1 - 1.75 * n[5]), None)):
            if name in got or lim is None or lim < .6: continue
            if P is None: P = pr(m.condition_id, t, s[0], 60, 105)
            if name.startswith("look"):
                b = pr(m.condition_id, t, s[0], -45, 15); lo = min(p for p, _ in b) - .03 if b else 0
                if P and (min(p for p, _ in P[:3]) < lo or P[0][0] < .6): continue
            st, sh = take(P, lim)
            if st >= 5: V[name].append(row(m, s, st / sh, st, True)); got.add(name)
        if ok(s[:5]):
            for name, good in (("first rule as backtested", True), ("first rule, look", same and n[1] >= 1.25 and n[2] >= 1.25)):
                if name in got or not good: continue
                st, sh = take(P1, .975)
                if st >= 5: V[name].append(row(m, s, st / sh, st, True)); got.add(name)
R = []
for n, q in V.items():
    q = pd.DataFrame(q); V[n] = q; q["n10"] = q.net * np.minimum(10, q.stake) / q.stake
    for lab, ds in (("1 Jun - 21 Nov, unseen", [d for d in days if d < NEW]), ("22 Nov on", [d for d in days if d >= NEW])):
        z = q[q.day.isin(ds)]; c = z.stake * (z.win / (z.price + .01) - 1 - .01 * (1 - z.price)); R.append({"way of trading": n, "period": lab, "trades": len(z), "a day": round(len(z) / len(ds), 1), "lost": int((z.win == 0).sum()), "lost %": round((z.win == 0).mean() * 100, 1), "break-even %": round((1 - z.price.mean()) * 100, 1), "exp. lost": round(z.risk.sum(), 1), "avg price": round(z.price.mean(), 3), "net $": round(z.net.sum()), "90% range": boot(z, ds), "per $ %": round(z.net.sum() / z.stake.sum() * 100, 1), "1c worse $": round(c.sum()), "at $10: net $": round(z.n10.sum()), "at $10, a month": round(z.n10.sum() / len(ds) * 30)})
print(f"##### c83 {days[0]} .. {days[-1]}, up to $50 a trade"); print(pd.DataFrame(R).to_string(index=False))
for n in ("look", "look, 60-105 s after"): q = V[n].sort_values(["day", "window"]); c = q.n10.cumsum(); print(f"\n{n}, at $10: by month " + ", ".join(f"{k} {v:+.0f}" for k, v in q.groupby(q.day.str[5:7]).n10.sum().items()) + f"; deepest fall ${(c - np.maximum(c.cummax(), 0)).min():.0f}; a loss every {len(days) / max((q.win == 0).sum(), 1):.1f} days"); lo = h["lo"]; print("   unseen, tighter half: " + " | ".join(f"{a} {len(z)} trades, {int((z.win == 0).sum())} lost, ${z.net.sum():+.0f}, {z.net.sum() / z.stake.sum() * 100:.1f}%" for a, z in (("tight", q[q.per_ if False else q.day.map(h['per']).isin(lo) & (q.day < NEW)]), ("loose", q[~q.day.map(h['per']).isin(lo) & (q.day < NEW)]))))
a, b = V["as backtested"].set_index(["asset", "day", "window"]), V["look"].set_index(["asset", "day", "window"]); d = a[~a.index.isin(b.index)]; print(f"\nbacktest trades the bot's check leaves out: {len(d)}, {int((d.win == 0).sum())} lost ({(d.win == 0).mean() * 100:.1f}%), avg price {d.price.mean():.3f}, net ${d.net.sum():+.0f}")
