#!/usr/bin/env python3
"""c82_price_rule_stop.py — how big should the price rule's stop be at $10 a trade? (asked 2026-12-31; the live 4-hour trader switches to the price rule)
    python research/scripts/c82_price_rule_stop.py > research/data/c82_price_rule_stop.txt
Uses the price rule as the live bot trades it (c83, 'look, 60-105 s after', the version with no look-ahead), 1 June - 30 December, each trade cut to $10. The stop: pause once the money made since the last restart is $X or more below its high point (starting from 0)."""
import contextlib, io, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 200)
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path("research/scripts/c83_price_rule_as_traded.py")
q = h["V"]["look, 60-105 s after"].copy(); q = q.sort_values(["day", "window", "asset"]).reset_index(drop=True); q["n10"] = q.net * np.minimum(10, q.stake) / q.stake; days = h["days"]; c = q.n10.cumsum(); dd = c - np.maximum(c.cummax(), 0)
print(f"##### c82 price rule at $10 a trade, {days[0]} .. {days[-1]}: {len(q)} trades ({len(q) / len(days):.1f} a day), {int((q.win == 0).sum())} lost (one every {len(days) / (q.win == 0).sum():.1f} days), net ${q.n10.sum():+.0f} = ${q.n10.sum() / len(days) * 30:.0f} a month; deepest fall ${dd.min():.0f}; worst day ${q.groupby('day').n10.sum().min():.0f}; most losses in a day {int((q.win == 0).groupby(q.day).sum().max())}")
mo = q.groupby(q.day.str[:7]).agg(trades=("win", "size"), lost=("win", lambda s: int((s == 0).sum())), net=("n10", "sum")).round(1); print(mo.T.to_string()); rng = np.random.default_rng(2); v = [g.n10.values for _, g in q.groupby("day")]; pad = len(days) - len(v); v += [np.array([])] * pad
def stops(x, X):
    s = hi = 0.0; n = 0
    for r in x:
        s += r; hi = max(hi, s)
        if hi - s >= X - 1e-9: n += 1; s = hi = 0.0
    return n
def path(bad=0.0, d=60):
    o = np.concatenate([v[i] for i in rng.integers(0, len(v), d)])
    if bad: w = (o > 0) & (rng.random(len(o)) < bad); o = np.where(w, -10.0, o)
    return o
rows = []
for X in (20, 30, 40, 50, 60):
    ok = [path() for _ in range(1500)]; br = [path(.06) for _ in range(1500)]; first = lambda x: next((i + 1 for i in range(len(x)) if stops(x[:i + 1], X)), None) if stops(x, X) else None
    a = [first(x) for x in br[:300]]; rows.append({"stop $": X, "pauses in the 7 months": stops(q.n10.values, X), "chance of a pause in 60 days, rule working": f"{np.mean([stops(x, X) > 0 for x in ok]) * 100:.0f}%", "if the edge is gone (6 more losses per 100 wins)": f"{np.mean([stops(x, X) > 0 for x in br]) * 100:.0f}%", "days until it pauses then (median)": round(np.median([z for z in a if z]) / (len(q) / len(days)), 0) if any(a) else None})
print(pd.DataFrame(rows).to_string(index=False)); print(f"   check: with 6 more losses per 100 wins the average result is ${np.mean([path(.06, 60).sum() for _ in range(400)]):+.0f} in 60 days, against ${np.mean([path(0, 60).sum() for _ in range(400)]):+.0f}")
