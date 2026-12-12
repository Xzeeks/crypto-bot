#!/usr/bin/env python3
"""c31_bad_days.py — how bad does a day get for the live book (filter v1, flat cap per rule per asset)? Seven years of candles.

    python research/scripts/c31_bad_days.py [--data-dir research/data] [--cap 50] [--bankroll 500] [--halt 150] > research/data/c31_bad_days.txt

Uses c12_<a>_R.pkl (c12_conditioning.py): for every day since 2020, each rule's possible levels at its standard entry time, whether
filter v1 keeps the day, and whether the level lost. One level per rule, per asset, per day is staked with the full cap, as the
live book almost always does (one level on ~94% of bucket-days). Two placements of that level bracket reality:
  NEAR   the nearest distance the rule allows (sell upside 3%, sell downside 4%, carry 5% ETH / 4% BTC): the riskiest case
  MID    5% away (6% for carry)
A loss costs the whole stake. A win pays 1/price - 1, priced at the 2026 average for that rule, asset and distance on v1-kept
days (Polymarket has no earlier prices), less the taker fee. Those averages include fills above v1's 0.975 limit, which v1 would not
have taken, so the default dollar totals understate v1; --price 0.947 prices every trade at what v1 actually paid on average in the
shadow review. Loss counts, clustering and bad-day sizes are fact; every dollar total is an assumption.
"""
import argparse, os
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--bankroll", type=float, default=500)
ap.add_argument("--halt", type=float, default=150); ap.add_argument("--price", type=float, default=None, help="price every trade at this instead of the 2026 average for its distance, e.g. 0.947 = what v1 paid on average in the shadow review"); ap.add_argument("--fee-rate", type=float, default=0.01)
a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n); SH = {"ethereum": "ETH", "bitcoin": "BTC"}
wavg = lambda v, w: float(np.average(v, weights=w)) if len(v) and np.sum(w) > 0 else np.nan
R, PRICE = [], {}
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    r = pd.read_pickle(P(f"c12_{pre}_R.pkl")); r = r[r.cell.isin(["carry", "sellDn", "sellUp"]) & r.keep.astype(bool)].copy(); r["asset"] = asset; R.append(r)
    f = pd.read_pickle(P(f"c12_{pre}_F.pkl")); f = f[f.keep.astype(bool)]
    for cell in ("carry", "sellDn", "sellUp"):
        y = f[f.cell == cell]; dd = np.array(sorted(r[r.cell == cell].dist.unique()), dtype=float)
        if not len(y): continue
        near = dd[np.abs(y.pct.values[:, None] - dd[None, :]).argmin(axis=1)]
        for d_ in dd:
            m = near == d_; PRICE[(asset, cell, d_)] = wavg(y.q.values[m], y.usd.values[m]) if m.sum() >= 20 else wavg(y.q.values, y.usd.values)
R = pd.concat(R, ignore_index=True); R["ev"] = R.ev.astype(int)
MID = {"carry": 6, "sellDn": 5, "sellUp": 5}
def pick(mode):
    """One level per (asset, rule, day): the nearest allowed distance, or the first at or beyond the mid distance."""
    x = R if mode == "near" else R[R.dist >= R.cell.map(MID)]
    x = x.sort_values("dist").groupby(["asset", "cell", "D"], as_index=False).first()
    x["price"] = [PRICE.get((s, c, float(d)), np.nan) for s, c, d in zip(x.asset, x.cell, x.dist)]; x["price"] = x.price.fillna(x.price.mean())
    if a.price: x["price"] = a.price
    x["pnl"] = np.where(x.ev == 1, -a.cap, a.cap * (1 / x.price - 1)) - a.cap * a.fee_rate * (1 - x.price)
    x["bucket"] = x.asset.map(SH) + " " + x.cell; return x
def report(x, title):
    days = pd.Index(sorted(R.D.unique())); d = x.groupby("D").agg(pnl=("pnl", "sum"), losses=("ev", "sum"), trades=("ev", "size"), staked=("ev", lambda v: len(v) * a.cap)).reindex(days).fillna(0)
    yrs = (days[-1] - days[0]).days / 365.25; eq = d.pnl.cumsum(); dd = eq - eq.cummax()
    print(f"\n================ {title} ================")
    print(f"{len(days):,} days ({days[0]} .. {days[-1]}); trades {len(x):,} ({len(x)/len(days):.1f} a day); losing trades {int(x.ev.sum())} = {x.ev.mean():.2%} of trades; average price {x.price.mean():.4f}")
    print(f"total P&L ${d.pnl.sum():+,.0f} = ${d.pnl.sum()/yrs:+,.0f} a year on a ${a.bankroll:g} book ({d.pnl.sum()/yrs/a.bankroll:+.0%} a year); P&L if every price were 1c worse: ${(x.pnl - np.where(x.ev == 0, a.cap * 0.01 / x.price**2, 0)).sum():+,.0f}")
    vc = d.losses.astype(int).value_counts().sort_index()
    print("\ndays by number of losing trades:")
    print(pd.DataFrame({"days": vc, "share of days %": (vc / len(d) * 100).round(2), "about once every": [("-" if n == 0 else f"{len(d)/c:,.0f} days") for n, c in vc.items()], "day's P&L (typical) $": [round(d.pnl[d.losses == n].median(), 2) for n in vc.index]}).to_string())
    print(f"\nlosing days {int((d.pnl < 0).sum())} ({(d.pnl < 0).mean():.1%} of days); worst day ${d.pnl.min():,.2f}; days losing ${a.cap*2:g} or more: {int((d.pnl <= -a.cap*2 + 5).sum())}; ${a.cap*3:g} or more: {int((d.pnl <= -a.cap*3 + 8).sum())}; ${a.cap*4:g} or more: {int((d.pnl <= -a.cap*4 + 10).sum())}")
    w = d.sort_values("pnl").head(8); wl = x[x.ev == 1].groupby("D").bucket.agg(", ".join)
    print("the eight worst days:"); print(pd.DataFrame({"P&L $": w.pnl.round(2), "losing trades": w.losses.astype(int), "which": [wl.get(i, "") for i in w.index]}).to_string())
    print(f"\nlargest fall from a peak: ${dd.min():,.0f} ({dd.min()/a.bankroll:.0%} of the book), ending {dd.idxmin()}")
    by = d.pnl.groupby([t.year for t in d.index]).agg(["sum", "min"]).round(0); by["losing trades"] = d.losses.groupby([t.year for t in d.index]).sum().astype(int); by["trades"] = d.trades.groupby([t.year for t in d.index]).sum().astype(int)
    print("by year:"); print(by.rename(columns={"sum": "P&L $", "min": "worst day $"}).to_string())
    # the halt: start the book on any day; how often does cumulative P&L reach -halt within the next 30 / 90 / 365 days?
    v = d.pnl.values; out = {}
    for H in (30, 90, 365):
        hit = [np.minimum.accumulate(np.cumsum(v[i:i + H])).min() <= -a.halt for i in range(0, len(v) - H)]; out[H] = np.mean(hit)
    print(f"\nhalt at -${a.halt:g}: starting on a random day, the book would reach it within 30 days {out[30]:.1%} of the time, within 90 days {out[90]:.1%}, within a year {out[365]:.1%}")
    return d
print(f"##### bad-day study for filter v1, ${a.cap:g} per rule per asset per day, book ${a.bankroll:g}; taker fee {a.fee_rate}")
for mode, t in (("near", "NEAR: the level sits at the nearest distance the rule allows (riskiest)"), ("mid", "MID: the level sits about 5% away")):
    x = pick(mode); report(x, t + " — all three rules")
    report(x[x.cell != "carry"], t + " — touch rules only (carry has not traded since the shadow began)")
    if mode == "near":
        t2 = x[x.cell != "carry"].pivot_table(index="D", columns="bucket", values="ev", aggfunc="max")
        print("\nwhen one asset's trade loses, how often does the other asset's same rule lose that day? (NEAR, days on which both traded)")
        for rule in ("sellDn", "sellUp"):
            e, b = t2.get(f"ETH {rule}"), t2.get(f"BTC {rule}"); both = e.notna() & b.notna()
            print(f"   {rule}: ETH lost on {int(e[both].sum())} days, BTC on {int(b[both].sum())}, both on {int((e[both] * b[both]).sum())}; if ETH lost, BTC also lost {(b[both][e[both] == 1]).mean():.0%} of the time (against {b[both].mean():.1%} on any day)")
        up, dn = t2[[c for c in t2 if "sellUp" in c]].max(axis=1), t2[[c for c in t2 if "sellDn" in c]].max(axis=1)
        print(f"   days with an upside loss {int(up.sum())}, with a downside loss {int(dn.sum())}, with both on the same day {int(((up == 1) & (dn == 1)).sum())}")
