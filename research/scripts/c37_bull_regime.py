#!/usr/bin/env python3
"""c37_bull_regime.py — two checks on filter v1 for a rising market (asked 2026-12-13).

    python research/scripts/c37_bull_regime.py [--data-dir research/data] > research/data/c37_bull_regime.txt

  1. CARRY. v1 only buys carry while the price is above its 30-day average, which it has not been since the logger started, so the
     shadow review holds no v1 carry trade. What did v1's carry do over seven years, and does a cap on the 24h move help?
  2. SELL UPSIDE in an extended rally (price far above its 30-day average, or up a lot over 7 days): riskier, as it was in crash weeks?
Uses c12_<a>_R.pkl (every day since 2020: each rule's levels at its standard entry time, whether v1 keeps the day, whether the level
lost) and the 1-minute candles for the 7-day move. No Polymarket prices: this gives loss rates, not profit. 'days with a loss' counts an
asset-day once (for carry and for the touch rules alike, the nearest level is the first to lose). p = Fisher exact, two-sided.
A rule's break-even loss rate is about 1 - price: 5% at 95c, 7% at 93c.
"""
import argparse, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
from scipy.stats import fisher_exact
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args()
NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
R = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, kcl = k.open_ts.values.astype("int64"), k.close.values
    def close_at(m):
        i = np.searchsorted(kts, m); return kcl[i] if i < len(kts) and kts[i] == m else np.nan
    r = pd.read_pickle(P(f"c12_{pre}_R.pkl")); r = r[r.cell.isin(["carry", "sellDn", "sellUp"]) & r.keep.astype(bool)].copy(); r["asset"] = asset
    def r7(cell, D):                                   # 7-day move at the rule's standard entry time: carry noon the day before, sell upside 15:00, sell downside 18:00
        t0 = datetime(D.year, D.month, D.day, tzinfo=NY); t = int((t0 - timedelta(hours=12) if cell == "carry" else t0 + timedelta(hours=15 if cell == "sellUp" else 18)).timestamp()) - 60
        s, s7 = close_at(t), close_at(t - 7 * 86400); return (s / s7 - 1) * 100 if s == s and s7 == s7 else np.nan
    key = r[["cell", "D"]].drop_duplicates(); key["r7"] = [r7(c, D) for c, D in zip(key.cell, key.D)]; R.append(r.merge(key, on=["cell", "D"]))
R = pd.concat(R, ignore_index=True); R["ev"] = R.ev.astype(int)
Dd = R.groupby(["cell", "asset", "D"]).agg(loss=("ev", "max"), year=("year", "first"), r24=("r24v", "first"), gap=("trendv", "first"), r7=("r7", "first"), rv=("rvv", "first")).reset_index()
days = sorted(R.D.unique()); print(f"##### c37: v1-kept days over {len(days):,} days ({days[0]} .. {days[-1]}), ETH and BTC pooled. 'gap' = price vs its 30-day average, %.")
def fe(q, o): return fisher_exact([[int(q.loss.sum()), int(len(q) - q.loss.sum())], [int(o.loss.sum()), int(len(o) - o.loss.sum())]])[1] if len(q) and len(o) else np.nan
def cut(d, col, edges, labels):
    rows = []; b = pd.cut(d[col], edges, labels=labels)
    for lab in labels:
        q = d[b == lab]; o = d[(b != lab) & d[col].notna()]
        if len(q): rows.append({col: lab, "asset-days": len(q), "days with a loss": int(q.loss.sum()), "% of days": round(q.loss.mean() * 100, 1), "p vs the rest": round(fe(q, o), 4)})
    return pd.DataFrame(rows).to_string(index=False)
def split(d, mask, name):
    q, o = d[mask], d[~mask]
    print(f"   {name}: {int(q.loss.sum())}/{len(q)} = {q.loss.mean() * 100:.1f}% of days with a loss, against {int(o.loss.sum())}/{len(o)} = {o.loss.mean() * 100:.1f}% on the other days (p = {fe(q, o):.4f}); it would skip {len(q) / len(d) * 100:.0f}% of the rule's days")
    print("      by year (flagged | other, % of days with a loss, n flagged): " + "; ".join(f"{y}: {q[q.year == y].loss.mean() * 100:.0f} | {o[o.year == y].loss.mean() * 100:.0f} (n={int((q.year == y).sum())})" for y in sorted(d.year.unique()) if (q.year == y).sum()))
    print("      by asset: " + "; ".join(f"{SH[s]}: {q[q.asset == s].loss.mean() * 100:.1f}% of {int((q.asset == s).sum())} | {o[o.asset == s].loss.mean() * 100:.1f}%" for s in PRE))

c = Dd[Dd.cell == "carry"]
print(f"\n================ 1. CARRY under v1 (24h move >= -2% and price above its 30-day average; strikes 5-8% below for ETH, 4-8% for BTC; entered at noon the day before) ================")
print(f"all v1-kept carry days: {len(c)} asset-days, {int(c.loss.sum())} with a loss = {c.loss.mean() * 100:.1f}%.   v1 keeps carry on {len(c) / (2 * len(days)) * 100:.0f}% of asset-days.")
print("by year: " + "; ".join(f"{y}: {int(q.loss.sum())}/{len(q)} = {q.loss.mean() * 100:.1f}%" for y, q in c.groupby("year")))
x = R[R.cell == "carry"]; print("by how far the strike is below the price (every level, % that lost): " + "; ".join(f"{d_}%: {q.ev.mean() * 100:.1f}" for d_, q in x.groupby("dist")))
print("\n-- by the 24h move at entry (v1 has a floor of -2% and no ceiling)"); print(cut(c, "r24", [-2.001, 0, 1, 2, 3, 4, 6, np.inf], ["-2..0", "0..1", "1..2", "2..3", "3..4", "4..6", "> 6"]))
print("\n-- a ceiling on the 24h move: days above it against days at or below it")
for u in (1, 2, 3, 4): split(c, c.r24 > u, f"24h move > +{u}%")
cc = c[c.r24 <= 2]; print(f"\ncarry with a +2% ceiling: {len(cc)} asset-days, {int(cc.loss.sum())} with a loss = {cc.loss.mean() * 100:.1f}%; by year: " + "; ".join(f"{y}: {q.loss.mean() * 100:.1f}% of {len(q)}" for y, q in cc.groupby("year")))
xx = x.merge(cc[["asset", "D"]], on=["asset", "D"]); print("   with the ceiling, by distance (every level, % that lost): " + "; ".join(f"{d_}%: {q.ev.mean() * 100:.1f}" for d_, q in xx.groupby("dist")))
for lo in (6, 7):
    y = xx[xx.dist >= lo].groupby(["asset", "D"]).ev.max(); print(f"   with the ceiling and only strikes {lo}%+ below: {y.mean() * 100:.1f}% of {len(y)} asset-days with a loss")
print("\n-- carry by how far the price is above its 30-day average"); print(cut(c, "gap", [-np.inf, 3, 10, 20, np.inf], ["0..3", "3..10", "10..20", "> 20"]))
print("\n-- carry by the 7-day move at entry"); print(cut(c, "r7", [-np.inf, -3, 3, 10, 20, np.inf], ["< -3", "-3..3", "3..10", "10..20", "> 20"]))
print("\n-- carry by the past 30 days' volatility (annualised %, known at entry)"); print(cut(c, "rv", [0, 40, 60, 80, 100, np.inf], ["< 40", "40..60", "60..80", "80..100", "> 100"]))

u = Dd[Dd.cell == "sellUp"]
print(f"\n\n================ 2. SELL UPSIDE under v1 (24h move -4..+2; levels 3-7% above; 15:00 New York) in an extended rally ================")
print(f"all v1-kept sell-upside days: {len(u)} asset-days, {int(u.loss.sum())} with a loss = {u.loss.mean() * 100:.1f}%")
print("\n-- by how far the price is above (+) or below (-) its 30-day average"); print(cut(u, "gap", [-np.inf, -20, -10, -3, 3, 10, 15, 20, 30, np.inf], ["< -20", "-20..-10", "-10..-3", "-3..3", "3..10", "10..15", "15..20", "20..30", "> 30"]))
print("\n-- by the 7-day move at entry"); print(cut(u, "r7", [-np.inf, -15, -10, -3, 3, 10, 15, 20, np.inf], ["< -15", "-15..-10", "-10..-3", "-3..3", "3..10", "10..15", "15..20", "> 20"]))
print("\n-- candidate stand-downs: flagged days against the other days")
for nm, m in (("price > 15% above its 30-day average", u.gap > 15), ("price > 20% above", u.gap > 20), ("price > 25% above", u.gap > 25), ("7-day move > +10%", u.r7 > 10), ("7-day move > +15%", u.r7 > 15),
              ("price > 20% above OR 7-day move > +15%", (u.gap > 20) | (u.r7 > 15)), ("for comparison, the crash side: 7-day move < -10%", u.r7 < -10), ("crash side: price > 10% below its 30-day average", u.gap < -10)): split(u, m, nm)
print("\n-- is it the rally or just the volatility? sell upside by the past 30 days' volatility, and the rally flag inside each band"); print(cut(u, "rv", [0, 40, 60, 80, 100, np.inf], ["< 40", "40..60", "60..80", "80..100", "> 100"]))
b = pd.cut(u.rv, [0, 60, 80, np.inf], labels=["vol < 60", "vol 60..80", "vol > 80"])
for lab in ["vol < 60", "vol 60..80", "vol > 80"]:
    q = u[b == lab]; f = q[q.gap > 20]; o = q[q.gap <= 20]; g = q[q.r7 < -10]; h = q[q.r7 >= -10]
    print(f"   {lab}: price > 20% above its average {f.loss.mean() * 100 if len(f) else float('nan'):.1f}% of {len(f)} days | otherwise {o.loss.mean() * 100:.1f}% of {len(o)};   7-day fall of 10%+ {g.loss.mean() * 100 if len(g) else float('nan'):.1f}% of {len(g)} | otherwise {h.loss.mean() * 100:.1f}% of {len(h)}")
xu = R[R.cell == "sellUp"].merge(u[u.gap > 20][["asset", "D"]], on=["asset", "D"])
print("   on days with the price > 20% above its average, by distance (every level, % that lost): " + "; ".join(f"{d_}%: {q.ev.mean() * 100:.1f}" for d_, q in xu.groupby("dist")))

dn = Dd[Dd.cell == "sellDn"]
print(f"\n\n================ 3. for completeness: SELL DOWNSIDE under v1 in a rally ({len(dn)} asset-days, {dn.loss.mean() * 100:.1f}% with a loss) ================")
print(cut(dn, "gap", [-np.inf, -10, -3, 3, 10, 20, np.inf], ["< -10", "-10..-3", "-3..3", "3..10", "10..20", "> 20"]))
for nm, m in (("price > 20% above its 30-day average", dn.gap > 20), ("7-day move > +10%", dn.r7 > 10)): split(dn, m, nm)

print(f"\n\n================ 4. VOLATILITY is the common driver: each rule's v1-kept days by the past 30 days' volatility (annualised %, known at entry) ================")
for cell, nm in (("sellUp", "SELL UPSIDE"), ("sellDn", "SELL DOWNSIDE"), ("carry", "CARRY")):
    d = Dd[Dd.cell == cell]; print(f"-- {nm}"); split(d, d.rv > 80, "volatility > 80"); x = R[R.cell == cell]
    for lab, m in (("volatility > 80", x.rvv > 80), ("volatility <= 80", x.rvv <= 80)):
        y = x[m]; print(f"      {lab}, by distance (every level, % that lost): " + "; ".join(f"{d_}%: {q.ev.mean() * 100:.1f}" for d_, q in y.groupby("dist")))
    hi = x[x.rvv > 80]
    for lo in sorted(hi.dist.unique())[1:4]:
        y = hi[hi.dist >= lo].groupby(["asset", "D"]).ev.max(); print(f"      volatility > 80 and only levels {lo}%+ away: {y.mean() * 100:.1f}% of {len(y)} asset-days with a loss")
    print("      share of the rule's days with volatility > 80, by year: " + "; ".join(f"{y}: {(q.rv > 80).mean() * 100:.0f}%" for y, q in d.groupby("year")))
