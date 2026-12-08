#!/usr/bin/env python3
"""c28_regime_study.py — can the state of the market at entry tell quiet days from dangerous ones for the selling rules,
beyond what filter v1 and the sizing model already use? A brainstorm test, nothing here changes the shadow strategies.

    python research/scripts/c28_regime_study.py [--data-dir research/data] > research/data/c28_regime.txt

Needs c12_<a>_R.pkl / _F.pkl (c12_conditioning.py), the kline DBs and deribit_<a>.duckdb (hourly DVOL, from 2021-03-24).
Selling rules only (carry, sellDn, sellUp), ETH and BTC pooled. Everything is measured at each rule's standard entry time.

New state variables (all known at entry):
  iv      Deribit DVOL (30-day implied volatility, %)                      level, in thirds per asset
  iv/rv   DVOL divided by the 30-day realized volatility                   options rich (>1) or cheap (<1) against recent moves
  ivchg   DVOL now against 24 hours earlier (%)                            fear rising or fading
  heat    3-day realized volatility divided by the 30-day one              market hotter or cooler than its recent norm
  shock7  largest 24h move of the past week (excluding the last 24h), in typical daily moves   recent shock or not
1. risk by state, for trades filter v1 keeps and for the ones it skips, next to what 2026 prices paid in the same state
2. does adding these to the loss-probability model help on years it was not fitted on
3. strategies over the history: flat / sized, v1 / every trade, old model / extended model, and a simple budget dial
Prices: Polymarket has no prices before 2026, so a trade is priced at the 2026 average for its rule, asset and distance —
on v1-kept days for trades v1 keeps, on v1-skipped days for trades it skips. Risk is fact; $ are an assumption.
"""
import argparse, os, math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data")
ap.add_argument("--bankroll", type=float, default=20000); ap.add_argument("--day-cap", type=float, default=0.10); ap.add_argument("--kelly", type=float, default=0.10)
ap.add_argument("--save-model", default=None, help="write the implied-vol model (fitted on ALL years) and the sizing settings to this JSON file, for section 9 of the shadow review. Only written when asked, so the frozen file is not overwritten by a later run.")
ap.add_argument("--safety", type=float, default=1.75); ap.add_argument("--trade-cap", type=float, default=1500); ap.add_argument("--fee-rate", type=float, default=0.01)
a = ap.parse_args()
P = lambda n: os.path.join(a.data_dir, n); NY = ZoneInfo("America/New_York")
HOURS = {"carry": 24, "sellDn": 6, "sellUp": 9}; LEFT = {"sellDn": 6, "sellUp": 9}
wavg = lambda v, w: float(np.average(v, weights=w)) if len(v) and np.sum(w) > 0 else np.nan
mid = lambda d: int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())
noon = lambda d: int(datetime(d.year, d.month, d.day, 12, tzinfo=NY).timestamp())
entry = lambda cell, D: noon(D - timedelta(days=1)) if cell == "carry" else mid(D + timedelta(days=1)) - LEFT[cell] * 3600
VARS = [("iv", "implied vol level"), ("ivrv", "implied / realized vol"), ("ivchg", "implied vol change, 24h"), ("heat", "3-day / 30-day realized vol"), ("shock7", "largest 24h move of the past week")]
LAB = ["low", "mid", "high"]

# ---------- data ----------
R, F, PRICE, PRICE_S = [], [], {}, {}
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    r = pd.read_pickle(P(f"c12_{pre}_R.pkl")); r["asset"] = asset; r = r[r.cell.isin(HOURS)].copy()
    f = pd.read_pickle(P(f"c12_{pre}_F.pkl")); f["asset"] = asset; f = f[f.cell.isin(HOURS)].copy()
    # hourly closes: px[t] = last trade price before time t (t on the hour)
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts - open_ts % 3600 + 3600 AS t, arg_max(close, open_ts) AS px, count(*) AS n FROM klines GROUP BY 1").df()); d.close()
    k = pd.concat(parts).sort_values(["t", "n"]).drop_duplicates("t", keep="last").set_index("t").px
    k = k.reindex(range(int(k.index[0]), int(k.index[-1]) + 3600, 3600)).ffill()
    lr = np.log(k).diff(); rv3 = lr.rolling(72).std() * math.sqrt(24 * 365) * 100
    a24 = (k / k.shift(24) - 1).abs() * 100; m7 = a24.shift(24).rolling(144).max()        # largest |24h move| ending between 7 days and 24 hours ago
    d = duckdb.connect(P(f"deribit_{pre}.duckdb"), read_only=True); dv = d.execute("SELECT ts + 3600 AS t, close FROM dvol ORDER BY 1").df().set_index("t").close; d.close()
    dv = dv.reindex(range(int(dv.index[0]), int(dv.index[-1]) + 3600, 3600)).ffill(limit=6)
    for tab in (r, f):
        tab["te"] = [entry(c_, D_) for c_, D_ in zip(tab.cell, tab.D)]
        tab["iv"] = dv.reindex(tab.te.values).values; tab["ivrv"] = tab.iv / tab.rvv
        tab["ivchg"] = (tab.iv / dv.reindex(tab.te.values - 86400).values - 1) * 100
        tab["heat"] = rv3.reindex(tab.te.values).values / tab.rvv
        tab["shock7"] = m7.reindex(tab.te.values).values / (tab.rvv / math.sqrt(365))
    for cell in HOURS:
        y = f[f.cell == cell]; dists = sorted(r[r.cell == cell].dist.unique()); dd = np.array(dists, dtype=float)
        if not len(y): continue
        near = dd[np.abs(y.pct.values[:, None] - dd[None, :]).argmin(axis=1)]; kept = y.keep.values.astype(bool)
        for d_ in dists:
            mk, ms, m2 = (near == d_) & kept, (near == d_) & ~kept, near == d_
            anyp = wavg(y.q.values[m2], y.usd.values[m2]) if m2.sum() >= 20 else np.nan
            PRICE[(asset, cell, d_)] = wavg(y.q.values[mk], y.usd.values[mk]) if mk.sum() >= 20 else anyp
            PRICE_S[(asset, cell, d_)] = wavg(y.q.values[ms], y.usd.values[ms]) if ms.sum() >= 20 else anyp
    R.append(r); F.append(f)
R = pd.concat(R); F = pd.concat(F)
R = R[(R.rvv > 0) & R.r24v.notna() & R.trendv.notna()].copy(); R["v1"] = R.keep.astype(bool); R["ev"] = R.ev.astype(float)
R["sigd"] = R.rvv / math.sqrt(365); R["z"] = R.dist / (R.sigd * np.sqrt(R.cell.map(HOURS) / 24)); R["year"] = [d.year for d in R.D]
R["rngz"] = (R.rngv / R.sigd).fillna(0.0); R["r24z"] = R.r24v / R.sigd
R["price"] = [(PRICE if v_ else PRICE_S).get((a_, c_, d_), np.nan) for v_, a_, c_, d_ in zip(R.v1, R.asset, R.cell, R.dist)]
ALL = len(R); R = R[R.price.notna() & R.iv.notna() & R.ivchg.notna() & R.heat.notna() & R.shock7.notna()].reset_index(drop=True)
F = F[F.iv.notna()].copy(); F["v1"] = F.keep.astype(bool)
print(f"##### regime study: {R.D.nunique()} days ({R.D.min()} .. {R.D.max()}), {len(R):,} possible selling trades on ETH and BTC with implied-vol data ({ALL - len(R):,} earlier ones left out: DVOL starts 2021-03-24)")
print(f"      2026 prices for comparison: {F.D.nunique()} days of fills ({F.D.min()} .. {F.D.max()})")
print(f"      v1 keeps {R.v1.mean():.0%} of the trades; loss rate kept {R.ev[R.v1].mean()*100:.2f}%, skipped {R.ev[~R.v1].mean()*100:.2f}%")

# thirds per asset and rule, edges from the history, applied to the 2026 fills too
for v, _ in VARS:
    R[v + "_b"] = ""; F[v + "_b"] = ""
    for (as_, c_), g in R.groupby(["asset", "cell"]):
        e = g[v].quantile([1 / 3, 2 / 3]).values
        R.loc[g.index, v + "_b"] = np.array(LAB)[np.searchsorted(e, g[v].values)]
        m = (F.asset == as_) & (F.cell == c_); F.loc[m, v + "_b"] = np.array(LAB)[np.searchsorted(e, F.loc[m, v].values)]

print("\n################ 1. RISK BY STATE (thirds of each variable, per asset and rule) ################")
print("loss % = share of trades that lose in the history. afford % = the loss rate the 2026 price can pay for (1 - price, $-weighted) on days in the same third;")
print("margin = afford - loss. 'fill days' = how many 2026 days that price rests on (under ~15 is thin).")
for flag, title in ((True, "TRADES FILTER v1 KEEPS"), (False, "TRADES FILTER v1 SKIPS (what 'no filter' adds)")):
    print(f"\n==== {title} ====")
    for v, name in VARS:
        rows = []
        for cell in HOURS:
            for b in LAB:
                g = R[(R.v1 == flag) & (R.cell == cell) & (R[v + "_b"] == b)]; y = F[(F.v1 == flag) & (F.cell == cell) & (F[v + "_b"] == b)]
                aff = (1 - wavg(y.q.values, y.usd.values)) * 100 if len(y) >= 20 else np.nan
                rows.append(dict(rule=cell, third=b, median=round(g[v].median(), 2) if len(g) else np.nan, trades=len(g), days=g.D.nunique(), loss=round(g.ev.mean() * 100, 2) if len(g) else np.nan,
                                 afford=round(aff, 2), margin=round(aff - g.ev.mean() * 100, 2) if len(g) and aff == aff else np.nan, fill_days=y.D.nunique()))
        t = pd.DataFrame(rows).rename(columns={"loss": "loss %", "afford": "afford %", "margin": "margin pts", "fill_days": "fill days"})
        print(f"\n-- {name} ({v}) --"); print(t.to_string(index=False))

# ---------- 2. model ----------
def fit(X, y, l2=1.0, it=60):
    b = np.zeros(X.shape[1]); pen = np.r_[0, np.ones(X.shape[1] - 1)]
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ b))); g = X.T @ (y - p) - l2 * pen * b; Hs = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag(pen)
        s = np.linalg.solve(Hs, g); b += s
        if np.abs(s).max() < 1e-8: break
    return b
def feats(d, cell, ext):
    cols = [np.ones(len(d)), np.log(d.z.values), np.minimum(d.r24z.values, 0), np.maximum(d.r24z.values, 0), (d.trendv.values >= 0).astype(float), (d.asset.values == "bitcoin").astype(float)]
    names = ["const", "log z", "24h fall", "24h rise", "above 30d avg", "bitcoin"]
    if cell != "carry": cols.append(d.rngz.values); names.append("range so far")
    if ext:
        cols += [np.log(d.ivrv.values), np.clip(d.ivchg.values, -30, 60) / 10, np.log(d.heat.values.clip(0.05)), np.log(d.shock7.values.clip(0.05))]
        names += ["log iv/rv", "iv change /10%", "log heat", "log shock7"]
    return np.column_stack(cols), names
ll = lambda y, p: float(-np.mean(y * np.log(p.clip(1e-6)) + (1 - y) * np.log((1 - p).clip(1e-6))))
print("\n################ 2. DOES THE LOSS-PROBABILITY MODEL IMPROVE WITH THE NEW INPUTS? (every prediction is for a year the model was not fitted on) ################")
print("'old' = the inputs of the frozen sizing model (distance in typical moves, 24h fall/rise, above/below 30d average, asset, range so far), refitted on this period; 'new' = old + the four new inputs;")
print("'iv' = the old inputs with nothing added, but with a typical move measured from the options (DVOL) instead of from the past 30 days of prices.")
print("log loss: lower is better. 'safest/riskiest fifth' = actual loss % of the fifth of trades the model calls safest/riskiest (a better model pushes these further apart).")
R["p_old"] = np.nan; R["p_new"] = np.nan; R["p_iv"] = np.nan; rows = []; IVMODEL = {}
def ivview(d):          # same inputs as 'old', but a "typical move" is taken from the options (DVOL) instead of the past 30 days
    d = d.copy(); sg = d.iv / math.sqrt(365); d["z"] = d.dist / (sg * np.sqrt(d.cell.map(HOURS) / 24)); d["r24z"] = d.r24v / sg; d["rngz"] = (d.rngv / sg).fillna(0.0); return d
for cell in HOURS:
    idx = R.index[R.cell == cell]; d = R.loc[idx]; y = d.ev.values
    for ext, col in ((False, "p_old"), (True, "p_new"), (False, "p_iv")):
        X, names = feats(ivview(d) if col == "p_iv" else d, cell, ext)
        for yr in sorted(d.year.unique()):
            te = (d.year == yr).values; R.loc[idx[te], col] = 1 / (1 + np.exp(-(X[te] @ fit(X[~te], y[~te]))))
        if col == "p_iv": IVMODEL[cell] = {"features": names, "coef": [float(v_) for v_ in fit(X, y)]}
        if ext: b = fit(X, y); coef = ", ".join(f"{n_} {v_:+.2f}" for n_, v_ in zip(names[-4:], b[-4:]))
    d = R.loc[idx]; r_ = dict(rule=cell, trades=len(d), base=round(ll(y, np.full(len(y), y.mean())), 4))
    for col in ("p_old", "p_new", "p_iv"):
        q = pd.qcut(d[col], 5, labels=False, duplicates="drop"); yr = d.groupby("year").apply(lambda g: g.ev.mean() / g[col].mean())
        r_.update({f"{col[2:]} log loss": round(ll(y, d[col].values), 4), f"{col[2:]} safest fifth %": round(d.ev[q == 0].mean() * 100, 2), f"{col[2:]} riskiest fifth %": round(d.ev[q == q.max()].mean() * 100, 2),
                   f"{col[2:]} worst year act/pred": round(yr.max(), 2)})
    rows.append(r_); print(f"   {cell}: effect of the new inputs, all years (log-odds; negative = safer): {coef}")
t = pd.DataFrame(rows).rename(columns={"base": "no-model log loss"}); print(t.to_string(index=False))
print("\nby year, log loss old / new / iv (all three rules):  " + ", ".join(f"{y_}: {ll(g.ev.values, g.p_old.values):.4f} / {ll(g.ev.values, g.p_new.values):.4f} / {ll(g.ev.values, g.p_iv.values):.4f}" for y_, g in R.groupby("year")))
for flag, nm in ((True, "v1-kept"), (False, "v1-skipped")):
    g = R[R.v1 == flag]; print(f"{nm} trades only: log loss old {ll(g.ev.values, g.p_old.values):.4f}, new {ll(g.ev.values, g.p_new.values):.4f}, iv {ll(g.ev.values, g.p_iv.values):.4f}")

if a.save_model:
    import json
    with open(a.save_model, "w") as fh:
        json.dump({"fitted_on": f"{R.D.min()} .. {R.D.max()}", "trades": int(len(R)), "hours": HOURS, "safety": a.safety, "kelly": a.kelly, "bankroll": a.bankroll, "day_cap": a.day_cap, "trade_cap": a.trade_cap,
                   "vol": "Deribit DVOL (30-day implied volatility, %), last hourly close known at the snapshot",
                   "inputs": "as research/c18_model.json, but daily vol % = DVOL / sqrt(365) instead of the 30-day realized vol: z = distance % / (daily vol % * sqrt(hours left / 24)); 24h fall/rise = min/max(24h move %, 0) / daily vol %; "
                   "above 30d avg = 1 if the day's opening price is at or above its 30-day average; bitcoin = 1 for BTC; range so far = (day's high - low so far) / day's first price, in %, / daily vol %",
                   "rules": IVMODEL}, fh, indent=1)
    print(f"\nimplied-vol model and sizing settings written to {a.save_model}")

# ---------- 3. strategies ----------
CAP = a.bankroll * a.day_cap; R["be"] = 1 - R.price
def stake(pcol): return a.kelly * a.bankroll * ((R.be - a.safety * R[pcol]) / R.be).clip(lower=0).values
def run(mask, raw, name, cap=None):
    x = R[mask].copy(); x["raw"] = np.minimum(np.asarray(raw)[np.asarray(mask)], a.trade_cap); x = x[x.raw > 0]
    capv = CAP if cap is None else x.D.map(cap).values
    tot = x.groupby("D").raw.transform("sum"); x["stake"] = x.raw * np.minimum(1.0, capv / tot)
    win = 1 - x.ev; fee = a.fee_rate * (1 - x.price)
    x["pnl"] = x.stake * (win / x.price - 1 - fee); x["pnl1"] = x.stake * (win / np.minimum(x.price + 0.01, 0.999) - 1 - fee)
    d = x.groupby("D").agg(pnl=("pnl", "sum"), pnl1=("pnl1", "sum"), stake=("stake", "sum")).sort_index()
    eq = d.pnl.cumsum(); dd = (eq - eq.cummax()).min(); yr = d.pnl.groupby(np.array([t_.year for t_ in d.index])).sum()
    return {"strategy": name, "trades": len(x), "of them v1-skipped": int((~x.v1).sum()), "days": len(d), "staked/day $": round(d.stake.mean()), "total P&L $": round(d.pnl.sum()), "per $ staked %": round(d.pnl.sum() / d.stake.sum() * 100, 2),
            "loss rate %": round(wavg(x.ev.values, x.stake.values) * 100, 2), "losing days": int((d.pnl < 0).sum()), "worst day $": round(d.pnl.min()), "worst year $": round(yr.min()), "losing years": int((yr < 0).sum()),
            "max drawdown $": round(dd), "P&L if prices 1pt worse $": round(d.pnl1.sum())}, yr
allm = np.ones(len(R), bool); flat = np.full(len(R), 1000.0)
# simple dial: the day's budget follows implied/realized vol at the start of the day's trades (thirds of the asset-averaged ratio, fixed from the whole history)
dstate = R.groupby("D").ivrv.mean(); e = dstate.quantile([1 / 3, 2 / 3]).values; dial = dstate.map(lambda v: CAP * (0.5 if v < e[0] else (1.0 if v < e[1] else 1.5)))
dialm = R.D.map(dstate).map(lambda v: 0.5 if v < e[0] else (1.0 if v < e[1] else 1.5)).values
S = [("A. flat $1,000, every v1 trade", R.v1.values, flat, None), ("B. flat $1,000, every trade (no filter)", allm, flat, None),
     ("C. sized, v1 trades, old model (today's sized book)", R.v1.values, stake("p_old"), None), ("D. sized, v1 trades, new model", R.v1.values, stake("p_new"), None),
     ("E. sized, every trade, old model", allm, stake("p_old"), None), ("F. sized, every trade, new model", allm, stake("p_new"), None),
     ("H. sized, v1 trades, old inputs measured with implied vol", R.v1.values, stake("p_iv"), None), ("I. sized, every trade, old inputs measured with implied vol", allm, stake("p_iv"), None),
     (f"G. C with a dial: stakes and day budget x0.5 / x1 / x1.5 by implied/realized vol (cuts {e[0]:.2f}, {e[1]:.2f})", R.v1.values, stake("p_old") * dialm, dial)]
print(f"\n################ 3. STRATEGIES OVER THE HISTORY (bankroll ${a.bankroll:,.0f}, day cap ${CAP:,.0f}, trade cap ${a.trade_cap:,.0f}, Kelly x{a.kelly}, safety x{a.safety}; taker fee {a.fee_rate}) ################")
out, yrs = [], {}
for n_, m_, r_, c_ in S:
    o, y_ = run(m_, r_, n_, c_); out.append(o); yrs[n_[:1]] = y_
for o in out: print("   " + o["strategy"])
t = pd.DataFrame(out); t["strategy"] = t.strategy.str[:1]; print(t.set_index("strategy").T.to_string())
print("\nP&L by year ($):"); print(pd.DataFrame(yrs).round(0).fillna(0).astype(int).to_string())
sk = R[~R.v1]
print(f"\nthe v1-skipped trades the models would still take (cautious edge > 0): old model {(stake('p_old')[~R.v1.values] > 0).sum():,} of {len(sk):,}, new model {(stake('p_new')[~R.v1.values] > 0).sum():,}; "
      f"their actual loss rate: old {sk.ev[stake('p_old')[~R.v1.values] > 0].mean()*100:.2f}%, new {sk.ev[stake('p_new')[~R.v1.values] > 0].mean()*100:.2f}% (all skipped: {sk.ev.mean()*100:.2f}%)")
