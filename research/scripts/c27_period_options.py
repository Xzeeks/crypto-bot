#!/usr/bin/env python3
"""c27_period_options.py — weekly / monthly touch ladders against Deribit options, STRIKE BY STRIKE.

    python research/scripts/c27_period_options.py [--data-dir research/data]

c26 compared these ladders with one flat volatility (Deribit's 30-day index). This uses the option trades themselves
(deribit_<a>_long.duckdb: c21 run with --max-days 35 from 2025-08-25), so each barrier gets the implied volatility of ITS OWN
level and horizon:
  * per 6-hour bucket and Deribit expiry, the median implied volatility by strike of out-of-the-money option trades in the
    12 hours BEFORE the bucket (24 hours if those are too few) — nothing from the bucket itself;
  * total variance at the barrier's level, interpolated in time between the expiries either side of the ladder's end;
  * touch probability from the reflection formula at that variance (the smile's shape between spot and barrier is ignored).
Barriers further out than anything that traded on Deribit get no option figure and drop out — coverage is reported.

Observations are one per market per 6 hours (size-weighted Polymarket Yes price), as in c26. BTC and ETH move together, so
standard errors are clustered by PERIOD (the week or month), not by event: a pooled BTC+ETH month counts once.
"""
import argparse, os, sys
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optlib import N, total_var, YEAR
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--min-event-volume", type=float, default=300000)
a = ap.parse_args()
D = a.data_dir; BK = 6 * 3600
PRE = {"ethereum": "eth", "bitcoin": "btc"}; SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}
def fmt(x): return f"{x:,.3f}" if abs(x) < 10 else f"{x:,.0f}"
def V(t0, t1): return (np.asarray(t1, float) - np.asarray(t0, float)) / 3600.0      # plain calendar time: horizons here are days, not hours


def touch_prob(S, B, w, up):
    S, B, w = np.asarray(S, float), np.asarray(B, float), np.asarray(w, float)
    b = np.where(up, np.log(B / S), np.log(S / B)); sw = np.sqrt(np.maximum(w, 1e-12))
    p = np.where(up, N((-b - w / 2) / sw) + (S / B) * N((-b + w / 2) / sw), N((-b + w / 2) / sw) + (S / B) * N((-b - w / 2) / sw))
    return np.where(b <= 0, 1.0, np.clip(p, 0.0, 1.0))


def load_smiles(asset):
    c = duckdb.connect(os.path.join(D, f"deribit_{PRE[asset]}_long.duckdb"), read_only=True)
    t = c.execute("""SELECT ts, expiry_ts, strike, iv FROM trades WHERE iv > 5 AND iv < 400 AND index_price > 0 AND expiry_ts - ts > 3600
                       AND ((cp = 'C' AND strike >= index_price * 0.995) OR (cp = 'P' AND strike <= index_price * 1.005))""").df(); c.close()
    t["tb"] = t.ts // BK
    def nodes(lags):
        u = pd.concat([t.assign(use=t.tb + L) for L in lags]); g = u.groupby(["use", "expiry_ts", "strike"]).iv.median().reset_index(); out = {}
        for (use, exp), s in g.groupby(["use", "expiry_ts"]):
            if exp > use * BK and len(s) >= 2: out[(int(use), int(exp))] = (s.strike.values, s.iv.values / 100.0)
        return out
    near, far = nodes((1, 2)), nodes((1, 2, 3, 4)); exps = {}
    for (use, exp) in far: exps.setdefault(use, []).append(exp)
    return near, far, {u: sorted(v) for u, v in exps.items()}, len(t)


def spot_series(asset):
    parts = []
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_hit_weekly.duckdb", f"{PRE[asset]}_hit_monthly.duckdb"):
        p = os.path.join(D, n)
        if os.path.exists(p):
            c = duckdb.connect(p, read_only=True); parts.append(c.execute("SELECT open_ts // 3600 AS h, ARG_MAX(close, open_ts) AS close, COUNT(*) AS n FROM klines GROUP BY 1").df()); c.close()
    k = pd.concat(parts).sort_values(["h", "n"]).drop_duplicates("h", keep="last").set_index("h").close.sort_index()
    return k


def observations(asset, period, k, sm):
    p = os.path.join(D, f"{PRE[asset]}_hit_{period}.duckdb")
    if not os.path.exists(p): return None
    c = duckdb.connect(p, read_only=True)
    f = c.execute(f"""SELECT m.event_slug, m.condition_id, m.direction, m.strike, m.window_end, m.outcome, e.volume AS ev_volume, e.period_end,
                             f.ts // {BK} AS b, SUM(f.size) AS shares,
                             SUM(f.size * CASE WHEN f.token = m.yes_token THEN f.price ELSE 1 - f.price END) / SUM(f.size) AS pm, SUM(f.size * f.ts) / SUM(f.size) AS t
                      FROM fills f JOIN markets m USING (condition_id) JOIN events e ON e.slug = m.event_slug
                      WHERE m.outcome IS NOT NULL AND f.price > 0 AND f.price < 1 AND f.size > 0 AND f.ts >= m.window_start AND f.ts < m.window_end - 7200
                      GROUP BY ALL""").df(); c.close()
    f = f[f.ev_volume >= a.min_event_volume].copy()
    f["spot"] = k.reindex((f.t // 3600).astype(int) - 1).values; f = f.dropna(subset=["spot"])
    up = (f.direction == "↑").values
    f["pct"] = np.where(up, f.strike / f.spot - 1, 1 - f.strike / f.spot) * 100; f = f[f.pct > 0].copy(); up = (f.direction == "↑").values
    f["days"] = (f.window_end - f.t) / 86400
    near, far, exps = sm; opt = np.full(len(f), np.nan); iv = np.full(len(f), np.nan)
    for i, r in enumerate(f.itertuples()):
        w = total_var(near, far, exps, V, int(r.b), np.array([float(r.t)]), float(r.window_end), np.array([float(r.strike)]))
        if w is None or np.isnan(w[0, 0]): continue
        opt[i] = touch_prob(r.spot, r.strike, w[0, 0], r.direction == "↑"); iv[i] = np.sqrt(w[0, 0] / max((r.window_end - r.t) / YEAR, 1e-9))
    f["opt"] = opt; f["iv"] = iv; f["asset"] = SHORT[asset]; f["period"] = period
    f["cluster"] = pd.to_datetime(f.period_end, unit="s").dt.strftime("%Y-%m-%d")
    return f


def slope(g):
    x = (g.opt - g.pm).values; y = (g.outcome - g.pm).values
    X = np.column_stack([np.ones(len(x)), x]); XtX = np.linalg.inv(X.T @ X); beta = XtX @ X.T @ y; e = y - X @ beta; meat = np.zeros((2, 2))
    for _, idx in g.groupby("cluster").indices.items():
        v = X[idx].T @ e[idx]; meat += np.outer(v, v)
    cov = XtX @ meat @ XtX
    return float(beta[1]), float(np.sqrt(cov[1, 1]))


def by_cluster(g, col):
    d = g.groupby("cluster")[col].mean(); n = len(d)
    return d.mean(), (d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 2 and d.std(ddof=1) > 0 else np.nan), n


def report(o_all, title):
    o = o_all.dropna(subset=["opt"])
    print(f"\n######## {title}: {len(o_all):,} observations, option figure for {len(o):,} ({100 * len(o) / max(len(o_all), 1):.0f}%), {o.cluster.nunique()} periods")
    if len(o) < 200: print("too few to report"); return
    far_ = o_all[o_all.opt.isna()]
    print(f"   observations without an option figure: average Polymarket Yes price {far_.pm.mean():.3f}, average distance {far_.pct.mean():.0f}% (the far barriers)")
    print(f"   forecast error (Brier, lower is better): Polymarket {((o.pm - o.outcome) ** 2).mean():.4f}   options, strike by strike {((o.opt - o.outcome) ** 2).mean():.4f}")
    rows = []
    for lab, g in (("all", o), ("Yes 2-50c", o[o.pm.between(.02, .5)]), ("Yes 50-98c", o[o.pm.between(.5, .98)]), ("↑ only", o[o.direction == "↑"]), ("↓ only", o[o.direction == "↓"]),
                   ("over half the period left", o[o.days > (15 if "MONTHLY" in title else 3.5)]), ("under half left", o[o.days <= (15 if "MONTHLY" in title else 3.5)])):
        if len(g) < 150 or g.cluster.nunique() < 8: continue
        b, se = slope(g); rows.append(dict(subset=lab, obs=len(g), periods=g.cluster.nunique(), pm=g.pm.mean(), opt=g.opt.mean(), happened=g.outcome.mean(), slope=b, se=se, t=b / se if se > 0 else np.nan))
    print("   slope: cents earned by buying Yes for each 1c the options sit above Polymarket (0 = Polymarket right, 1 = options right)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    GB = [-1, -.10, -.04, -.015, .015, .04, .10, 1]; GL = ["pm 10c+ below", "4-10c below", "1.5-4c below", "within 1.5c", "1.5-4c above", "4-10c above", "pm 10c+ above"]
    o2 = o.assign(g=pd.cut(o.pm - o.opt, GB, labels=GL), buy_yes=o.outcome - o.pm); rows = []
    for lab, g in o2.groupby("g", observed=True):
        m, t, n = by_cluster(g, "buy_yes"); rows.append(dict(gap=lab, obs=len(g), periods=n, pm=g.pm.mean(), opt=g.opt.mean(), happened=g.outcome.mean(), buy_yes=g.buy_yes.mean(), period_avg=m, t=t))
    print("   by size of gap (buy_yes = happened - pm per share; period_avg and t are across periods):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))


allo = []
for asset in ("bitcoin", "ethereum"):
    if not os.path.exists(os.path.join(D, f"deribit_{PRE[asset]}_long.duckdb")): print(f"missing deribit_{PRE[asset]}_long.duckdb — run c21 with --max-days 35 --out ..._long.duckdb"); continue
    near, far, exps, n = load_smiles(asset); k = spot_series(asset)
    print(f"{SHORT[asset]}: {n:,} out-of-the-money option trades; smiles for {len(near):,} (6-hour bucket, expiry) pairs")
    for period in ("weekly", "monthly"):
        o = observations(asset, period, k, (near, far, exps))
        if o is not None: allo.append(o)
if not allo: raise SystemExit("nothing to report")
O = pd.concat(allo, ignore_index=True); O.to_pickle(os.path.join(D, "c27_obs.pkl"))
for period in ("weekly", "monthly"):
    for asset in ("BTC", "ETH"):
        g = O[(O.asset == asset) & (O.period == period)]
        if len(g): report(g, f"{asset} {period.upper()}")
    g = O[O.period == period]
    if g.asset.nunique() > 1: report(g, f"BTC + ETH {period.upper()} POOLED")
