#!/usr/bin/env python3
"""c22_options_vs_ladder.py — Polymarket ladder prices against the odds implied by Deribit options, and against what happened.

    python research/scripts/c22_options_vs_ladder.py [--data-dir research/data] [--assets ethereum,bitcoin]

Needs <asset>_above.duckdb / <asset>_hit.duckdb (Polymarket fills, outcomes, Binance candles), deribit_<btc|eth>.duckdb
(c21_deribit_backfill.py) and, for the time-of-day pattern, census_<asset>.duckdb.

For every Polymarket taker fill, the option-implied probability of the same event at that minute:
  * smile      per Deribit expiry, the median implied volatility by strike of the out-of-the-money option trades in the two
               full hours BEFORE the fill's hour (no look-ahead; up to six hours back if those are empty), interpolated in strike.
  * horizon    Deribit expires at 08:00 UTC, the ladders settle at noon New York (close) or run to midnight New York (touch).
               Total variance is interpolated between the expiries either side of the settlement, in "volatility time": hours are
               weighted by how much the price actually moves in that hour of the week (from the 1-minute candles since 2024).
  * close      P(close > K) = minus the slope of the option price in strike (so the smile's skew is included), forward = spot.
  * touch      P(barrier touched before the window ends) from the reflection formula at the barrier's own implied volatility.
               This ignores the shape of the smile between spot and the barrier — treat the touch numbers as approximate.
Fills are then averaged into one observation per market per hour (size-weighted): pm = Polymarket's Yes price, opt = the
option-implied probability, and the outcome (1 = Yes) from the resolved market.

"days" in the tables are event-days; standard errors and t-values are computed across event-days, because everything on one
ladder on one day moves together.
"""
import argparse, os
from datetime import datetime, timedelta, timezone
from math import erf, sqrt
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
NY = ZoneInfo("America/New_York"); YEAR = 365.0 * 86400
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--assets", default="ethereum,bitcoin")
ap.add_argument("--out", default=None, help="pickle of the market-hour observations (default <data-dir>/c22_obs.pkl)")
a = ap.parse_args()
PRE = {"ethereum": "eth", "bitcoin": "btc"}; SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}
D = a.data_dir
_erf = np.vectorize(erf)
def N(x): return 0.5 * (1 + _erf(np.asarray(x, float) / sqrt(2)))
def fmt(x): return f"{x:,.3f}" if abs(x) < 10 else f"{x:,.0f}"


# ---------- volatility time: weight of each hour of the week ----------
def vol_clock(asset, t_lo, t_hi):
    """-> function V(t0, t1): seasonal-variance-weighted hours between two unix times (arrays ok)."""
    k = None
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_above.duckdb"):
        p = os.path.join(D, n)
        if os.path.exists(p):
            c = duckdb.connect(p, read_only=True)
            k = c.execute(f"SELECT open_ts, close FROM klines WHERE open_ts >= {int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())} AND open_ts % 3600 = 0 ORDER BY open_ts").df(); c.close()
            if len(k) > 24 * 60: break
    prof = np.ones(168)
    if k is not None and len(k) > 24 * 60:
        r2 = np.log(k.close).diff().shift(-1) ** 2; ok = (k.open_ts.diff().shift(-1) == 3600)
        how = ((k.open_ts // 3600 + 3 * 24) % 168).astype(int)          # hour of week, 0 = Monday 00:00 UTC (1970-01-01 was a Thursday)
        m = pd.Series(r2[ok].values).groupby(how[ok].values).mean()
        prof = m.reindex(range(168)).fillna(m.mean()).values; prof = prof / prof.mean()
    h0 = int(t_lo // 3600) - 24; h1 = int(t_hi // 3600) + 24 * 6
    hours = np.arange(h0, h1 + 1); w = prof[((hours + 3 * 24) % 168).astype(int)]
    cum = np.concatenate([[0.0], np.cumsum(w)]); edges = np.arange(h0, h1 + 2) * 3600.0
    def V(t0, t1): return np.interp(t1, edges, cum) - np.interp(t0, edges, cum)
    return V, prof


# ---------- Deribit smiles by hour ----------
def load_smiles(asset):
    p = os.path.join(D, f"deribit_{PRE[asset]}.duckdb")
    c = duckdb.connect(p, read_only=True)
    t = c.execute("""SELECT ts, expiry_ts, strike, iv FROM trades
                     WHERE iv > 5 AND iv < 400 AND index_price > 0 AND expiry_ts - ts > 900
                       AND ((cp = 'C' AND strike >= index_price * 0.995) OR (cp = 'P' AND strike <= index_price * 1.005))""").df(); c.close()
    t["hb"] = t.ts // 3600
    def nodes(lags):
        u = pd.concat([t.assign(use=t.hb + L) for L in lags])
        g = u.groupby(["use", "expiry_ts", "strike"]).iv.median().reset_index()
        out = {}
        for (use, exp), s in g.groupby(["use", "expiry_ts"]):
            if exp > use * 3600: out[(int(use), int(exp))] = (s.strike.values, s.iv.values / 100.0)
        return out
    near, far = nodes((1, 2)), nodes((1, 2, 3, 4, 5, 6))
    exps = {}
    for (use, exp) in far: exps.setdefault(use, []).append(exp)
    return near, far, {u: sorted(v) for u, v in exps.items()}, (int(t.ts.min()), int(t.ts.max()))


def smile_iv(near, far, use, exp, ks):
    """implied vol at strikes ks (array) for one expiry as known at the start of hour `use`; nan where it would be extrapolated far."""
    s = near.get((use, exp)); src = 0
    if s is None or len(s[0]) < 3: s = far.get((use, exp)); src = 1
    if s is None or len(s[0]) < 2: return None
    K, iv = s; v = np.interp(ks, K, iv)
    step = np.median(np.diff(K)) if len(K) > 1 else 0.0
    v = np.where((ks < K[0] - 1.5 * step) | (ks > K[-1] + 1.5 * step), np.nan, v)
    return v


def total_var(near, far, exps, V, use, t, T, ks):
    """Total variance from t (array) to T (scalar) at strikes ks -> array [len(t), len(ks)], or None."""
    ex = [e for e in exps.get(use, []) if e > t.max() + 900]
    if not ex: return None
    hi = next((e for e in ex if e >= T), None)
    lo = max((e for e in ex if e < T), default=None)
    if hi is None:                                       # settlement beyond the last short-dated expiry: extend the last one flat
        iv = smile_iv(near, far, use, ex[-1], ks)
        if iv is None: return None
        return (iv ** 2)[None, :] * ((ex[-1] - t) / YEAR)[:, None] * (V(t, T) / V(t, ex[-1]))[:, None]
    ivh = smile_iv(near, far, use, hi, ks)
    if ivh is None: return None
    wh = (ivh ** 2)[None, :] * ((hi - t) / YEAR)[:, None]
    if lo is None: return wh * (V(t, T) / V(t, hi))[:, None]
    ivl = smile_iv(near, far, use, lo, ks)
    if ivl is None: return wh * (V(t, T) / V(t, hi))[:, None]
    wl = (ivl ** 2)[None, :] * ((lo - t) / YEAR)[:, None]
    return wl + (wh - wl) * float(V(lo, T) / V(lo, hi))


def p_above(S, K, w3, h):
    """P(S_T > K) with skew: -(C(K+h) - C(K-h)) / 2h. w3: total variance at K-h, K, K+h (columns)."""
    def call(k, w):
        sw = np.sqrt(np.maximum(w, 1e-12)); d1 = (np.log(S / k) + w / 2) / sw
        return S * N(d1) - k * N(d1 - sw)
    p = (call(K - h, w3[:, 0]) - call(K + h, w3[:, 2])) / (2 * h)
    return np.clip(p, 0.0, 1.0)


def p_touch(S, B, w, up):
    """P(barrier touched) for a driftless price (log drift -w/2): reflection formula with the barrier's own implied variance."""
    b = np.log(B / S) if up else np.log(S / B)
    sw = np.sqrt(np.maximum(w, 1e-12))
    if up: p = N((-b - w / 2) / sw) + (S / B) * N((-b + w / 2) / sw)
    else: p = N((-b + w / 2) / sw) + (S / B) * N((-b - w / 2) / sw)
    return np.where(b <= 0, np.nan, np.clip(p, 0.0, 1.0))


def wend(ed):
    d = datetime.fromisoformat(ed); return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())


def build(asset):
    near, far, exps, (d_lo, d_hi) = load_smiles(asset)
    V, prof = vol_clock(asset, d_lo, d_hi)
    obs = []
    for fam in ("above", "hit"):
        p = os.path.join(D, f"{PRE[asset]}_{fam}.duckdb")
        if not os.path.exists(p): continue
        c = duckdb.connect(p, read_only=True)
        dcol = "m.direction" if fam == "hit" else "''"
        endc = "m.window_end" if fam == "hit" else "m.resolve_ts"
        f = c.execute(f"""SELECT m.condition_id, CAST(m.event_date AS VARCHAR) AS event_date, {dcol} AS direction, m.strike, {endc} AS t_end, m.outcome,
                                 f.ts, f.size, CASE WHEN f.token = m.yes_token THEN f.price ELSE 1 - f.price END AS p_yes
                          FROM fills f JOIN markets m USING (condition_id)
                          WHERE m.outcome IS NOT NULL AND f.ts >= {d_lo + 6 * 3600} AND f.ts < {endc} - 300 AND f.price > 0 AND f.price < 1 AND f.size > 0""").df()
        k = c.execute("SELECT open_ts, close FROM klines").df(); c.close()
        spot = pd.Series(k.close.values, index=k.open_ts.values)
        f["spot"] = spot.reindex((f.ts // 60 * 60 - 60).values).values           # last finished minute before the fill
        f = f.dropna(subset=["spot"]); f["event_date"] = f.event_date.str[:10]
        if fam == "hit": f["t_end"] = np.minimum(f.t_end, f.event_date.map(wend))
        f["use"] = f.ts // 3600
        for (cid, use), g in f.groupby(["condition_id", "use"], sort=False):
            K = float(g.strike.iloc[0]); T = float(g.t_end.iloc[0]); t = g.ts.values.astype(float); S = g.spot.values
            h = 0.0025 * float(np.median(S)); ks = np.array([K - h, K, K + h])
            w = total_var(near, far, exps, V, int(use), t, T, ks)
            if w is None or np.isnan(w).any(): opt = np.full(len(g), np.nan)
            elif fam == "above": opt = p_above(S, K, w, h)
            else: opt = p_touch(S, K, w[:, 1], g.direction.iloc[0] == "↑")
            sz = g["size"].values; ok = ~np.isnan(opt)
            up = (g.direction.iloc[0] == "↑") if fam == "hit" else None
            pct = (S / K - 1) * 100 if fam == "above" else ((K / S - 1) * 100 if up else (1 - K / S) * 100)
            obs.append(dict(asset=asset, fam=fam, event=g.event_date.iloc[0], direction=g.direction.iloc[0], strike=K, use=int(use), outcome=int(g.outcome.iloc[0]),
                            shares=sz.sum(), pm=float(np.average(g.p_yes.values, weights=sz)), opt=float(np.average(opt[ok], weights=sz[ok])) if ok.any() else np.nan,
                            pct=float(np.average(pct, weights=sz)), hours=float(np.average((T - t) / 3600, weights=sz)),
                            ivK=float(np.sqrt(np.nanmean(w[:, 1]) / max(np.mean(T - t) / YEAR, 1e-9))) if (w is not None and not np.isnan(w[:, 1]).all()) else np.nan))
    return pd.DataFrame(obs), prof


def by_day(o, col):
    """mean of a per-observation column, with a t-value across event-days."""
    d = o.groupby("event")[col].mean(); n = len(d)
    return d.mean(), (d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 2 and d.std(ddof=1) > 0 else np.nan), n


def slope(g):
    """OLS of (outcome - pm) on (opt - pm) with an intercept; standard error clustered by event-day."""
    x = (g.opt - g.pm).values; y = (g.outcome - g.pm).values
    X = np.column_stack([np.ones(len(x)), x]); XtX = np.linalg.inv(X.T @ X); beta = XtX @ X.T @ y; e = y - X @ beta
    meat = np.zeros((2, 2))
    for _, idx in g.groupby("event").indices.items():
        v = X[idx].T @ e[idx]; meat += np.outer(v, v)
    cov = XtX @ meat @ XtX
    return float(beta[1]), float(np.sqrt(cov[1, 1]))


def calib(o, key, bins, labels):
    o = o.assign(b=pd.cut(o[key], bins, labels=labels, include_lowest=True))
    t = o.groupby("b", observed=True).agg(obs=("pm", "size"), days=("event", "nunique"), pm=("pm", "mean"), opt=("opt", "mean"), happened=("outcome", "mean")).reset_index()
    t["pm_minus_happened"] = t.pm - t.happened; t["opt_minus_happened"] = t.opt - t.happened
    return t


def report(o, title):
    print(f"\n######## {title} — {len(o):,} market-hours, {o.event.nunique()} event-days ({o.event.min()} .. {o.event.max()})")
    print("\n1. Who is better calibrated? Observations grouped by POLYMARKET's Yes price. 'happened' = share that resolved Yes.")
    PB = [0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .95, .98, 1]; PL = ["0-2c", "2-5c", "5-10c", "10-20c", "20-35c", "35-50c", "50-65c", "65-80c", "80-90c", "90-95c", "95-98c", "98-100c"]
    print(calib(o, "pm", PB, PL).to_string(index=False, float_format=fmt))
    print("\n2. The same, grouped by the OPTIONS-implied probability.")
    print(calib(o, "opt", PB, PL).to_string(index=False, float_format=fmt))
    b_pm = (o.pm - o.outcome) ** 2; b_op = (o.opt - o.outcome) ** 2
    o2 = o.assign(dbrier=b_pm - b_op)
    m, t_, n = by_day(o2, "dbrier")
    print(f"\n3. Forecast error (Brier score, lower is better): Polymarket {b_pm.mean():.5f}   options {b_op.mean():.5f}   "
          f"difference {m:+.5f} per day-average (t = {t_:.1f} across {n} days; positive = options better)")
    rows = []
    for lab, lo, hi in (("under 3h", 0, 3), ("3-6h", 3, 6), ("6-12h", 6, 12), ("12-24h", 12, 24), ("over 24h", 24, 1e9)):
        g = o2[(o2.hours >= lo) & (o2.hours < hi)]
        if len(g) < 50: continue
        m, t_, n = by_day(g, "dbrier")
        rows.append(dict(time_left=lab, obs=len(g), days=n, brier_pm=((g.pm - g.outcome) ** 2).mean(), brier_opt=((g.opt - g.outcome) ** 2).mean(), diff=m, t=t_))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:,.5f}" if abs(x) < 1 else f"{x:,.1f}"))
    print("\n4. Does the GAP between the two predict anything? gap = Polymarket Yes price - options probability.")
    print("   buy_yes = profit per share of buying Yes at Polymarket's price (happened - pm); a negative number means buying No paid.")
    GB = [-1, -.10, -.05, -.02, -.005, .005, .02, .05, .10, 1]; GL = ["pm 10c+ below", "5-10c below", "2-5c below", "0.5-2c below", "within 0.5c", "0.5-2c above", "2-5c above", "5-10c above", "pm 10c+ above"]
    o3 = o.assign(gap=o.pm - o.opt, buy_yes=o.outcome - o.pm, g=lambda x: pd.cut(x.pm - x.opt, GB, labels=GL))
    rows = []
    for lab, g in o3.groupby("g", observed=True):
        m, t_, n = by_day(g, "buy_yes")
        rows.append(dict(gap=lab, obs=len(g), days=n, pm=g.pm.mean(), opt=g.opt.mean(), happened=g.outcome.mean(), buy_yes=g.buy_yes.mean(), day_avg=m, t=t_))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    print("\n5. One number for section 4: for each 1c that options sit above Polymarket, how many cents did buying Yes earn?")
    print("   0 = Polymarket was right and the gap is noise; 1 = the options were right. Standard error clustered by event-day.")
    rows = []
    for lab, g in (("all", o3), ("Yes priced 2-50c", o3[o3.pm.between(.02, .5)]), ("Yes priced 50-98c", o3[o3.pm.between(.5, .98)]),
                   ("under 6h left", o3[o3.hours < 6]), ("6-24h left", o3[o3.hours.between(6, 24)]), ("over 24h left", o3[o3.hours > 24])):
        if len(g) < 200 or g.event.nunique() < 20: continue
        b, se = slope(g); rows.append(dict(subset=lab, obs=len(g), days=g.event.nunique(), slope=b, se=se, t=b / se if se > 0 else np.nan))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    return o3


def rules(o):
    print("\n######## THE SHADOW RULES AGAINST OPTION-IMPLIED FAIR VALUE (market-hours inside each rule's band and window)")
    print("price = what Polymarket charged for OUR side; opt_fair = what the options say our side is worth; won = share of observations our side won.")
    print("edge_opt = opt_fair - price (positive = cheap against options). realised = won - price, per share, before fees.")
    R = [("carry", "above", None, {"ethereum": (5, 8), "bitcoin": (4, 8)}, (12, 24), True),
         ("sellDn", "hit", "↓", (4, 7), (2, 6), False), ("sellUp", "hit", "↑", (3, 7), (3, 9), False)]
    rows = []
    for code, fam, d, pct, hrs, yes in R:
        for asset in o.asset.unique():
            lo, hi = pct[asset] if isinstance(pct, dict) else pct
            g = o[(o.asset == asset) & (o.fam == fam) & o.pct.between(lo, hi) & o.hours.between(*hrs)]
            if d: g = g[g.direction == d]
            if g.empty: continue
            price = g.pm if yes else 1 - g.pm; fair = g.opt if yes else 1 - g.opt; won = g.outcome if yes else 1 - g.outcome
            g = g.assign(price=price, fair=fair, won=won, edge=fair - price, real=won - price)
            g = g[(g.price <= 0.975) & (g.price >= 0.5)]
            for lab, s in (("all", g), ("options say cheap (edge >= +0.5c)", g[g.edge >= 0.005]), ("options say fair (within 0.5c)", g[g.edge.abs() < 0.005]), ("options say dear (edge <= -0.5c)", g[g.edge <= -0.005])):
                if len(s) < 5: continue
                m, t_, n = by_day(s, "real")
                rows.append(dict(rule=f"{SHORT[asset]} {code}", subset=lab, obs=len(s), days=n, loss_days=int((s.groupby("event").won.min() == 0).sum()), price=s.price.mean(), opt_fair=s.fair.mean(),
                                 won=s.won.mean(), edge_opt=s.edge.mean(), realised=s.real.mean(), day_avg=m, t=t_))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))


allo = []
for asset in [x.strip() for x in a.assets.split(",") if x.strip()]:
    if not os.path.exists(os.path.join(D, f"deribit_{PRE[asset]}.duckdb")): print(f"no deribit_{PRE[asset]}.duckdb — run c21 first"); continue
    o, prof = build(asset)
    n_all = len(o); o = o.dropna(subset=["opt"])
    print(f"=== {SHORT[asset]}: {n_all:,} market-hours with Polymarket fills; option-implied probability available for {len(o):,} ({100 * len(o) / max(n_all, 1):.0f}%) ===")
    pr = prof.reshape(7, 24); print(f"volatility clock: busiest hour of the week moves {pr.max():.1f}x the average hour, quietest {pr.min():.1f}x; "
                                    f"weekend hours average {pr[5:].mean():.2f}x, weekday {pr[:5].mean():.2f}x")
    allo.append(o)
if not allo: raise SystemExit("nothing to report")
O = pd.concat(allo, ignore_index=True)
O.to_pickle(a.out or os.path.join(D, "c22_obs.pkl"))
for asset in O.asset.unique():
    report(O[(O.asset == asset) & (O.fam == "above")], f"{SHORT[asset]} CLOSE LADDER (P(close above strike))")
    h = O[(O.asset == asset) & (O.fam == "hit")]
    if len(h): report(h, f"{SHORT[asset]} TOUCH LADDER (approximate)")
rules(O)
