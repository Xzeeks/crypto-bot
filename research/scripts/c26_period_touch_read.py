#!/usr/bin/env python3
"""c26_period_touch_read.py — are Polymarket's WEEKLY and MONTHLY touch ladders priced right?

    python research/scripts/c26_period_touch_read.py [--data-dir research/data]

Needs <btc|eth>_hit_<weekly|monthly>.duckdb (c25), census_<a>.duckdb (1-minute candles since 2020) and deribit_<a>.duckdb
(c21: the hourly DVOL table, Deribit's 30-day implied volatility index, since 2021).

Three views of the same barrier at the same moment:
  pm     Polymarket's Yes price (size-weighted taker fills, one observation per barrier per 6 hours)
  rv     touch probability from the reflection formula with the TRAILING 30-day realised volatility (known at the time)
  dvol   the same formula with Deribit's 30-day implied volatility index at that hour
and what happened (touched or not, from the resolved market).

Part 1 checks the formula itself on history BEFORE Polymarket's sample: every day from April 2021 to August 2025, barriers placed
where the formula says 2%..85%, for 1 to 30 days ahead — did they get touched that often? That is the yardstick's own bias.
Part 2 puts the three views side by side on Polymarket's markets (September 2025 onward). Days/weeks within one event move
together, so t-values are computed across EVENTS (one week or one month each), not observations.
"""
import argparse, os, sys
from datetime import datetime, timezone
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optlib import N
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--min-event-volume", type=float, default=300000)
ap.add_argument("--bucket-hours", type=int, default=6)
a = ap.parse_args()
D = a.data_dir; YEAR = 365.0 * 86400
PRE = {"ethereum": "eth", "bitcoin": "btc"}; SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}
def fmt(x): return f"{x:,.3f}" if abs(x) < 10 else f"{x:,.0f}"


def touch_prob(S, B, w, up):
    """reflection formula for a driftless price; w = variance over the remaining time (sigma^2 * years)."""
    S, B, w = np.asarray(S, float), np.asarray(B, float), np.asarray(w, float)
    b = np.where(up, np.log(B / S), np.log(S / B)); sw = np.sqrt(np.maximum(w, 1e-12))
    p = np.where(up, N((-b - w / 2) / sw) + (S / B) * N((-b + w / 2) / sw), N((-b + w / 2) / sw) + (S / B) * N((-b - w / 2) / sw))
    return np.where(b <= 0, 1.0, np.clip(p, 0.0, 1.0))


def load_prices(asset):
    """hourly high/low/close since 2020 (census candles, topped up from the newest ladder file), trailing 30d realised vol, hourly DVOL."""
    parts = []
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_hit_weekly.duckdb", f"{PRE[asset]}_hit_monthly.duckdb"):
        p = os.path.join(D, n)
        if os.path.exists(p):
            c = duckdb.connect(p, read_only=True)
            parts.append(c.execute("SELECT open_ts // 3600 AS h, MAX(high) AS high, MIN(low) AS low, ARG_MAX(close, open_ts) AS close, COUNT(*) AS n FROM klines GROUP BY 1").df()); c.close()
    k = pd.concat(parts).sort_values(["h", "n"]).drop_duplicates("h", keep="last").set_index("h").sort_index()
    k = k.reindex(range(int(k.index[0]), int(k.index[-1]) + 1)); k["close"] = k.close.ffill(); k["high"] = k.high.fillna(k.close); k["low"] = k.low.fillna(k.close)
    d = k.close[k.index % 24 == 0]                                            # daily closes at 00:00 UTC
    rv = (np.log(d).diff().rolling(30).std() * np.sqrt(365)).shift(1)         # known at the start of the day
    k["rv"] = rv.reindex(k.index).ffill()
    dv = None; p = os.path.join(D, f"deribit_{PRE[asset]}.duckdb")
    if os.path.exists(p):
        c = duckdb.connect(p, read_only=True)
        try: dv = c.execute("SELECT ts // 3600 AS h, close / 100.0 AS dvol FROM dvol").df().drop_duplicates("h").set_index("h").dvol
        except Exception: dv = None
        c.close()
    k["dvol"] = dv.reindex(k.index).ffill(limit=6).shift(1) if dv is not None else np.nan      # the last full hour's value
    return k


def history_check(asset, k):
    """Part 1: is the formula unbiased? Barriers placed at the formula's own 2%..85% levels, 2021-04 .. 2025-08."""
    h0 = int(datetime(2021, 4, 1, tzinfo=timezone.utc).timestamp() // 3600); h1 = int(datetime(2025, 9, 1, tzinfo=timezone.utc).timestamp() // 3600)
    hi, lo, cl = k.high.values, k.low.values, k.close.values; base = int(k.index[0])
    targets = np.array([0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85]); rows = []
    grid = np.linspace(0.0005, 1.5, 3000)                                    # log-distance grid for inverting the formula
    for H in (1, 3, 7, 14, 30):
        for h in range(h0 + 5, h1 - H * 24, 24):                             # one start a day, 05:00 UTC
            i = h - base; S = cl[i - 1]
            mx, mn = hi[i:i + H * 24].max(), lo[i:i + H * 24].min()
            for src in ("rv", "dvol"):
                sig = k[src].values[i]
                if not sig == sig or sig <= 0: continue
                w = sig * sig * H / 365.0
                for up in (True, False):
                    B = S * np.exp(grid) if up else S * np.exp(-grid)
                    p = touch_prob(S, B, w, up)
                    lvl = np.interp(targets, p[::-1], grid[::-1])            # distance at which the formula says each target probability
                    Bt = S * np.exp(lvl) if up else S * np.exp(-lvl)
                    hit = (mx >= Bt) if up else (mn <= Bt)
                    for t_, b_ in zip(targets, hit): rows.append((H, src, "↑" if up else "↓", t_, bool(b_), datetime.fromtimestamp(h * 3600, timezone.utc).year))
    r = pd.DataFrame(rows, columns=["days", "src", "dir", "model", "touched", "year"])
    print(f"\n=== PART 1 — {SHORT[asset]}: the yardstick on history (daily starts, 2021-04 .. 2025-08). Cells = share of barriers actually touched ===")
    for src in ("rv", "dvol"):
        t = r[r.src == src].pivot_table(index="model", columns="days", values="touched", aggfunc="mean")
        print(f"\nformula with {'trailing 30-day realised vol' if src == 'rv' else 'Deribit DVOL (30-day implied)'} — rows: what the formula said; columns: days ahead")
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    t = r.groupby(["src", "dir"]).apply(lambda g: pd.Series(dict(formula=g.model.mean(), touched=g.touched.mean())), include_groups=False)
    print("\nall horizons together, by direction (formula average vs share touched):"); print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    t = r[r.days.isin([7, 30])].groupby(["src", "year"]).apply(lambda g: pd.Series(dict(formula=g.model.mean(), touched=g.touched.mean())), include_groups=False).unstack(0)
    print("\n7- and 30-day barriers by year (formula average vs share touched):"); print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    # calibration map: formula probability -> realised frequency, for 7-30 day horizons (used in part 2 as 'dvol_cal')
    m = r[(r.src == "dvol") & (r.days >= 7)].groupby("model").touched.mean()
    return m.index.values, m.values


def observations(asset, period, k):
    p = os.path.join(D, f"{PRE[asset]}_hit_{period}.duckdb")
    if not os.path.exists(p): return None
    c = duckdb.connect(p, read_only=True)
    f = c.execute(f"""SELECT m.event_slug, m.direction, m.strike, m.window_start, m.window_end, m.outcome, e.volume AS ev_volume,
                             f.ts // {a.bucket_hours * 3600} AS b, SUM(f.size) AS shares,
                             SUM(f.size * CASE WHEN f.token = m.yes_token THEN f.price ELSE 1 - f.price END) / SUM(f.size) AS pm,
                             SUM(f.size * f.ts) / SUM(f.size) AS t
                      FROM fills f JOIN markets m USING (condition_id) JOIN events e ON e.slug = m.event_slug
                      WHERE m.outcome IS NOT NULL AND f.price > 0 AND f.price < 1 AND f.size > 0 AND f.ts >= m.window_start AND f.ts < m.window_end - 7200
                      GROUP BY ALL""").df(); c.close()
    n_thin = f[f.ev_volume < a.min_event_volume].event_slug.nunique(); f = f[f.ev_volume >= a.min_event_volume].copy()
    h = (f.t // 3600).astype(int)
    f["spot"] = k.close.reindex(h - 1).values; f["rv"] = k.rv.reindex(h).values; f["dvol"] = k.dvol.reindex(h).values
    f = f.dropna(subset=["spot", "rv"])
    up = (f.direction == "↑").values; tau = (f.window_end - f.t) / YEAR
    f["days"] = (f.window_end - f.t) / 86400
    f["pct"] = np.where(up, f.strike / f.spot - 1, 1 - f.strike / f.spot) * 100
    f = f[f.pct > 0].copy(); up = (f.direction == "↑").values; tau = (f.window_end - f.t) / YEAR
    f["p_rv"] = touch_prob(f.spot, f.strike, f.rv ** 2 * tau, up); f["p_dvol"] = np.where(f.dvol.notna(), touch_prob(f.spot, f.strike, f.dvol ** 2 * tau, up), np.nan)
    f["asset"] = SHORT[asset]; f["period"] = period
    return f, n_thin


def by_event(o, col):
    d = o.groupby("event_slug")[col].mean(); n = len(d)
    return d.mean(), (d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 2 and d.std(ddof=1) > 0 else np.nan), n


def slope(g, col):
    g = g.dropna(subset=[col]); x = (g[col] - g.pm).values; y = (g.outcome - g.pm).values
    X = np.column_stack([np.ones(len(x)), x]); XtX = np.linalg.inv(X.T @ X); beta = XtX @ X.T @ y; e = y - X @ beta
    meat = np.zeros((2, 2))
    for _, idx in g.groupby("event_slug").indices.items():
        v = X[idx].T @ e[idx]; meat += np.outer(v, v)
    cov = XtX @ meat @ XtX
    return float(beta[1]), float(np.sqrt(cov[1, 1])), len(g), g.event_slug.nunique()


def report(o, title, n_thin):
    print(f"\n######## {title}: {len(o):,} observations, {o.event_slug.nunique()} events ({n_thin} thin events left out), {int(o.outcome.mean() * 100)}% of observations ended in a touch")
    PB = [0, .02, .05, .1, .2, .35, .5, .65, .8, .9, .95, .98, 1]; PL = ["0-2c", "2-5c", "5-10c", "10-20c", "20-35c", "35-50c", "50-65c", "65-80c", "80-90c", "90-95c", "95-98c", "98-100c"]
    o = o.assign(bk=pd.cut(o.pm, PB, labels=PL, include_lowest=True), edge_yes=o.outcome - o.pm)
    rows = []
    for lab, g in o.groupby("bk", observed=True):
        m, t, n = by_event(g, "edge_yes")
        rows.append(dict(pm_price=lab, obs=len(g), events=n, pm=g.pm.mean(), rv=g.p_rv.mean(), dvol=g.p_dvol.mean(), dvol_cal=g.p_cal.mean(), happened=g.outcome.mean(),
                         happened_minus_pm=g.edge_yes.mean(), event_avg=m, t=t))
    print("1. By Polymarket's Yes price. happened_minus_pm > 0: Yes was too cheap (buying touch paid); < 0: Yes too dear (selling the barrier paid).")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    rows = []
    for d_ in ("↑", "↓"):
        for lab, lo, hi in (("Yes 2-20c", .02, .2), ("Yes 20-65c", .2, .65), ("Yes 65-98c", .65, .98)):
            g = o[(o.direction == d_) & o.pm.between(lo, hi)]
            if len(g) < 30: continue
            m, t, n = by_event(g, "edge_yes"); rows.append(dict(direction=d_, band=lab, obs=len(g), events=n, pm=g.pm.mean(), dvol_cal=g.p_cal.mean(), happened=g.outcome.mean(), event_avg=m, t=t))
    print("\n2. By direction (the sample is one long fall in price, so ↓ barriers were touched more than anyone priced and ↑ less):")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    br = {c: ((o[c] - o.outcome) ** 2).mean() for c in ("pm", "p_rv", "p_dvol", "p_cal")}
    print(f"\n3. Forecast error (Brier, lower is better): Polymarket {br['pm']:.4f}   realised-vol formula {br['p_rv']:.4f}   DVOL formula {br['p_dvol']:.4f}   DVOL, bias-corrected {br['p_cal']:.4f}")
    rows = []
    for lab, col in (("realised-vol formula", "p_rv"), ("DVOL formula", "p_dvol"), ("DVOL, bias-corrected from part 1", "p_cal")):
        for sub, g in (("all", o), ("Yes 2-50c", o[o.pm.between(.02, .5)]), ("↑ only", o[o.direction == "↑"]), ("↓ only", o[o.direction == "↓"])):
            if len(g) < 100 or g.event_slug.nunique() < 8: continue
            b, se, n, ne = slope(g, col); rows.append(dict(model=lab, subset=sub, obs=n, events=ne, slope=b, se=se, t=b / se if se > 0 else np.nan))
    print("\n4. For each 1c the model sits above Polymarket, how many cents did buying Yes earn? (0 = Polymarket right, 1 = model right; s.e. clustered by event)")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))
    GB = [-1, -.10, -.04, -.015, .015, .04, .10, 1]; GL = ["pm 10c+ below", "4-10c below", "1.5-4c below", "within 1.5c", "1.5-4c above", "4-10c above", "pm 10c+ above"]
    o2 = o.dropna(subset=["p_cal"]); o2 = o2.assign(g=pd.cut(o2.pm - o2.p_cal, GB, labels=GL)); rows = []
    for lab, g in o2.groupby("g", observed=True):
        m, t, n = by_event(g, "edge_yes"); rows.append(dict(gap_vs_dvol_cal=lab, obs=len(g), events=n, pm=g.pm.mean(), model=g.p_cal.mean(), happened=g.outcome.mean(), buy_yes=g.edge_yes.mean(), event_avg=m, t=t))
    print("\n5. Polymarket against the bias-corrected DVOL formula, by size of gap. buy_yes = happened - pm per share.")
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))


cal = {}; K = {}
for asset in ("bitcoin", "ethereum"):
    if not os.path.exists(os.path.join(D, f"census_{PRE[asset]}.duckdb")): print(f"missing census_{PRE[asset]}.duckdb"); continue
    K[asset] = load_prices(asset); cal[asset] = history_check(asset, K[asset])
for asset in K:
    for period in ("weekly", "monthly"):
        r = observations(asset, period, K[asset])
        if r is None: continue
        o, n_thin = r
        o["p_cal"] = np.where(o.p_dvol.notna(), np.interp(o.p_dvol.fillna(0), np.concatenate([[0], cal[asset][0], [1]]), np.concatenate([[0], cal[asset][1], [1]])), np.nan)
        o.to_pickle(os.path.join(D, f"c26_{PRE[asset]}_{period}.pkl"))
        report(o, f"PART 2 — {SHORT[asset]} {period.upper()} touch ladder", n_thin)
