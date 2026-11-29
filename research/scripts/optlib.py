#!/usr/bin/env python3
"""optlib.py — option-implied odds from Deribit trades (shared by c22_options_vs_ladder.py and c23_options_shadow.py).

  load_smiles(data_dir, asset)   per hour and expiry, the median implied volatility by strike of out-of-the-money Deribit trades in the
                                 hours BEFORE that hour (two hours; six as a fallback) — nothing from the hour itself, so no look-ahead
  vol_clock(data_dir, asset, ..) "volatility time": hours weighted by how much the price moves in that hour of the week
  total_var(...)                 total variance from now to a settlement time at given strikes, interpolated between Deribit expiries
  p_above(...)                   P(close > K), smile skew included        p_touch(...)   P(barrier touched), reflection formula (approximate)
  load_quote_smiles(...)         the same smiles from the droplet's logged quotes (deribit.sqlite), keyed by logger tick; quote_key() picks the tick
"""
import os
from datetime import datetime, timezone
from math import erf, sqrt
import duckdb, numpy as np, pandas as pd
PRE = {"ethereum": "eth", "bitcoin": "btc"}; YEAR = 365.0 * 86400
_erf = np.vectorize(erf)
def N(x): return 0.5 * (1 + _erf(np.asarray(x, float) / sqrt(2)))


# ---------- volatility time: weight of each hour of the week ----------
def vol_clock(D, asset, t_lo, t_hi):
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
def load_smiles(D, asset):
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


# ---------- live quotes from the droplet logger (logger/deribit_logger.py -> deribit.sqlite) ----------
def load_quote_smiles(D, asset):
    """Smiles from the logged Deribit quotes: per logger tick and expiry, Deribit's mark implied volatility by strike.
    -> (near, exps, ticks) with the same shapes total_var() takes, keyed by the tick's unix time instead of an hour; None if no file."""
    import sqlite3
    p = os.path.join(D, "deribit.sqlite")
    if not os.path.exists(p): return None
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    q = pd.read_sql("SELECT ts, expiry_ts, strike, AVG(mark_iv) AS iv FROM options WHERE asset = ? AND mark_iv > 5 AND mark_iv < 400 GROUP BY 1, 2, 3 ORDER BY 1, 2, 3",
                    con, params=({"ethereum": "ETH", "bitcoin": "BTC"}[asset],)); con.close()
    if q.empty: return None
    near, exps = {}, {}
    for (ts, exp), s in q.groupby(["ts", "expiry_ts"]):
        if exp > ts and len(s) >= 3:
            near[(int(ts), int(exp))] = (s.strike.values, s.iv.values / 100.0); exps.setdefault(int(ts), []).append(int(exp))
    return near, {u: sorted(v) for u, v in exps.items()}, np.array(sorted(exps))


def quote_key(ticks, t, max_age=900):
    """Latest logger tick at or before each time in t (array), or -1 where the newest one is older than max_age seconds."""
    t = np.asarray(t); i = np.searchsorted(ticks, t, "right") - 1
    k = np.where(i >= 0, ticks[np.maximum(i, 0)], -1)
    return np.where((k >= 0) & (t - k <= max_age), k, -1).astype(np.int64)
