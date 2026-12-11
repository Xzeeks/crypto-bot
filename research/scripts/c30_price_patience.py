#!/usr/bin/env python3
"""c30_price_patience.py — does waiting for a better price beat v1's "buy at the first snapshot at 97.5c or less"?

    python research/scripts/c30_price_patience.py research/data/books.sqlite [--data-dir research/data] [--cap 250] > research/data/c30_price_patience.txt

Same universe as filter v1's two touch-selling rules on the logged books (sell upside: reach levels 3-7% above, 3-9h left; sell
downside: dip levels 4-7% below, 2-6h left; v1's 24h-move condition; never a touched level; taker; one entry per level per day;
--cap dollars per rule per asset per event-day). Only the ENTRY CONDITION changes:
  A  v1 as it is                first snapshot with No at 0.975 or less                         (must reproduce c11 section 7)
  B  lower price limit          first snapshot with No at L or less, L = 0.97 ... 0.90
  C  price against risk         first snapshot where No <= 1 - k x predicted loss (the frozen sizing model, research/c18_model.json),
                                buying only book levels that still meet it; no fixed limit. k = 1.25 ... 3. (k = 1.75 is the sized
                                book's entry test, here with flat stakes so that only the entry differs.)
  D  hindsight ceiling          for the levels v1 entered, the cheapest moment in the window that still passed v1. Not a strategy:
                                it needs the future. It bounds what any price-timing rule could add.
For every trade: price paid, what that price affords (1 - price), the model's predicted loss AT THE MOMENT OF ENTRY, and the
margin between them. A cheaper price is only better if the margin grew: a level usually gets cheaper because it got riskier.
A study only (26 days, one crash); it changes no strategy.
"""
import argparse, json, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=250)
ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--model", default="research/c18_model.json")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); EPS = 1e-9; PRE = {"ethereum": "eth", "bitcoin": "btc"}; SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}
MODEL = json.load(open(a.model)); P = lambda n: os.path.join(a.data_dir, n)
CELLS = [dict(code="sellDn", hours=(2, 6), pct=(4, 7), dirs="↓"), dict(code="sellUp", hours=(3, 9), pct=(3, 7), dirs="↑")]
def wend(ed):
    d = datetime.fromisoformat(ed); return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())
def predict(code, asset, z, r24, above, sigd, rngz):
    m = MODEL["rules"][code]; v = {"const": 1.0, "log z": np.log(z), "24h fall": min(r24, 0) / sigd, "24h rise": max(r24, 0) / sigd, "above 30d avg": 1.0 if above else 0.0, "bitcoin": 1.0 if asset == "bitcoin" else 0.0, "range so far": rngz}
    return 1 / (1 + np.exp(-sum(c_ * v[f_] for f_, c_ in zip(m["features"], m["coef"]))))
def walk(bids_json, limit, rem):
    cost = shares = 0.0
    for p, z in sorted(json.loads(bids_json), reverse=True):
        px = 1 - p
        if not (px <= limit + EPS and p < 1): continue
        if rem <= EPS: break
        take = min(px * z, rem); cost += take; shares += take / px; rem -= take
    return cost, shares

con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True); ROWS = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kk = k.set_index("open_ts").close
    f0 = datetime.fromtimestamp(kk.index[0], NY).date() + timedelta(days=1); f1 = datetime.fromtimestamp(kk.index[-1], NY).date()
    dl = [f0 + timedelta(days=i) for i in range((f1 - f0).days + 1)]
    dc = pd.Series({d: kk.get(int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp()), np.nan) for d in dl}).ffill(); ma = dc.rolling(30).mean(); rvs = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    out = {(str(ed)[:10], d_, float(k_)): int(o) for ed, d_, k_, o in dd.execute("SELECT event_date, direction, strike, outcome FROM markets WHERE outcome IS NOT NULL").fetchall()}
    mk = dd.execute("SELECT CAST(event_date AS VARCHAR), direction, strike, window_start, window_end FROM markets").fetchall(); dd.close()
    b = pd.read_sql("SELECT ts, event_date, direction, strike, spot, best_bid, bids_json FROM books WHERE family='hit' AND asset=? AND spot IS NOT NULL", con, params=(asset,))
    kr = k[k.open_ts >= int(b.ts.min()) - 2 * 86400]; kts, khi, klo = kr.open_ts.values, kr.high.values, kr.low.values
    day = pd.to_datetime(kr.open_ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; g = kr.groupby(day.values)
    RNG = dict(zip(kr.open_ts.values, ((g.high.cummax() - g.low.cummin()) / g.close.transform("first") * 100).values))
    touch_at = {}
    for ed, d_, k_, ws, we in mk:
        i0, i1 = np.searchsorted(kts, int(ws)), np.searchsorted(kts, int(we))
        if i1 <= i0: continue
        h = (khi[i0:i1] >= float(k_)) if d_ == "↑" else (klo[i0:i1] <= float(k_))
        if h.any(): touch_at[(ed[:10], d_, float(k_))] = int(kts[i0:i1][np.argmax(h)]) + 60
    b = b[b.ts < pd.Series([touch_at.get((e, d_, float(k_)), np.inf) for e, d_, k_ in zip(b.event_date, b.direction, b.strike)], index=b.index)].copy()
    b["hours"] = (b.event_date.map(wend) - b.ts) / 3600
    b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100); b["px"] = 1 - b.best_bid
    for c in CELLS:
        q = b[(b.direction == c["dirs"]) & b.pct.between(*c["pct"]) & b.hours.between(*c["hours"]) & b.px.notna() & (b.px > 0.5) & (b.px < 0.9995)].copy()
        rec = []
        for r in q.itertuples():
            prev = kk.get((int(r.ts) - 86400) // 60 * 60, np.nan); r24 = (r.spot / prev - 1) * 100 if prev == prev else np.nan
            de = datetime.fromtimestamp(int(r.ts), NY).date(); rv = rvs.get(de, np.nan); c_, m_ = dc.get(de, np.nan), ma.get(de, np.nan)
            keep = (r24 == r24) and ((r24 >= -2) if c["code"] == "sellDn" else (-4 <= r24 <= 2))
            ph = z = np.nan
            if keep and rv == rv and rv > 0 and c_ == c_ and m_ == m_:
                sigd = round(float(rv), 1) / np.sqrt(365); z = r.pct / (sigd * np.sqrt(r.hours / 24)); rngz = RNG.get((int(r.ts) // 60) * 60 - 60, np.nan) / sigd
                if z > 0 and rngz == rngz: ph = predict(c["code"], asset, z, round(r24, 2), bool(c_ >= m_), sigd, rngz)
            rec.append((keep, ph, z))
        q["keep"], q["p_hat"], q["z"] = zip(*rec) if rec else ([], [], [])
        q["asset"], q["code"], q["cell"] = asset, c["code"], f"{SHORT[asset]} {c['code']}"
        q["o"] = [out.get((e, d_, float(k_))) for e, d_, k_ in zip(q.event_date, q.direction, q.strike)]
        ROWS.append(q[q.keep])
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True)

def run(name, ok, limit_of, ceiling=False):
    """ok: boolean array over Q (snapshot may be an entry); limit_of(row) -> highest price to pay when walking the book."""
    x = Q[ok]
    if ceiling: x = x.loc[x.groupby(["asset", "code", "event_date", "direction", "strike"]).px.idxmin()].sort_values(["ts", "pct"])
    seen, spent, tr = set(), {}, []
    for r in x.itertuples():
        k_ = (r.asset, r.code, r.event_date, r.direction, r.strike)
        if k_ in seen: continue
        seen.add(k_); ck = (r.asset, r.code, r.event_date)
        cost, shares = walk(r.bids_json, limit_of(r), a.cap - spent.get(ck, 0.0))
        if cost <= 0: continue
        spent[ck] = spent.get(ck, 0.0) + cost; vw = cost / shares; win = None if r.o is None else 1 - r.o
        tr.append(dict(policy=name, cell=r.cell, event=r.event_date, market=f"{r.direction}{r.strike:g}", ts=r.ts, hrs=r.hours, pct=r.pct, z=r.z, vwap=vw, usd=cost, p_hat=r.p_hat, win=win,
                       net=None if win is None else shares * win - cost - shares * a.fee_rate * vw * (1 - vw)))
    return pd.DataFrame(tr)

POL = [("A  v1: first snapshot at 0.975 or less", Q.px <= 0.975 + EPS, lambda r: 0.975, False)]
for L in (0.97, 0.96, 0.95, 0.94, 0.92, 0.90): POL.append((f"B  limit {L:.2f}", Q.px <= L + EPS, (lambda L_: (lambda r: L_))(L), False))
for kf in (1.25, 1.75, 2.5, 3.0): POL.append((f"C  price <= 1 - {kf:g} x predicted loss", (Q.px < 1 - kf * Q.p_hat) & Q.p_hat.notna(), (lambda k_: (lambda r: 1 - k_ * r.p_hat - EPS))(kf), False))
POL.append(("C' as C with k = 1.75, and never above 0.975", (Q.px < 1 - 1.75 * Q.p_hat) & Q.p_hat.notna() & (Q.px <= 0.975 + EPS), lambda r: min(0.975, 1 - 1.75 * r.p_hat - EPS), False))
POL.append(("D  hindsight ceiling: cheapest v1-passing moment", Q.px <= 0.975 + EPS, lambda r: 0.975, True))
T = {n: run(n, ok.values, lim, ce) for n, ok, lim, ce in POL}; A = T[POL[0][0]]
print(f"##### price-patience study: {Q.event_date.nunique()} event-days ({Q.event_date.min()} .. {Q.event_date.max()}), {len(Q):,} snapshots inside the two rules' bands that pass v1's 24h-move condition; cap ${a.cap:g} per rule per asset per day; taker fee {a.fee_rate}")
print("staked/net: resolved trades only. price = $-weighted average paid. affords % = 1 - price. predicted loss % = the sizing model's loss chance at the moment of entry, $-weighted.")
print("margin = affords - predicted loss. expected $ = staked x expected return at the predicted loss rate (after fees): what the trades are worth before luck.")
print("same levels as v1 = how many of the policy's trades are levels v1 also traded; later than v1 = median minutes its entry came after v1's on those levels.")
rows = []
for n, x in T.items():
    if x.empty: rows.append({"policy": n, "trades": 0}); continue
    r = x.dropna(subset=["net"]); w = r.usd; m = r.merge(A[["cell", "event", "market", "ts", "vwap"]], on=["cell", "event", "market"], suffixes=("", "_a"))
    ev = (r.usd * ((1 - r.p_hat) / r.vwap - 1 - a.fee_rate * (1 - r.vwap))).sum()
    rows.append({"policy": n, "trades": len(r), "losses": int((r.win == 0).sum()), "staked $": round(w.sum()), "net $": round(r.net.sum(), 2), "net/$ %": round(r.net.sum() / w.sum() * 100, 2), "price": round(np.average(r.vwap, weights=w), 4),
                 "affords %": round((1 - np.average(r.vwap, weights=w)) * 100, 2), "predicted loss %": round(np.average(r.p_hat.fillna(r.p_hat.mean()), weights=w) * 100, 2),
                 "margin pts": round((1 - np.average(r.vwap, weights=w) - np.average(r.p_hat.fillna(r.p_hat.mean()), weights=w)) * 100, 2), "expected $": round(ev, 2), "expected/$ %": round(ev / w.sum() * 100, 2),
                 "median hrs left": round(r.hrs.median(), 2), "median moves away": round(r.z.median(), 2), "same levels as v1": len(m), "later than v1 (min)": round(((m.ts - m.ts_a) / 60).median()) if len(m) else np.nan,
                 "price vs v1 on those (c)": round(((m.vwap - m.vwap_a) * 100).mean(), 2) if len(m) else np.nan, "days traded": r.event.nunique()})
print(); print(pd.DataFrame(rows).set_index("policy").T.to_string())
c = pd.read_pickle(P("c11_trades.pkl")) if os.path.exists(P("c11_trades.pkl")) else None
if c is not None:
    c = c[(c.strategy == "v1") & c.code.isin(["sellDn", "sellUp"])]
    print(f"\ncheck: policy A has {len(A)} trades, ${A.usd.sum():,.2f} staked; the shadow review's v1 (c11_trades.pkl) has {len(c)} trades, ${c.usd.sum():,.2f} -> " + ("MATCH" if len(A) == len(c) and abs(A.usd.sum() - c.usd.sum()) < 0.01 else "DIFFERENT (was the review run with the same cap?)"))
print("\nwhere the cheapest moment came, for the levels v1 entered (D against A):")
D = T[POL[-1][0]].merge(A, on=["cell", "event", "market"], suffixes=("_d", "_a"))
D["gain_c"] = (D.vwap_a - D.vwap_d) * 100; D["wait_h"] = (D.ts_d - D.ts_a) / 3600; D["dm"] = (1 - D.vwap_d - D.p_hat_d) * 100 - (1 - D.vwap_a - D.p_hat_a) * 100
print(f"   levels {len(D)}; the cheapest moment was v1's own entry on {int((D.wait_h.abs() < 0.02).sum())}; on the rest it came a median {D[D.wait_h.abs() >= 0.02].wait_h.median():.1f}h later and was {D[D.wait_h.abs() >= 0.02].gain_c.median():.1f}c cheaper;")
print(f"   but the model's margin (affords - predicted loss) at that cheaper moment was {D[D.wait_h.abs() >= 0.02].dm.median():+.2f} pts against v1's entry (median), and better on {int((D.dm > 0.05).sum())} of {len(D)} levels")
print("\nby rule (policy A, B 0.95, C k=1.75, D):")
for n in (POL[0][0], "B  limit 0.95", "C  price <= 1 - 1.75 x predicted loss", POL[-1][0]):
    r = T[n].dropna(subset=["net"]); r = r.assign(rule=r.cell.str.split().str[1], asset=r.cell.str.split().str[0])
    g = r.groupby(["rule", "asset"]).agg(trades=("net", "size"), losses=("win", lambda w_: int((w_ == 0).sum())), staked=("usd", "sum"), net=("net", "sum"), price=("vwap", "mean"), p_hat=("p_hat", "mean")).round(4)
    g["net/$ %"] = (g.net / g.staked * 100).round(2); g["staked"] = g.staked.round(0); g["net"] = g.net.round(2); print(f"-- {n} --"); print(g.to_string())
