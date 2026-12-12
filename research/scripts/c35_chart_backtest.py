#!/usr/bin/env python3
"""c35_chart_backtest.py — the shadow rules replayed on Polymarket's chart prices, which reach back before the logger started.

    python research/scripts/c35_chart_backtest.py [--data-dir research/data] [--cap 50] > research/data/c35_chart_backtest.txt

Prices: <data-dir>/price_history.duckdb (c34_price_history_pull.py): the Yes midpoint per market, 30-minute points from about
2026-09-12, 5-minute from 2026-10-10, 1-minute for the last days. No order-book depth, so:
  * the price a taker pays is taken as the chart price plus the typical gap measured against the logged books (c34 report):
    touch-ladder No +0.5c under 90c, +1.0c at 90-95c, +0.7c at 95-97.5c, +0.55c at 97.5-99c, +0.15c above; close-ladder Yes
    +0.45c / +0.5c / +0.35c / +0.25c / +0.1c for the same bands;
  * every trade is taken as filled in full for --cap dollars (the first level to qualify uses the rule's cap for that asset and
    day, which is what happens on ~94% of days in the logged books).
Rules are the review's: carry / sell downside / sell upside bands and windows, filter v1's conditions, v2 and v3 as defined in
c11, the live rule (v1 without sell-upside on Fed days), the price-against-risk entry test (frozen model research/c18_model.json,
flat stakes) and the late-window candidate. Outcomes are Polymarket's recorded ones.
Two periods are shown apart: BEFORE THE LOGGER (new evidence, but every rule was fixed after these days were seen in the 7-year
candle studies only — none of them was tuned on these prices) and THE LOGGER PERIOD (already known from the review; here it
checks the method: the chart replay of v1 should land near the review's own v1).
"""
import argparse, json, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01)
ap.add_argument("--model", default="research/c18_model.json"); ap.add_argument("--logger-start", default="2026-11-15")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
MODEL = json.load(open(a.model)); FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"])
CELLS = {"carry": dict(fam="above", hours=(12, 24), pct={"ethereum": (5, 8), "bitcoin": (4, 8)}), "sellDn": dict(fam="hit", hours=(2, 6), pct=(4, 7), d="↓"), "sellUp": dict(fam="hit", hours=(3, 9), pct=(3, 7), d="↑")}
H3 = {"carry": 24, "sellDn": 6, "sellUp": 9}; Z3 = {"carry": 2.5, "sellDn": 3.5, "sellUp": 2.5}; DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
def gap(px, fam):
    """Typical cents a taker pays above the chart price for our side, by price band."""
    e = [0.90, 0.95, 0.975, 0.99]; g = [0.005, 0.010, 0.007, 0.0055, 0.0015] if fam == "hit" else [0.0045, 0.005, 0.0035, 0.0025, 0.001]
    return np.array(g)[np.searchsorted(e, px)]
wend = lambda ed: int((datetime.fromisoformat(ed).replace(tzinfo=NY) + timedelta(days=1)).timestamp())
pc = duckdb.connect(P("price_history.duckdb"), read_only=True); ROWS = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines WHERE open_ts >= 1780000000").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(m):
        i = np.searchsorted(kts, m); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == m), kcl[i2], np.nan)
    day = pd.to_datetime(k.open_ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; g = k.groupby(day.values)
    rng = ((g.high.cummax() - g.low.cummin()) / g.close.transform("first") * 100).values
    d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    dc = pd.Series(close_at(np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl])), index=dl).ffill(); ma = dc.rolling(30).mean(); rvs = (np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100).round(1)
    for fam in ("hit", "above"):
        dd = duckdb.connect(P(f"{pre}_{fam}.duckdb"), read_only=True)
        if fam == "hit": m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets").df()
        else: m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, '' AS direction, strike, outcome, resolve_ts - 36*3600 AS ws, resolve_ts AS we FROM markets").df()
        dd.close(); m["event_date"] = m.event_date.str[:10]
        x = pc.execute("SELECT condition_id, ts, p, res FROM px WHERE family = ? AND asset = ? AND res BETWEEN 1 AND 1800", [fam, asset]).df().merge(m, on="condition_id")
        if x.empty: continue
        x["spot"] = close_at((x.ts.values // 60) * 60 - 60); x = x[x.spot.notna() & x.outcome.notna()].copy()
        if fam == "hit":
            ta = {}
            for r in m.itertuples():
                i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we))
                if i1 > i0:
                    h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
                    if h.any(): ta[r.condition_id] = int(kts[i0:i1][np.argmax(h)]) + 60
            x = x[x.ts < x.condition_id.map(ta).fillna(np.inf)].copy()
            x["hours"] = (x.we - x.ts) / 3600; x["pct"] = np.where(x.direction == "↑", (x.strike - x.spot) / x.spot * 100, (x.spot - x.strike) / x.spot * 100)
            x["px"] = (1 - x.p) + gap((1 - x.p).values, "hit"); x["win"] = 1 - x.outcome
        else:
            x["hours"] = (x.we - x.ts) / 3600; x["pct"] = (x.spot - x.strike) / x.strike * 100; x["px"] = x.p + gap(x.p.values, "above"); x["win"] = x.outcome
        x = x[(x.hours > 0) & (x.pct > 0) & (x.px > 0.5) & (x.px < 0.9995)].copy()
        x["r24"] = (x.spot / close_at(((x.ts.values - 86400) // 60) * 60) - 1) * 100
        de = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date
        x["rv"] = de.map(rvs).values; x["above"] = (de.map(dc).values >= de.map(ma).values); x["trend_ok"] = de.map(ma).notna().values
        i = np.searchsorted(kts, (x.ts.values // 60) * 60 - 60); x["rngv"] = rng[np.minimum(i, len(kts) - 1)]
        x["asset"], x["family"] = asset, fam; ROWS.append(x[x.r24.notna() & (x.rv > 0) & x.trend_ok])
Q = pd.concat(ROWS, ignore_index=True); Q["sigd"] = Q.rv / np.sqrt(365); Q["z_left"] = Q.pct / (Q.sigd * np.sqrt(Q.hours / 24)); Q["dow"] = [DOW[datetime.fromisoformat(e).weekday()] for e in Q.event_date]
Q["code"] = np.where(Q.family == "above", "carry", np.where(Q.direction == "↓", "sellDn", "sellUp"))
keep = np.where(Q.code == "carry", (Q.r24 >= -2) & Q.above, np.where(Q.code == "sellDn", Q.r24 >= -2, (Q.r24 >= -4) & (Q.r24 <= 2))); Q["v1"] = keep.astype(bool)
lo = np.array([(CELLS[c]["pct"][s] if isinstance(CELLS[c]["pct"], dict) else CELLS[c]["pct"])[0] for c, s in zip(Q.code, Q.asset)]); hi = np.array([(CELLS[c]["pct"][s] if isinstance(CELLS[c]["pct"], dict) else CELLS[c]["pct"])[1] for c, s in zip(Q.code, Q.asset)])
h0 = Q.code.map(lambda c: CELLS[c]["hours"][0]).values; h1 = Q.code.map(lambda c: CELLS[c]["hours"][1]).values
Q["band"] = (Q.pct >= lo) & (Q.pct <= hi) & (Q.hours >= h0) & (Q.hours <= h1)
Q["z3"] = Q.pct / (Q.sigd * np.sqrt(Q.code.map(H3) / 24))
ph = np.full(len(Q), np.nan)
for code, mm in MODEL["rules"].items():
    s = (Q.code == code).values; y = Q[s]
    v = {"const": 1.0, "log z": np.log(y.z_left), "24h fall": np.minimum(y.r24, 0) / y.sigd, "24h rise": np.maximum(y.r24, 0) / y.sigd, "above 30d avg": y.above.astype(float), "bitcoin": (y.asset == "bitcoin").astype(float), "range so far": (0.0 if code == "carry" else y.rngv / y.sigd)}
    ph[s] = 1 / (1 + np.exp(-sum(c_ * v[f_] for f_, c_ in zip(mm["features"], mm["coef"]))))
Q["p_hat"] = ph; Q = Q.sort_values(["ts", "pct"]).reset_index(drop=True)
v2 = np.where(Q.code == "carry", (Q.pct >= 6) & ~Q.dow.isin(["Mon", "Tue"]), np.where(Q.code == "sellDn", (Q.pct >= 5) & (Q.dow != "Sun"), (Q.dow != "Mon") & (Q.pct >= np.where(Q.asset == "ethereum", 4, 3))))
v3 = (Q.z3 >= Q.code.map(Z3)) & ~((Q.code == "sellDn") & (Q.dow == "Sun")) & ~((Q.code == "sellUp") & (Q.dow == "Mon"))
fed = (Q.code == "sellUp") & Q.event_date.isin(FED)
base = Q.band & (Q.px <= 0.975 + 1e-9)
POL = {"no filter": base, "v1": base & Q.v1, "v1, live rule (no sell-upside on Fed days)": base & Q.v1 & ~fed, "v2": base & Q.v1 & v2, "v3": base & Q.v1 & v3,
       "v1 + price must beat 1.75 x predicted loss": Q.band & Q.v1 & (Q.px < 1 - 1.75 * Q.p_hat), "v1 + price must beat 2.5 x predicted loss": Q.band & Q.v1 & (Q.px < 1 - 2.5 * Q.p_hat),
       "late window (last 3h, 3-6 typical moves, No <= 0.99)": (Q.family == "hit") & (Q.hours <= 3) & (Q.px <= 0.99 + 1e-9) & (Q.z_left >= 3) & (Q.z_left <= 6) & np.where(Q.code == "sellDn", Q.r24 >= -2, (Q.r24 >= -4) & (Q.r24 <= 2))}
def run(ok):
    x = Q[ok.values]; x = x.groupby(["asset", "code", "event_date"], as_index=False).first()          # the first level to qualify takes the rule's cap for that asset and day
    x["usd"] = a.cap; x["net"] = a.cap * (np.where(x.win == 1, 1 / x.px - 1, -1.0) - a.fee_rate * (1 - x.px)); return x
T = {n: run(ok) for n, ok in POL.items()}
days = sorted(Q.event_date.unique()); pre_days = [d for d in days if d < a.logger_start]; log_days = [d for d in days if d >= a.logger_start]
print(f"##### chart-price replay: {len(days)} event-days with usable prices ({days[0]} .. {days[-1]}): {len(pre_days)} before the logger ({pre_days[0]} .. {pre_days[-1]}), {len(log_days)} in the logger period; ${a.cap:g} per rule per asset per day; taker fee {a.fee_rate}")
print("Fed decision days in range: " + ", ".join(sorted(d for d in FED if days[0] <= d <= days[-1])))
def table(sel, title):
    rows = []
    for n, x in T.items():
        y = x[x.event_date.isin(sel)]
        if y.empty: rows.append({"book": n, "trades": 0}); continue
        d = y.groupby("event_date").net.sum()
        rows.append({"book": n, "trades": len(y), "losses": int((y.win == 0).sum()), "loss %": round((y.win == 0).mean() * 100, 2), "staked $": round(y.usd.sum()), "net $": round(y.net.sum(), 2), "net/$ %": round(y.net.sum() / y.usd.sum() * 100, 2),
                     "avg price": round(y.px.mean(), 4), "price pays %": round((1 - y.px.mean()) * 100, 2), "days traded": len(d), "losing days": int((d < 0).sum()), "worst day $": round(d.min(), 2), "largest fall from peak $": round((d.cumsum() - d.cumsum().cummax()).min(), 2)})
    print(f"\n================ {title} ================"); print(pd.DataFrame(rows).to_string(index=False))
table(pre_days, f"BEFORE THE LOGGER: {pre_days[0]} .. {pre_days[-1]} ({len(pre_days)} event-days) — new evidence"); table(log_days, f"THE LOGGER PERIOD: {log_days[0]} .. {log_days[-1]} ({len(log_days)} event-days) — method check")
table(days, "BOTH PERIODS")
print("\n================ by rule and asset, BEFORE THE LOGGER ================")
for n in ("no filter", "v1", "v2", "v1 + price must beat 1.75 x predicted loss", "late window (last 3h, 3-6 typical moves, No <= 0.99)"):
    y = T[n][T[n].event_date.isin(pre_days)]
    if y.empty: continue
    g = y.assign(cell=y.asset.map(SH) + " " + y.code).groupby("cell").agg(trades=("net", "size"), losses=("win", lambda w: int((w == 0).sum())), net=("net", "sum"), price=("px", "mean"), median_pct_away=("pct", "median"), median_hours_left=("hours", "median")).round(3)
    g["net/$ %"] = (g.net / (g.trades * a.cap) * 100).round(2); print(f"-- {n} --"); print(g.to_string())
print("\n================ v1 by month (both periods) ================")
y = T["v1"]; g = y.assign(month=y.event_date.str[:7]).groupby("month").agg(trades=("net", "size"), losses=("win", lambda w: int((w == 0).sum())), net=("net", "sum"), price=("px", "mean"), days=("event_date", "nunique")).round(3); g["net/$ %"] = (g.net / (g.trades * a.cap) * 100).round(2); print(g.to_string())
print("\n================ losing trades of v1 before the logger ================")
y = T["v1"]; y = y[y.event_date.isin(pre_days) & (y.win == 0)].assign(entry=lambda d: [datetime.fromtimestamp(t, NY).strftime("%m-%d %H:%M") for t in d.ts])
print(y[["asset", "code", "event_date", "dow", "direction", "strike", "entry", "hours", "pct", "z_left", "r24", "px", "p_hat"]].round(3).to_string(index=False))
print("\n================ sell-upside on Fed decision days (no filter and v1, all periods) ================")
for n in ("no filter", "v1"):
    y = T[n]; y = y[(y.code == "sellUp")]; f = y[y.event_date.isin(FED)]; o = y[~y.event_date.isin(FED)]
    print(f"   {n}: Fed days {len(f)} trades, {int((f.win == 0).sum())} lost, average price {f.px.mean():.4f} (pays {(1 - f.px.mean()) * 100:.1f}%); other days {len(o)} trades, {int((o.win == 0).sum())} lost ({(o.win == 0).mean():.1%}), average price {o.px.mean():.4f} (pays {(1 - o.px.mean()) * 100:.1f}%)")
c = P("c11_trades.pkl")
if os.path.exists(c):
    s = pd.read_pickle(c); s = s[(s.strategy == "v1") & (s.code != "buyT") & s.pnl.notna()]; y = T["v1"][T["v1"].event_date.isin(log_days) & T["v1"].event_date.isin(set(s.event))]
    print(f"\nmethod check on the logger period: the review's v1 (real books, its own cap) took {len(s)} trades on {s.event.nunique()} days, {int((s.win == 0).sum())} lost, average price {np.average(s.vwap, weights=s.usd):.4f}, net/$ {((s.pnl - s.fee).sum() / s.usd.sum()) * 100:.2f}%;")
    print(f"   the chart replay took {len(y)} trades on {y.event_date.nunique()} of those days, {int((y.win == 0).sum())} lost, average price {y.px.mean():.4f}, net/$ {y.net.sum() / y.usd.sum() * 100:.2f}%")
