#!/usr/bin/env python3
"""c36_direction_regimes.py — does the direction of the market change which side of the touch ladder to trade?

    python research/scripts/c36_direction_regimes.py [--data-dir research/data] > research/data/c36_direction.txt

Two questions (2026-12-13):
  1. In volatile times, does buying Yes on a touch level in the direction the market is moving pay?
  2. In a falling market, is selling the upside safer than selling the downside, and could its limits be looser?

PART A uses the 1-minute Binance candles since 2020 (no Polymarket prices): for each New York day and a decision time H hours
before midnight, was a level p% above / below the price touched before midnight? Split by the 24h move and the 7-day move known
at the decision time. This is the long evidence on the odds; it says nothing about what the market charges.
PART B uses Polymarket's own prices (price_history.duckdb, c34; about four months): what the Yes / No actually cost in those
conditions, and what flat-stake trades would have made. Small sample: it holds few volatile days.
Taker price = chart midpoint + the typical half-spread by price band measured in c34. Fee rate 0.01 x shares x p x (1 - p).
"""
import argparse, os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--fee-rate", type=float, default=0.01)
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); P = lambda n: os.path.join(a.data_dir, n); PRE = {"ethereum": "eth", "bitcoin": "btc"}; SH = {"ethereum": "ETH", "bitcoin": "BTC"}
R24B = [-np.inf, -6, -4, -2, 0, 2, 4, 6, np.inf]; R24L = ["<= -6", "-6..-4", "-4..-2", "-2..0", "0..2", "2..4", "4..6", "> 6"]
R7B = [-np.inf, -10, -3, 3, 10, np.inf]; R7L = ["7d <= -10%", "7d -10..-3%", "7d -3..+3%", "7d +3..+10%", "7d > +10%"]
def gap(px):
    e = [0.90, 0.95, 0.975, 0.99]; return np.array([0.005, 0.010, 0.007, 0.0055, 0.0015])[np.searchsorted(e, px)]
K = {}; A = []
for asset, pre in PRE.items():
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); kts, khi, klo, kcl = k.open_ts.values.astype("int64"), k.high.values, k.low.values, k.close.values
    def close_at(m, kts=kts, kcl=kcl):
        m = np.asarray(m, dtype="int64"); i = np.searchsorted(kts, m); i2 = np.minimum(i, len(kts) - 1); return np.where((i < len(kts)) & (kts[i2] == m), kcl[i2], np.nan)
    d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl])
    dc = pd.Series(close_at(mid), index=dl).ffill(); ma = dc.rolling(30).mean(); sig = np.log(dc).diff().rolling(30).std() * 100          # % per day, known at the day's start
    K[asset] = dict(kts=kts, khi=khi, klo=klo, kcl=kcl, close_at=close_at, dc=dc, ma=ma, sig=sig)
    for x, m0 in zip(dl[31:-1], mid[31:-1]):
        end = int((datetime(x.year, x.month, x.day, tzinfo=NY) + timedelta(days=1)).timestamp())
        for H in (18, 12, 9, 6, 3):
            t = end - H * 3600; i0, i1 = np.searchsorted(kts, t), np.searchsorted(kts, end)
            if i1 - i0 < H * 60 * 0.98: continue
            s = close_at([t - 60])[0]; s24 = close_at([t - 86400 - 60])[0]; s7 = close_at([t - 7 * 86400 - 60])[0]
            if not (s > 0 and s24 > 0 and s7 > 0 and sig[x] > 0): continue
            A.append((asset, x, H, s, (s / s24 - 1) * 100, (s / s7 - 1) * 100, bool(dc[x] >= ma[x]), sig[x], (khi[i0:i1].max() / s - 1) * 100, (1 - klo[i0:i1].min() / s) * 100))
A = pd.DataFrame(A, columns=["asset", "day", "H", "spot", "r24", "r7", "above", "sig", "up", "dn"]); A["yr"] = [d.year for d in A.day]
A["b24"] = pd.cut(A.r24, R24B, labels=R24L); A["b7"] = pd.cut(A.r7, R7B, labels=R7L); A["zs"] = A.sig * np.sqrt(A.H / 24)        # one typical move for the time left, %
print(f"##### c36 direction regimes. PART A: Binance 1m candles, {A.day.min()} .. {A.day.max()}, {A.day.nunique()} days x 2 assets")
print("touch % = share of days on which a level that far away was touched before midnight New York. 'up' = level above the price, 'down' = below.\n")

def rates(g, ps=(3, 4, 5)):
    o = {"days": len(g)}
    for p in ps: o[f"up {p}%"] = round((g.up >= p).mean() * 100, 1); o[f"down {p}%"] = round((g.dn >= p).mean() * 100, 1)
    for z in (2.5, 3.5): o[f"up {z}z"] = round((g.up >= z * g.zs).mean() * 100, 1); o[f"down {z}z"] = round((g.dn >= z * g.zs).mean() * 100, 1)
    return pd.Series(o)
for H, why in ((9, "sell-upside opens here"), (6, "sell-downside opens here")):
    g = A[A.H == H]
    print(f"=== A1. {H}h left ({why}): touch % by the 7-day move at the decision time (both assets). 'z' columns = distance in typical moves for the time left ===")
    print(g.groupby("b7", observed=True).apply(rates).to_string()); print()
    print(f"=== A2. {H}h left: touch % by the 24h move at the decision time ===")
    print(g.groupby("b24", observed=True).apply(rates).to_string()); print()
g = A[A.H == 9].copy(); g["trend"] = np.where(g.above, "above 30d avg", "below 30d avg")
print("=== A3. 9h left: 7-day move x 24h move, touch % of a level 3% up | 3% down | days  (v1 sells upside when the 24h move is -4..+2, downside when it is >= -2) ===")
t = g.groupby(["b7", "b24"], observed=True).apply(lambda q: f"{(q.up >= 3).mean() * 100:5.1f} | {(q.dn >= 3).mean() * 100:5.1f} | {len(q):4d}").unstack("b24"); print(t.to_string()); print()
print("=== A4. the same in typical moves (2.5z up | 2.5z down | days): removes the effect of volatile periods simply having bigger moves ===")
t = g.groupby(["b7", "b24"], observed=True).apply(lambda q: f"{(q.up >= 2.5 * q.zs).mean() * 100:5.1f} | {(q.dn >= 2.5 * q.zs).mean() * 100:5.1f} | {len(q):4d}").unstack("b24"); print(t.to_string()); print()
print("=== A5. stability: 9h left, falling market (7-day move <= -3%) and 24h move inside v1's sell-upside range (-4..+2): touch % of 3% up vs 3% down by year ===")
q = g[(g.r7 <= -3) & (g.r24 >= -4) & (g.r24 <= 2)]; print(q.groupby("yr").apply(lambda z: pd.Series({"days": len(z), "up 3%": round((z.up >= 3).mean() * 100, 1), "down 3%": round((z.dn >= 3).mean() * 100, 1), "up 2%": round((z.up >= 2).mean() * 100, 1), "down 4%": round((z.dn >= 4).mean() * 100, 1)})).to_string()); print()
print("=== A6. BUYING YES WITH THE MOVE: touch % of a level 3 / 4 / 5% away in the direction of the 24h move ('with') and against it, by the size of the 24h move ===")
print("The touch % is the break-even price of the Yes: paying less than it is a positive bet on these odds.")
for H in (18, 12, 6):
    g = A[A.H == H].copy(); up = g.r24 > 0; g["with_"] = np.where(up, g.up, g.dn); g["agst"] = np.where(up, g.dn, g.up); g["ab"] = pd.cut(g.r24.abs(), [0, 2, 4, 6, 8, np.inf], labels=["|24h| < 2", "2..4", "4..6", "6..8", "> 8"])
    t = g.groupby("ab", observed=True).apply(lambda q: pd.Series({"days": len(q), **{f"with {p}%": round((q.with_ >= p).mean() * 100, 1) for p in (3, 4, 5)}, **{f"against {p}%": round((q.agst >= p).mean() * 100, 1) for p in (3, 4, 5)}}))
    print(f"-- {H}h left"); print(t.to_string())
    s = g[g.r24.abs() > 4]; dn = s[s.r24 < 0]; upm = s[s.r24 > 0]
    print(f"   |24h| > 4 split by direction, 4% level: after a fall of >4% ({len(dn)} days): further down {(dn.dn >= 4).mean() * 100:.1f}%, bounce up {(dn.up >= 4).mean() * 100:.1f}%;  after a rise of >4% ({len(upm)} days): further up {(upm.up >= 4).mean() * 100:.1f}%, back down {(upm.dn >= 4).mean() * 100:.1f}%")
    print("   by year, |24h| > 4, 4% level with / against: " + "; ".join(f"{y}: {(q.with_ >= 4).mean() * 100:.0f}/{(q.agst >= 4).mean() * 100:.0f} (n={len(q)})" for y, q in g[g.r24.abs() > 4].groupby("yr")))

print("\n=== A7. the two selling rules inside v1's own conditions, by the 7-day move: touch % at the rule's nearest distance and in typical moves ===")
g = A[(A.H == 9) & (A.r24 >= -4) & (A.r24 <= 2)]
print("-- sell upside (9h left, 24h move -4..+2)"); print(g.groupby("b7", observed=True).apply(lambda q: pd.Series({"days": len(q), "up 2%": round((q.up >= 2).mean() * 100, 1), "up 3%": round((q.up >= 3).mean() * 100, 1), "up 4%": round((q.up >= 4).mean() * 100, 1), "up 5%": round((q.up >= 5).mean() * 100, 1), "up 2.5z": round((q.up >= 2.5 * q.zs).mean() * 100, 1), "median 2.5z distance %": round((2.5 * q.zs).median(), 1)})).to_string())
g = A[(A.H == 6) & (A.r24 >= -2)]
print("-- sell downside (6h left, 24h move >= -2)"); print(g.groupby("b7", observed=True).apply(lambda q: pd.Series({"days": len(q), "down 3%": round((q.dn >= 3).mean() * 100, 1), "down 4%": round((q.dn >= 4).mean() * 100, 1), "down 5%": round((q.dn >= 5).mean() * 100, 1), "down 6%": round((q.dn >= 6).mean() * 100, 1), "down 3.5z": round((q.dn >= 3.5 * q.zs).mean() * 100, 1), "median 3.5z distance %": round((3.5 * q.zs).median(), 1)})).to_string())
g = A[(A.H == 9) & (A.r24 < -4) & (A.r24 >= -6)]
print("-- sell upside just outside v1 (9h left, 24h move -6..-4)"); print(g.groupby("b7", observed=True).apply(lambda q: pd.Series({"days": len(q), "up 3%": round((q.up >= 3).mean() * 100, 1), "up 4%": round((q.up >= 4).mean() * 100, 1), "up 5%": round((q.up >= 5).mean() * 100, 1), "up 2.5z": round((q.up >= 2.5 * q.zs).mean() * 100, 1)})).to_string())

# the rules as the 7-year studies define them (c12 tables: every level in the rule's band at its standard entry time, whether v1 keeps the day, whether it lost)
try:
    from scipy.stats import fisher_exact
    R = []
    for asset, pre in PRE.items():
        r = pd.read_pickle(P(f"c12_{pre}_R.pkl")); r = r[r.cell.isin(["sellDn", "sellUp"]) & r.keep.astype(bool)].copy(); r["asset"] = asset; R.append(r)
    R = pd.concat(R, ignore_index=True); R["ev"] = R.ev.astype(int); R["H"] = np.where(R.cell == "sellUp", 9, 6)
    R = R.merge(A[["asset", "day", "H", "r7", "b7", "zs"]].rename(columns={"day": "D"}), on=["asset", "D", "H"], how="inner")
    print("\n=== A8. v1's own trades over seven years, by the 7-day move at entry (c12 tables; no prices). 'days with a loss' counts an asset-day once. p = Fisher exact against all other weeks ===")
    for cell, nm in (("sellUp", "SELL UPSIDE (v1-kept days, levels 3-7% above)"), ("sellDn", "SELL DOWNSIDE (v1-kept days, levels 4-7% below)")):
        x = R[R.cell == cell]; d = x.groupby(["asset", "D"]).agg(loss=("ev", "max"), b7=("b7", "first"), near=("dist", "min")).reset_index(); nearest = x[x.dist == x.groupby(["asset", "D"]).dist.transform("min")]
        rows = []
        for b in R7L:
            q = d[d.b7 == b]; o = d[d.b7 != b]; nq = nearest[nearest.b7 == b]
            if len(q) == 0: continue
            rows.append({"week": b, "asset-days": len(q), "days with a loss": int(q.loss.sum()), "% of days": round(q.loss.mean() * 100, 1), "nearest level lost %": round(nq.ev.mean() * 100, 1), "all levels lost %": round(x[x.b7 == b].ev.mean() * 100, 1),
                         "p vs other weeks": round(fisher_exact([[int(q.loss.sum()), int(len(q) - q.loss.sum())], [int(o.loss.sum()), int(len(o) - o.loss.sum())]])[1], 4)})
        print("-- " + nm); print(pd.DataFrame(rows).to_string(index=False))
        f = d[d.b7.isin(R7L[:2])].copy(); f["yr"] = [z.year for z in f.D]; g2 = d[~d.b7.isin(R7L[:2])].copy(); g2["yr"] = [z.year for z in g2.D]
        print("   by year, % of days with a loss, falling week (7d <= -3%) vs the rest: " + "; ".join(f"{y}: {f[f.yr == y].loss.mean() * 100:.0f} vs {g2[g2.yr == y].loss.mean() * 100:.0f}" for y in sorted(f.yr.unique())))
        d["yr"] = [z.year for z in d.D]; dp = d[d.b7 == R7L[0]]
        print("   deep falling week (7d <= -10%) by year, days with a loss / asset-days: " + "; ".join(f"{y}: {int(q.loss.sum())}/{len(q)}" for y, q in dp.groupby("yr")) + ";  by asset: " + "; ".join(f"{SH[k_]}: {q.loss.mean() * 100:.1f}% of {len(q)}" for k_, q in dp.groupby("asset")))
        r7d = x.groupby(["asset", "D"]).r7.first().reset_index().merge(d[["asset", "D", "loss"]], on=["asset", "D"])
        print("   other cut-offs, % of days with a loss below | above the cut-off: " + "; ".join(f"7d <= {c}%: {r7d[r7d.r7 <= c].loss.mean() * 100:.1f} ({(r7d.r7 <= c).sum()} days) | {r7d[r7d.r7 > c].loss.mean() * 100:.1f}" for c in (-6, -8, -10, -12, -15)))
        for lo in (4, 5, 6):
            y = x[(x.dist >= lo) & x.b7.isin(R7L[:1])]; dd2 = y.groupby(["asset", "D"]).ev.max()
            if len(dd2): print(f"   deep falling week (7d <= -10%), only levels {lo}%+ away: {len(dd2)} asset-days, {dd2.mean() * 100:.1f}% with a loss")
except FileNotFoundError as e:
    print(f"\n(A8 skipped: {e})")

# ------------------------------------------------------------------ PART B: Polymarket's own prices
pc = duckdb.connect(P("price_history.duckdb"), read_only=True); ROWS = []
for asset, pre in PRE.items():
    k = K[asset]; kts, khi, klo, close_at = k["kts"], k["khi"], k["klo"], k["close_at"]
    dd = duckdb.connect(P(f"{pre}_hit.duckdb"), read_only=True)
    m = dd.execute("SELECT condition_id, CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome, window_start AS ws, window_end AS we FROM markets").df(); dd.close(); m["event_date"] = m.event_date.str[:10]
    x = pc.execute("SELECT condition_id, ts, p, res FROM px WHERE family = 'hit' AND asset = ? AND res BETWEEN 1 AND 1800", [asset]).df().merge(m, on="condition_id")
    x["spot"] = close_at((x.ts.values // 60) * 60 - 60); x = x[x.spot.notna() & x.outcome.notna()].copy(); ta = {}
    for r in m.itertuples():
        i0, i1 = np.searchsorted(kts, int(r.ws)), np.searchsorted(kts, int(r.we))
        if i1 > i0:
            h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
            if h.any(): ta[r.condition_id] = int(kts[i0:i1][np.argmax(h)]) + 60
    x = x[x.ts < x.condition_id.map(ta).fillna(np.inf)].copy()
    x["hours"] = (x.we - x.ts) / 3600; x["pct"] = np.where(x.direction == "↑", (x.strike - x.spot) / x.spot * 100, (x.spot - x.strike) / x.spot * 100)
    x["r24"] = (x.spot / close_at(((x.ts.values - 86400) // 60) * 60) - 1) * 100; x["r7"] = (x.spot / close_at(((x.ts.values - 7 * 86400) // 60) * 60) - 1) * 100
    de = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; x["sig"] = de.map(k["sig"]).values; x["asset"] = asset
    ROWS.append(x[(x.hours > 0) & (x.pct > 0) & x.r24.notna() & x.r7.notna() & (x.sig > 0)])
Q = pd.concat(ROWS, ignore_index=True).sort_values(["ts", "pct"]).reset_index(drop=True)
Q["no"] = (1 - Q.p) + gap((1 - Q.p).values); Q["yes"] = Q.p + gap((1 - Q.p).values); Q["z"] = Q.pct / (Q.sig * np.sqrt(Q.hours / 24)); Q["up"] = Q.direction == "↑"
Q["with_"] = np.where(Q.r24 > 0, Q.up, ~Q.up); Q["b24"] = pd.cut(Q.r24, R24B, labels=R24L); Q["b7"] = pd.cut(Q.r7, R7B, labels=R7L)
days = sorted(Q.event_date.unique())
print(f"\n\n##### PART B: Polymarket chart prices, {len(days)} event-days ({days[0]} .. {days[-1]}). Flat stakes; one trade per rule per asset per direction per day (the first level to qualify).")
def sell(ok, u=50.0):
    x = Q[ok.values & (Q.no > 0.5).values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["usd"] = u; x["win"] = 1 - x.outcome
    x["net"] = u * (np.where(x.win == 1, 1 / x.no - 1, -1.0) - a.fee_rate * (1 - x.no)); x["px"] = x.no; return x
def buy(ok, u=10.0):
    x = Q[ok.values & (Q.yes > 0.005).values].groupby(["asset", "direction", "event_date"], as_index=False).first(); x["usd"] = u; x["win"] = x.outcome
    x["net"] = u * (np.where(x.win == 1, 1 / x.yes - 1, -1.0) - a.fee_rate * (1 - x.yes)); x["px"] = x.yes; return x
def line(n, x):
    if x.empty: return {"book": n, "trades": 0}
    d = x.groupby("event_date").net.sum()
    return {"book": n, "trades": len(x), "wins": int((x.win == 1).sum()), "losses": int((x.win == 0).sum()), "avg price": round(x.px.mean(), 4), "staked $": round(x.usd.sum()), "net $": round(x.net.sum(), 2), "net/$ %": round(x.net.sum() / x.usd.sum() * 100, 1), "days": len(d), "worst day $": round(d.min(), 2), "best day $": round(d.max(), 2)}
show = lambda rows, title: (print(f"\n=== {title} ==="), print(pd.DataFrame(rows).to_string(index=False)))
upB = Q.up & (Q.pct >= 3) & (Q.pct <= 7) & (Q.hours >= 3) & (Q.hours <= 9) & (Q.no <= 0.975 + 1e-9); dnB = ~Q.up & (Q.pct >= 4) & (Q.pct <= 7) & (Q.hours >= 2) & (Q.hours <= 6) & (Q.no <= 0.975 + 1e-9)
v1u = (Q.r24 >= -4) & (Q.r24 <= 2); v1d = Q.r24 >= -2
show([line("sell upside, no filter", sell(upB)), line("sell upside, v1 (24h -4..+2)", sell(upB & v1u)), line("sell downside, no filter", sell(dnB)), line("sell downside, v1 (24h >= -2)", sell(dnB & v1d))], "B1. the two selling rules as they stand ($50 a trade)")
for nm, base, v in (("SELL UPSIDE", upB, v1u), ("SELL DOWNSIDE", dnB, v1d)):
    x = sell(base); x["v1"] = np.where((x.r24 >= -4) & (x.r24 <= 2) if nm == "SELL UPSIDE" else (x.r24 >= -2), "v1 takes", "v1 skips")
    t = x.groupby(["b7", "v1"], observed=True).apply(lambda q: pd.Series({"trades": len(q), "losses": int((q.win == 0).sum()), "avg price": round(q.px.mean(), 4), "net $": round(q.net.sum(), 1)}))
    print(f"\n=== B2. {nm}, unfiltered trades by the 7-day move at entry, split by whether v1's 24h condition takes them ==="); print(t.to_string())
    t = x.groupby("b24", observed=True).apply(lambda q: pd.Series({"trades": len(q), "losses": int((q.win == 0).sum()), "avg price": round(q.px.mean(), 4), "net $": round(q.net.sum(), 1)}))
    print(f"-- {nm} by the 24h move at entry"); print(t.to_string())
fall = Q.r7 <= -3
rows = [line("v1 both sides (reference)", pd.concat([sell(upB & v1u), sell(dnB & v1d)])),
        line("A. falling week (7d <= -3%): upside only; otherwise v1 both sides", pd.concat([sell(upB & v1u), sell(dnB & v1d & ~fall)])),
        line("B. as A, and in a falling week the upside may start at 2% away", pd.concat([sell((upB | (Q.up & (Q.pct >= 2) & (Q.pct <= 7) & (Q.hours >= 3) & (Q.hours <= 9) & (Q.no <= 0.975 + 1e-9) & fall)) & v1u), sell(dnB & v1d & ~fall)])),
        line("C. as A, and in a falling week the upside also trades after a 24h fall of -6..-4", pd.concat([sell(upB & (v1u | (fall & (Q.r24 >= -6) & (Q.r24 < -4)))), sell(dnB & v1d & ~fall)])),
        line("D. as A, and downside needs 5% away (not 4%) in any week", pd.concat([sell(upB & v1u), sell(dnB & v1d & ~fall & (Q.pct >= 5))])),
        line("   the downside trades A drops (v1 sell-downside in a falling week)", sell(dnB & v1d & fall)),
        line("   the extra upside trades B adds (2-3% away, falling week)", sell(Q.up & (Q.pct >= 2) & (Q.pct < 3) & (Q.hours >= 3) & (Q.hours <= 9) & (Q.no <= 0.975 + 1e-9) & fall & v1u)),
        line("   the extra upside trades C adds (24h -6..-4, falling week)", sell(upB & fall & (Q.r24 >= -6) & (Q.r24 < -4)))]
show(rows, "B3. tilting the selling by the trend ($50 a trade; 'extra' rows are stand-alone, not deduplicated against v1's trade that day)")
win = lambda h0, h1: (Q.hours >= h0) & (Q.hours <= h1) & (Q.pct >= 3) & (Q.pct <= 5)
rows = []
for h0, h1 in ((12, 18), (6, 12), (2, 6)):
    w = win(h0, h1)
    for cap in (0.13, 0.25):
        rows += [line(f"{h0}-{h1}h left, Yes <= {cap}: any day, either side", buy(w & (Q.yes <= cap))), line(f"    |24h| > 4%: either side", buy(w & (Q.yes <= cap) & (Q.r24.abs() > 4))),
                 line(f"    |24h| > 4%: WITH the move", buy(w & (Q.yes <= cap) & (Q.r24.abs() > 4) & Q.with_)), line(f"    |24h| > 4%: AGAINST the move", buy(w & (Q.yes <= cap) & (Q.r24.abs() > 4) & ~Q.with_)),
                 line(f"    |24h| > 4%, with the move, after a FALL only", buy(w & (Q.yes <= cap) & (Q.r24 < -4) & ~Q.up)), line(f"    |24h| > 4%, with the move, after a RISE only", buy(w & (Q.yes <= cap) & (Q.r24 > 4) & Q.up))]
show(rows, "B4. BUYING YES on a level 3-5% away ($10 a trade)")
x = buy(win(12, 18) & (Q.r24.abs() > 4) & Q.with_ & (Q.yes <= 0.5)); x["wm"] = "with"; y = buy(win(12, 18) & (Q.r24.abs() > 4) & ~Q.with_ & (Q.yes <= 0.5)); y["wm"] = "against"; z = pd.concat([x, y])
print("\n=== B5. what the market charges against the 7-year odds: 12-18h left, 3-5% away, |24h| > 4% (first qualifying level per day, any price up to 0.50) ===")
print(z.groupby("wm").apply(lambda q: pd.Series({"trades": len(q), "avg Yes price paid": round(q.px.mean(), 3), "touched in this sample %": round(q.win.mean() * 100, 1), "avg % away": round(q.pct.mean(), 2), "avg hours left": round(q.hours.mean(), 1)})).to_string())
g = A[(A.H.isin([18, 12])) & (A.r24.abs() > 4)]; upm = g.r24 > 0
print(f"7-year odds for comparison (4% level, |24h| > 4%): 18h left with {(np.where(upm, g.up, g.dn)[g.H == 18] >= 4).mean() * 100:.1f}% / against {(np.where(upm, g.dn, g.up)[g.H == 18] >= 4).mean() * 100:.1f}%;  12h left with {(np.where(upm, g.up, g.dn)[g.H == 12] >= 4).mean() * 100:.1f}% / against {(np.where(upm, g.dn, g.up)[g.H == 12] >= 4).mean() * 100:.1f}%")
w = buy(win(12, 18) & (Q.yes <= 0.25) & (Q.r24.abs() > 4) & Q.with_)
print("\nevery 'with the move' buy (12-18h, Yes <= 0.25):"); print(w[["event_date", "asset", "direction", "strike", "hours", "pct", "r24", "r7", "px", "win", "net"]].round(3).to_string(index=False))
print("\n=== B6. BUYING YES WITH THE WEEK'S TREND instead of the 24h move: 12-18h left, 3-5% away, Yes <= 0.25, $10 a trade, by the 7-day move at entry ===")
for nm, side in (("DOWNSIDE levels (Yes = it falls that far)", ~Q.up), ("UPSIDE levels (Yes = it rises that far)", Q.up)):
    x = buy(win(12, 18) & (Q.yes <= 0.25) & side)
    t = x.groupby("b7", observed=True).apply(lambda q: pd.Series({"trades": len(q), "wins": int(q.win.sum()), "hit % in sample": round(q.win.mean() * 100, 1), "avg Yes price": round(q.px.mean(), 3), "net $": round(q.net.sum(), 1), "distinct winning days": q[q.win == 1].event_date.nunique()}))
    g = A[A.H.isin([18, 12])]; col = "dn" if "DOWN" in nm else "up"
    t["7-year touch % (4% level, 18h | 12h)"] = [f"{(g[(g.b7 == b) & (g.H == 18)][col] >= 4).mean() * 100:.1f} | {(g[(g.b7 == b) & (g.H == 12)][col] >= 4).mean() * 100:.1f}" for b in t.index]
    print("-- " + nm); print(t.to_string())
x = buy(win(12, 18) & (Q.yes <= 0.25) & ~Q.up); x["cheap"] = x.px <= 0.05
print("\n=== B7. WHERE THE DOWNSIDE-YES PROFIT SITS (added after the candidate was put on the logged order books, c11 section 12) ===")
for lab, y in (("before the logger (to 2026-11-14)", x[x.event_date < "2026-11-15"]), ("logger period (from 2026-11-15)", x[x.event_date >= "2026-11-15"]), ("all 91 days", x), ("all 91 days, without Yes bought at 5c or less", x[~x.cheap]), ("only Yes bought at 5c or less", x[x.cheap])):
    print(f"   {lab:46s} trades {len(y):3d}, wins {int(y.win.sum()):2d} ({y.win.mean() * 100:4.1f}%), avg Yes price {y.px.mean():.3f}, net ${y.net.sum():9.2f}, distinct winning days {y[y.win == 1].event_date.nunique()}")
x["month"] = x.event_date.str[:7]; print(x.groupby("month").agg(trades=("net", "size"), wins=("win", "sum"), avg_yes_price=("px", "mean"), net=("net", "sum")).round(3).to_string())
print("The whole profit comes from before the logger, and most of it from six wins bought at 2-4c in October and early November, priced from 5- and 30-minute chart midpoints with")
print("no order-book depth. From mid-November the market charged 14-22c for the same bet and it lost money, on the chart prices and on the logged books alike.")
g = A[A.H == 12]
print("\n7-year stability, 12h left, falling week (7-day move <= -3%): touch % of 4% down | 4% up by year: " + "; ".join(f"{y}: {(q.dn >= 4).mean() * 100:.0f} | {(q.up >= 4).mean() * 100:.0f} (n={len(q)})" for y, q in g[g.r7 <= -3].groupby("yr")))
print("the same in a rising week (7-day move >= +3%): " + "; ".join(f"{y}: {(q.dn >= 4).mean() * 100:.0f} | {(q.up >= 4).mean() * 100:.0f} (n={len(q)})" for y, q in g[g.r7 >= 3].groupby("yr")))
