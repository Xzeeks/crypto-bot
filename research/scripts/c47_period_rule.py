#!/usr/bin/env python3
"""c47_period_rule.py — a distance-and-trend rule for the WEEKLY and MONTHLY touch ladders (asked 2026-12-13, after the wallet study).

    python research/scripts/c47_period_rule.py [--data-dir research/data] [--books research/data/books_period.sqlite] > research/data/c47_period_rule.txt

The daily trader sells touch levels that are far enough away in 'typical moves' and not in the path of the recent move. Does the same
idea hold on the weekly and monthly ladders ("What price will Bitcoin hit November 17-23?" / "... in November?")? Runs for every
asset whose <pre>_hit_weekly.duckdb / <pre>_hit_monthly.duckdb exist (btc, eth; sol, xrp, doge once pulled with c25).
  moves away  = % away / (the past 30 days' daily move x sqrt(days left))
  7d move     = the price change over the previous 7 days, signed TOWARD the level (+ = heading for it)
PART A  ODDS. Daily Binance prices as far back as the candle files go: for every day inside each calendar week / month, how often a
        level k moves away was touched before the period ended, by days left, by the 7-day move, by year. No Polymarket prices.
PART B  PRICES. The pulled taker fills (about 15 months). A 'won't be touched' bet is a purchase of No, or a sale of Yes (the same
        trade through the same book): its price is what a taker really paid. A rule takes ONE bet per level, at the first such fill
        that meets its conditions, $50 flat, held to the end, after fees. Levels already touched are excluded.
PART C  DEPTH. The logged weekly/monthly order books (since 2026-11-30): how much No is on offer at the best price.
Caveats: the price sample is 15 months in which BTC and ETH mostly fell, so every result is shown by direction of the level and by
whether the asset rose or fell that month; an entry needs somebody to have traded there, so thin levels are under-represented.
"""
import argparse, os, sqlite3, tempfile
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--books", default=None); ap.add_argument("--stake", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01)
a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n); NY = ZoneInfo("America/New_York")
ASSETS = [(pre, nm) for pre, nm in (("btc", "BTC"), ("eth", "ETH"), ("sol", "SOL"), ("xrp", "XRP"), ("doge", "DOGE")) if os.path.exists(P(f"{pre}_hit_monthly.duckdb")) or os.path.exists(P(f"{pre}_hit_weekly.duckdb"))]
TB = [-np.inf, -10, -3, 3, 10, np.inf]; TL = ["10%+ away", "3-10% away", "flat", "3-10% toward", "10%+ toward"]

# ------------------------------------------------------------------ PART A
def klines(pre):
    """-> (candles, the fewest candles that make a full day). 1-minute candles where there is a census file; otherwise the hourly file from
    c48_hourly_klines.py (its 'close' column is replaced by the hour's OPEN so a day's first price is the midnight price); otherwise the period files."""
    hourly = P(f"{pre}_hourly.duckdb")
    if not os.path.exists(P(f"census_{pre}.duckdb")) and os.path.exists(hourly):
        d = duckdb.connect(hourly, read_only=True); k = d.execute("SELECT open_ts, high, low, open AS close FROM klines ORDER BY open_ts").df(); d.close(); return k, 23
    parts = []
    for n in (f"census_{pre}.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb", f"{pre}_hit_weekly.duckdb", f"{pre}_hit_monthly.duckdb"):
        if os.path.exists(P(n)):
            d = duckdb.connect(P(n), read_only=True)
            try: parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df())
            except Exception: pass
            d.close()
    return pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"), 1380
DAILY = {}; OBS = []
for pre, nm in ASSETS:
    k, full = klines(pre); t = pd.to_datetime(k.open_ts, unit="s", utc=True).dt.tz_convert("America/New_York"); k["d"] = t.dt.date.values
    g = k.groupby("d").agg(hi=("high", "max"), lo=("low", "min"), op=("close", "first"), n=("close", "size")); g = g[g.n >= full]            # full days only
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D").date; g = g.reindex(idx); g["sig"] = (np.log(g.op).diff().rolling(30).std() * 100); g["r7"] = (g.op / g.op.shift(7) - 1) * 100; DAILY[nm] = g
    days = list(g.index); pos = {d: i for i, d in enumerate(days)}; hi, lo, op, sig, r7 = g.hi.values, g.lo.values, g.op.values, g.sig.values, g.r7.values
    for fam in ("weekly", "monthly"):
        for i, d in enumerate(days):
            if fam == "weekly": end = d + timedelta(days=7 - d.weekday())                                   # the Monday after
            else: end = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
            j = pos.get(end - timedelta(days=1))
            if j is None or not (sig[i] > 0) or r7[i] != r7[i] or np.isnan(hi[i:j + 1]).any() or np.isnan(op[i]): continue
            dl = j - i + 1; OBS.append((nm, fam, d, dl, sig[i] * np.sqrt(dl), r7[i], (np.max(hi[i:j + 1]) / op[i] - 1) * 100, (1 - np.min(lo[i:j + 1]) / op[i]) * 100, sig[i] * np.sqrt(365)))
O = pd.DataFrame(OBS, columns=["asset", "family", "day", "days_left", "tm", "r7", "up", "dn", "vol"]); O["yr"] = [d.year for d in O.day]
L = pd.concat([O.assign(side="up level", exc=O.up, toward=O.r7), O.assign(side="down level", exc=O.dn, toward=-O.r7)], ignore_index=True); L["tb"] = pd.cut(L.toward, TB, labels=TL)
L["dlb"] = pd.cut(L.days_left, [0, 1, 3, 7, 14, 31], labels=["last day", "2-3 days", "4-7 days", "8-14 days", "15-31 days"])
KS = (1, 1.5, 2, 2.5, 3, 4)
print(f"##### c47 weekly / monthly touch ladders. Assets with data: {', '.join(n for _, n in ASSETS)}")
print(f"\n########## PART A: ODDS from daily prices ({', '.join(f'{n} {DAILY[n].index.min()}..{DAILY[n].index.max()}' for _, n in ASSETS)})")
print("% of days-in-period on which a level k typical moves away was touched before the period ended. One row of data per asset, per day, per direction.")
def touch(g): return pd.Series({"obs": len(g), **{f"{k_:g} moves": round((g.exc >= k_ * g.tm).mean() * 100, 1) for k_ in KS}})
for fam in ("weekly", "monthly"):
    x = L[L.family == fam]
    print(f"\n=== A1. {fam} ladder: by direction and asset ==="); print(x.groupby(["asset", "side"]).apply(touch, include_groups=False).to_string())
    print(f"-- {fam}: by days left (all assets, both directions)"); print(x.groupby("dlb", observed=True).apply(touch, include_groups=False).to_string())
    print(f"-- {fam}: by the previous 7 days' move relative to the level"); print(x.groupby("tb", observed=True).apply(touch, include_groups=False).to_string())
    print(f"-- {fam}: by 30-day volatility"); print(x.groupby(pd.cut(x.vol, [0, 40, 60, 80, np.inf], labels=["vol < 40", "40-60", "60-80", "> 80"]), observed=True).apply(touch, include_groups=False).to_string())
    for k_ in (2, 3):
        print(f"   {fam}, {k_} moves, by year (% touched; all | not heading toward the level (7d move under +3%)): " + "; ".join(f"{y}: {(q.exc >= k_ * q.tm).mean() * 100:.1f} | {(q[q.toward < 3].exc >= k_ * q[q.toward < 3].tm).mean() * 100:.1f}" for y, q in x.groupby("yr")))

# ------------------------------------------------------------------ PART B
tmp = tempfile.mkdtemp(prefix="c47_"); db = duckdb.connect(os.path.join(tmp, "w.duckdb")); db.execute("SET memory_limit='2800MB'"); db.execute(f"SET temp_directory='{tmp}'"); db.execute("SET threads=2"); db.execute("SET preserve_insertion_order=false")
first = True; have = []
for pre, nm in ASSETS:
    for fam in ("weekly", "monthly"):
        fp = P(f"{pre}_hit_{fam}.duckdb")
        if not os.path.exists(fp): continue
        db.execute(f"ATTACH '{fp}' AS s (READ_ONLY)")
        db.execute(("CREATE TABLE raw AS " if first else "INSERT INTO raw ") + f"""SELECT f.condition_id, CAST(f.ts AS BIGINT) AS ts, CAST(f.price AS DOUBLE) AS price, CAST(f.size AS DOUBLE) AS size, upper(f.side) = 'BUY' AS buy, lower(f.outcome_label) = 'yes' AS yes,
               CAST(m.outcome AS DOUBLE) AS outcome, m.direction, CAST(m.strike AS DOUBLE) AS strike, CAST(m.window_end AS BIGINT) AS we, '{nm}' AS asset, '{fam}' AS family
               FROM s.fills f JOIN s.markets m USING (condition_id) WHERE m.outcome IS NOT NULL AND f.price > 0 AND f.price < 1 AND f.size > 0 AND m.direction IN ('↑', '↓')"""); first = False
        mk = db.execute("SELECT m.condition_id, m.direction, m.strike, m.outcome, m.window_start AS ws, m.window_end AS we, (SELECT min(ts) FROM s.fills f WHERE f.condition_id = m.condition_id) AS f0 FROM s.markets m WHERE m.outcome = 1 AND m.direction IN ('↑', '↓')").df()
        k = db.execute("SELECT open_ts, high, low, close FROM s.klines ORDER BY open_ts").df(); db.execute("DETACH s"); kts, khi, klo = k.open_ts.values.astype("int64"), k.high.values, k.low.values; tt = []
        for r in mk.itertuples():
            st = max(int(r.ws), int(r.f0) - 60 if pd.notna(r.f0) else int(r.ws)); i0, i1 = np.searchsorted(kts, st), np.searchsorted(kts, int(r.we)); h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
            tt.append((r.condition_id, int(kts[i0:i1][np.argmax(h)]) if i1 > i0 and h.any() else int(r.we)))
        tdf = pd.DataFrame(tt, columns=["condition_id", "touch_ts"]); db.register("v_", tdf); db.execute(("CREATE TABLE TT AS " if "TT" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO TT ") + "SELECT condition_id, touch_ts FROM v_"); db.unregister("v_")
        kk = k[["open_ts", "close"]].copy(); kk["asset"] = nm; db.register("v_", kk); db.execute(("CREATE TABLE K AS " if "K" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO K ") + f"SELECT asset, CAST(open_ts AS BIGINT) AS open_ts, close FROM v_ WHERE NOT EXISTS (SELECT 1 FROM {'K' if 'K' in [x[0] for x in db.execute('show tables').fetchall()] else '(SELECT NULL AS asset, NULL AS open_ts) '} z WHERE z.asset = v_.asset AND z.open_ts = v_.open_ts)"); db.unregister("v_")
        have.append((nm, fam))
    g = DAILY[nm].dropna(subset=["sig"]); sg = pd.DataFrame({"asset": nm, "day": [d.isoformat() for d in g.index], "sig": g.sig.values}); db.register("v_", sg)
    db.execute(("CREATE TABLE SG AS " if "SG" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO SG ") + "SELECT asset, day, sig FROM v_"); db.unregister("v_")
    m_ = DAILY[nm].op.dropna(); mm = pd.DataFrame({"asset": nm, "month": [d.strftime("%Y-%m") for d in m_.index], "op": m_.values}).groupby(["asset", "month"]).op.agg(["first", "last"]).reset_index(); mm["mret"] = (mm["last"] / mm["first"] - 1) * 100; db.register("v_", mm)
    db.execute(("CREATE TABLE MR AS " if "MR" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO MR ") + "SELECT asset, month, mret FROM v_"); db.unregister("v_")
db.execute("""CREATE TABLE G AS SELECT r.asset, r.family, r.condition_id, r.ts, r.direction, r.outcome, CASE WHEN r.buy THEN r.price ELSE 1 - r.price END AS px, (r.we - r.ts) / 86400.0 AS days_left,
              CASE WHEN r.direction = '↑' THEN (r.strike - k.close) / k.close * 100 ELSE (k.close - r.strike) / k.close * 100 END AS pct, s.sig,
              CASE WHEN r.direction = '↑' THEN (k.close / k7.close - 1) * 100 ELSE -(k.close / k7.close - 1) * 100 END AS toward,
              strftime(to_timestamp(r.ts) AT TIME ZONE 'America/New_York', '%Y-%m') AS month, r.price * r.size AS usd
              FROM raw r JOIN K k ON k.asset = r.asset AND k.open_ts = (r.ts // 60) * 60 - 60 JOIN K k7 ON k7.asset = r.asset AND k7.open_ts = (r.ts // 60) * 60 - 60 - 7 * 86400
              JOIN SG s ON s.asset = r.asset AND s.day = strftime(to_timestamp(r.ts) AT TIME ZONE 'America/New_York', '%Y-%m-%d') LEFT JOIN TT t USING (condition_id)
              WHERE (r.yes != r.buy) AND r.ts < r.we AND (t.touch_ts IS NULL OR r.ts < t.touch_ts)""")          # yes != buy: a purchase of No or a sale of Yes = betting the level is NOT touched
db.execute("DROP TABLE raw"); db.execute("DELETE FROM G WHERE pct <= 0 OR days_left <= 0"); db.execute("ALTER TABLE G ADD COLUMN mv DOUBLE"); db.execute("UPDATE G SET mv = pct / (sig * sqrt(greatest(days_left, 0.05)))")
chk = db.execute("SELECT asset, family, count(*), count(DISTINCT condition_id), min(month), max(month) FROM G GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
print(f"\n\n########## PART B: PRICES. 'Won't be touched' fills on levels not yet touched: " + "; ".join(f"{x[0]} {x[1]}: {x[2]:,} fills on {x[3]:,} levels, {x[4]}..{x[5]}" for x in chk))
def rule(fam, k_, trend, lo=0.80, hi=0.97, dmin=1.0, kmax=99, extra="TRUE"):
    tr = {"any": "TRUE", "not toward": "toward < 3", "away": "toward <= -3"}[trend]
    x = db.execute(f"""SELECT g.*, mr.mret FROM (SELECT * FROM G WHERE family = '{fam}' AND mv >= {k_} AND mv < {kmax} AND {tr} AND px >= {lo} AND px <= {hi} AND days_left >= {dmin} AND {extra}
                       QUALIFY row_number() OVER (PARTITION BY condition_id ORDER BY ts, px DESC, usd DESC, mv) = 1) g LEFT JOIN MR mr ON mr.asset = g.asset AND mr.month = g.month""").df()
    if x.empty: return x
    x["win"] = 1 - x.outcome; sh = a.stake / x.px; x["net"] = sh * x.win - a.stake - a.fee_rate * sh * x.px * (1 - x.px); return x
def line(nm, x):
    if x is None or x.empty: return {"rule": nm, "bets": 0}
    m = x.groupby("month").net.sum(); up = x[x.direction == "↑"]; dn = x[x.direction == "↓"]; ru = x[x.mret > 0]; rd = x[x.mret <= 0]
    return {"rule": nm, "bets": len(x), "losses": int((x.win == 0).sum()), "loss %": round((x.win == 0).mean() * 100, 1), "avg price": round(x.px.mean(), 4), "pays %": round((1 / x.px - 1).mean() * 100, 1), "net $": round(x.net.sum()), "ret %": round(x.net.sum() / (len(x) * a.stake) * 100, 2),
            "months ahead": f"{(m > 0).sum()}/{len(m)}", "worst month $": round(m.min()), "up levels: bets / ret %": f"{len(up)} / {up.net.sum() / max(len(up) * a.stake, 1) * 100:+.1f}", "down levels: bets / ret %": f"{len(dn)} / {dn.net.sum() / max(len(dn) * a.stake, 1) * 100:+.1f}",
            "asset rose that month: bets / ret %": f"{len(ru)} / {ru.net.sum() / max(len(ru) * a.stake, 1) * 100:+.1f}", "asset fell: bets / ret %": f"{len(rd)} / {rd.net.sum() / max(len(rd) * a.stake, 1) * 100:+.1f}", "median % away": round(x.pct.median(), 1), "median days left": round(x.days_left.median(), 1)}
for fam in ("weekly", "monthly"):
    if not any(f == fam for _, f in have): continue
    rows = [line(f"at least {k_:g} moves, 7d move: {tr}", rule(fam, k_, tr)) for k_ in (1, 1.5, 2, 2.5, 3) for tr in ("any", "not toward", "away")]
    print(f"\n=== B1. {fam} ladder: one ${a.stake:g} 'won't be touched' bet per level at the first fill priced 80-97c that meets the rule (so each bet pays at least 3%) ==="); print(pd.DataFrame(rows).to_string(index=False))
    rows = [line(f"{k_:g}+ moves, not toward, price {lo_:.2f}-{hi_:.2f}", rule(fam, k_, "not toward", lo_, hi_)) for k_ in (2, 2.5) for lo_, hi_ in ((0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.97), (0.97, 0.99))]
    print(f"-- {fam}: the same rule by price band (is the result owed to the cheap, risky end?)"); print(pd.DataFrame(rows)[["rule", "bets", "losses", "loss %", "pays %", "net $", "ret %", "months ahead", "worst month $"]].to_string(index=False))
    rows = [line(f"2+ moves, not toward, {lab}", rule(fam, 2, "not toward", extra=ex)) for lab, ex in ([(f"{n} only", f"asset = '{n}'") for _, n in ASSETS] + [("over half the period left", "days_left >= " + ("3.5" if fam == "weekly" else "15")), ("under half left", "days_left < " + ("3.5" if fam == "weekly" else "15"))])]
    print(f"-- {fam}: 2+ moves, not toward, by asset and by time left"); print(pd.DataFrame(rows)[["rule", "bets", "losses", "loss %", "avg price", "net $", "ret %", "months ahead", "up levels: bets / ret %", "down levels: bets / ret %", "asset rose that month: bets / ret %", "asset fell: bets / ret %"]].to_string(index=False))
    x = rule(fam, 2, "not toward")
    if len(x):
        m = x.groupby("month").agg(bets=("net", "size"), losses=("win", lambda s: int((s == 0).sum())), net=("net", "sum")); m["cum"] = m.net.cumsum(); mr = db.execute("SELECT month, " + ", ".join(f"max(CASE WHEN asset = '{n}' THEN round(mret, 1) END) AS {n}_month_pct" for _, n in ASSETS) + " FROM MR GROUP BY 1").df().set_index("month")
        print(f"-- {fam}: 2+ moves, not toward, 80-97c, by month"); print(m.round(0).join(mr).to_string())
        lo_ = x[x.win == 0]; print(f"   its losing bets by 7d move and moves away: " + "; ".join(f"{r.asset} {r.direction} {r.month} mv {r.mv:.1f} toward {r.toward:+.0f}% px {r.px:.2f} {r.days_left:.0f}d" for r in lo_.sort_values("ts").head(40).itertuples()))
for fam in ("weekly", "monthly"):
    for _, n in ASSETS:
        if (n, fam) not in have: continue
        rows = [line(f"{n}: {k_:g}+ moves, 7d move: {tr}" + (", under half the period left" if half else ""), rule(fam, k_, tr, extra=f"asset = '{n}'" + ((" AND days_left < " + ("3.5" if fam == "weekly" else "15")) if half else ""))) for half in (0, 1) for k_ in (1.5, 2, 2.5) for tr in ("any", "not toward", "away")]
        print(f"\n=== B3. {fam} ladder, {n} alone ==="); print(pd.DataFrame(rows)[["rule", "bets", "losses", "loss %", "avg price", "pays %", "net $", "ret %", "months ahead", "worst month $", "up levels: bets / ret %", "down levels: bets / ret %", "asset rose that month: bets / ret %", "asset fell: bets / ret %"]].to_string(index=False))
print("\n=== B2. where the money is, equal weight per level: every level's FIRST 'won't be touched' fill at 80-97c, by moves away and the 7-day move (ret % after fees | bets) ===")
for fam in ("weekly", "monthly"):
    if not any(f == fam for _, f in have): continue
    x = db.execute(f"SELECT * FROM G WHERE family = '{fam}' AND px BETWEEN 0.80 AND 0.97 AND days_left >= 1 QUALIFY row_number() OVER (PARTITION BY condition_id, CAST(floor(mv * 2) AS INT) ORDER BY ts, px DESC, usd DESC, mv) = 1").df()
    if x.empty: continue
    sh = a.stake / x.px; x["net"] = sh * (1 - x.outcome) - a.stake - a.fee_rate * sh * x.px * (1 - x.px); x["mb"] = pd.cut(x.mv, [0, 1, 1.5, 2, 2.5, 3, 4, 99], labels=["under 1", "1-1.5", "1.5-2", "2-2.5", "2.5-3", "3-4", "4+"]); x["tb"] = pd.cut(x.toward, TB, labels=TL)
    t = x.groupby(["mb", "tb"], observed=True).agg(n=("net", "size"), net=("net", "sum")); t["v"] = (t.net / (t.n * a.stake) * 100).round(1).astype(str) + " | " + t.n.astype(str); print(f"-- {fam}"); print(t.v.unstack("tb").to_string())

# ------------------------------------------------------------------ PART C
bp = a.books or P("books_period.sqlite")
if os.path.exists(bp):
    con = sqlite3.connect(f"file:{bp}?mode=ro", uri=True)
    b = pd.read_sql("SELECT family, asset, best_bid, best_bid_sz, best_ask FROM books WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL AND ts % 3600 < 300", con); con.close()
    b["no_ask"] = 1 - b.best_bid; b["spread"] = b.best_ask - b.best_bid; b["usd"] = b.best_bid_sz * b.no_ask; b = b[(b.no_ask >= 0.5) & (b.no_ask < 0.999)]; b["band"] = pd.cut(b.no_ask, [0.5, 0.8, 0.9, 0.95, 0.97, 0.99, 0.999], labels=["50-80c", "80-90c", "90-95c", "95-97c", "97-99c", "99c+"])
    print(f"\n\n########## PART C: DEPTH in the logged weekly/monthly books (hourly snapshots, {len(b):,} level-snapshots): No on offer at the best price")
    print(b.groupby(["family", "band"], observed=True).agg(snapshots=("usd", "size"), median_spread_c=("spread", lambda s: round(s.median() * 100, 1)), median_usd_at_best=("usd", lambda s: round(s.median())), p25_usd=("usd", lambda s: round(s.quantile(0.25)))).to_string())
db.close()
for f_ in os.listdir(tmp): os.remove(os.path.join(tmp, f_))
os.rmdir(tmp)
