#!/usr/bin/env python3
"""c43_top_wallets.py — what the consistent wallets buy on the weekly and monthly touch ladders, in distance and time (asked 2026-12-13).

    python research/scripts/c43_top_wallets.py [--data-dir research/data] > research/data/c43_top_wallets.txt

Follows c40 (which wallets are consistent: c40_consistent_wallets.csv). Taker fills on the weekly and monthly BTC/ETH touch ladders, each
read as the bet it creates (happens / does not happen) with, at the moment of the fill:
  % away      how far the level is from the Binance price (1-minute close before the fill)
  days left   to the end of the week or month
  moves away  % away / (the past 30 days' daily move x sqrt(days left)): the distance in typical moves for the time left
  7d move     the price change over the 7 days before the fill, signed TOWARD the level (+ = the price has been heading for it)
Levels already touched are left out (the fill is after the first candle that reached the level).
Section 1 is every taker; sections 2-3 set the two largest consistent wallets and the whole consistent group against everyone else.
Same limits as c40: taker fills only, a wallet is an address, and the cells where a group did well may be luck. Returns are P&L / dollars put up, held to the end.
"""
import argparse, csv, os, tempfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args()
P = lambda n: os.path.join(a.data_dir, n); NY = ZoneInfo("America/New_York"); tmp = tempfile.mkdtemp(prefix="c43_"); db = duckdb.connect(os.path.join(tmp, "w.duckdb")); db.execute("SET memory_limit='2800MB'"); db.execute(f"SET temp_directory='{tmp}'"); db.execute("SET threads=2"); db.execute("SET preserve_insertion_order=false")
CW = [r["wallet"] for r in csv.DictReader(open(P("c40_consistent_wallets.csv")))]; TOP = CW[:2]
db.execute("CREATE TABLE CW(wallet VARCHAR, grp VARCHAR)"); db.executemany("INSERT INTO CW VALUES (?, ?)", [(w, "A " + w[:6] + ".." + w[-4:] if i == 0 else "B " + w[:6] + ".." + w[-4:] if i == 1 else "C other consistent") for i, w in enumerate(CW)])
first = True; NOTE = []
for asset, pre in (("ETH", "eth"), ("BTC", "btc")):
    ks = []
    for fam, n in (("weekly", f"{pre}_hit_weekly"), ("monthly", f"{pre}_hit_monthly")):
        db.execute(f"ATTACH '{P(n + '.duckdb')}' AS s (READ_ONLY)")
        ks.append(db.execute("SELECT open_ts, high, low, close FROM s.klines").df())
        db.execute(("CREATE TABLE raw AS " if first else "INSERT INTO raw ") + f"""SELECT f.wallet, f.condition_id, CAST(f.ts AS BIGINT) AS ts, CAST(f.price AS DOUBLE) AS price, CAST(f.size AS DOUBLE) AS size, upper(f.side) = 'BUY' AS buy, lower(f.outcome_label) = 'yes' AS yes,
               CAST(m.outcome AS DOUBLE) AS outcome, m.direction, CAST(m.strike AS DOUBLE) AS strike, CAST(m.window_start AS BIGINT) AS ws, CAST(m.window_end AS BIGINT) AS we, '{asset}' AS asset, '{fam}' AS family
               FROM s.fills f JOIN s.markets m USING (condition_id) WHERE m.outcome IS NOT NULL AND f.wallet IS NOT NULL AND f.price > 0 AND f.price < 1 AND f.size > 0 AND m.direction IN ('↑', '↓')"""); first = False
        mk = db.execute("SELECT m.condition_id, m.direction, m.strike, m.outcome, m.window_start AS ws, m.window_end AS we, (SELECT min(ts) FROM s.fills f WHERE f.condition_id = m.condition_id) AS f0 FROM s.markets m WHERE m.outcome IS NOT NULL AND m.direction IN ('↑', '↓')").df(); db.execute("DETACH s")
        k = ks[-1].sort_values("open_ts"); kts, khi, klo = k.open_ts.values.astype("int64"), k.high.values, k.low.values; tt = []; nbad = nyes = nfound = 0
        for r in mk.itertuples():
            # Only a level Polymarket resolved Yes was touched under the market's own rule. Its touch is the first candle to reach it once the market was trading
            # (a level the candles show reached earlier in the period, before the market existed, does not count), so start looking at the market's first fill.
            if r.outcome != 1: tt.append((r.condition_id, None)); nbad += int(((khi[np.searchsorted(kts, int(r.ws)):np.searchsorted(kts, int(r.we))] >= r.strike) if r.direction == "↑" else (klo[np.searchsorted(kts, int(r.ws)):np.searchsorted(kts, int(r.we))] <= r.strike)).any()); continue
            st = max(int(r.ws), int(r.f0) - 60 if pd.notna(r.f0) else int(r.ws)); i0, i1 = np.searchsorted(kts, st), np.searchsorted(kts, int(r.we)); h = (khi[i0:i1] >= r.strike) if r.direction == "↑" else (klo[i0:i1] <= r.strike)
            tt.append((r.condition_id, int(kts[i0:i1][np.argmax(h)]) if i1 > i0 and h.any() else None)); nyes += 1; nfound += int(i1 > i0 and h.any())
        NOTE.append(f"{asset} {fam}: {len(mk)} levels; {nyes} resolved Yes, touch found in the candles for {nfound}; {nbad} resolved No although a candle in the period reached the level (reached before the market opened, or a rule difference)")
        tdf = pd.DataFrame(tt, columns=["condition_id", "touch_ts"]); tdf["touch_ts"] = tdf.touch_ts.astype("Int64"); db.register("tdf_view", tdf); db.execute(("CREATE TABLE TT AS " if "TT" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO TT ") + "SELECT condition_id, touch_ts FROM tdf_view"); db.unregister("tdf_view")
    k = pd.concat(ks).drop_duplicates("open_ts").sort_values("open_ts"); k["asset"] = asset; kk = k[["asset", "open_ts", "close"]]; db.register("kk_view", kk)
    db.execute(("CREATE TABLE K AS " if "K" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO K ") + "SELECT asset, CAST(open_ts AS BIGINT) AS open_ts, close FROM kk_view"); db.unregister("kk_view")
    kts, kcl = k.open_ts.values.astype("int64"), k.close.values; d0 = datetime.fromtimestamp(kts[0], NY).date() + timedelta(days=1); d1 = datetime.fromtimestamp(kts[-1], NY).date(); dl = [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]
    mid = np.array([int(datetime(x.year, x.month, x.day, tzinfo=NY).timestamp()) for x in dl]); i = np.searchsorted(kts, mid); ok = (i < len(kts)) & (kts[np.minimum(i, len(kts) - 1)] == mid)
    dc = pd.Series(np.where(ok, kcl[np.minimum(i, len(kts) - 1)], np.nan), index=[x.isoformat() for x in dl]).ffill(); sgd = (np.log(dc).diff().rolling(30).std() * 100).dropna().reset_index(); sgd.columns = ["day", "sig"]; sgd["asset"] = asset
    db.register("sgd_view", sgd); db.execute(("CREATE TABLE SG AS " if "SG" not in [x[0] for x in db.execute("show tables").fetchall()] else "INSERT INTO SG ") + "SELECT day, sig, asset FROM sgd_view"); db.unregister("sgd_view")
db.execute("""CREATE TABLE F AS SELECT r.*, k.close AS spot, k7.close AS spot7, s.sig, t.touch_ts, COALESCE(c.grp, 'Z everyone else') AS grp FROM raw r
              JOIN K k ON k.asset = r.asset AND k.open_ts = (r.ts // 60) * 60 - 60 LEFT JOIN K k7 ON k7.asset = r.asset AND k7.open_ts = (r.ts // 60) * 60 - 60 - 7 * 86400
              JOIN SG s ON s.asset = r.asset AND s.day = strftime(to_timestamp(r.ts) AT TIME ZONE 'America/New_York', '%Y-%m-%d') LEFT JOIN TT t USING (condition_id) LEFT JOIN CW c USING (wallet)""")
db.execute("DROP TABLE raw")
db.execute("""CREATE TABLE G AS SELECT *, (yes = buy) AS long_event, CASE WHEN buy THEN price ELSE 1 - price END AS bet_px, CASE WHEN buy THEN price ELSE 1 - price END * size AS bet_usd,
              CASE WHEN buy THEN size * ((CASE WHEN yes THEN outcome ELSE 1 - outcome END) - price) ELSE size * (price - (CASE WHEN yes THEN outcome ELSE 1 - outcome END)) END AS pnl,
              CASE WHEN direction = '↑' THEN (strike - spot) / spot * 100 ELSE (spot - strike) / spot * 100 END AS pct, (we - ts) / 86400.0 AS days_left,
              CASE WHEN direction = '↑' THEN (spot / spot7 - 1) * 100 ELSE -(spot / spot7 - 1) * 100 END AS toward7
              FROM F WHERE ts < we AND (touch_ts IS NULL OR ts < touch_ts)""")
db.execute("ALTER TABLE G ADD COLUMN mv DOUBLE"); db.execute("UPDATE G SET mv = pct / (sig * sqrt(greatest(days_left, 0.02)))"); db.execute("DELETE FROM G WHERE pct <= 0")
chk = db.execute("SELECT asset, family, count(*) FROM F GROUP BY 1, 2 ORDER BY 1, 2").fetchall(); assert len(chk) == 4, f"expected both assets and both ladders, got {chk}"
n = db.execute("SELECT count(*), count(DISTINCT wallet), sum(bet_usd), sum(pnl) FROM G").fetchone()
print(f"##### c43: weekly and monthly touch ladders, fills on levels not yet touched: {n[0]:,} taker fills, {n[1]:,} wallets, ${n[2] / 1e6:,.0f}m put up, taker P&L ${n[3] / 1e3:,.0f}k")
print(db.execute("SELECT grp, count(*) AS fills, round(sum(bet_usd) / 1e6, 2) AS put_up_m, round(sum(pnl) / 1e3, 1) AS pnl_k, round(sum(pnl) / sum(bet_usd) * 100, 2) AS ret_pct FROM G GROUP BY 1 ORDER BY 1").df().to_string(index=False))
MV = "CASE WHEN mv < 0.5 THEN '1 under 0.5' WHEN mv < 1 THEN '2 0.5-1' WHEN mv < 1.5 THEN '3 1-1.5' WHEN mv < 2 THEN '4 1.5-2' WHEN mv < 3 THEN '5 2-3' WHEN mv < 4 THEN '6 3-4' ELSE '7 4+' END"
DL = "CASE WHEN days_left < 1 THEN '1 last day' WHEN days_left < 3 THEN '2 1-3 days' WHEN days_left < 7 THEN '3 3-7 days' WHEN days_left < 14 THEN '4 1-2 weeks' ELSE '5 over 2 weeks' END"
TW = "CASE WHEN toward7 IS NULL THEN '0 n/a' WHEN toward7 < -10 THEN '1 moved 10%+ AWAY from the level' WHEN toward7 < -3 THEN '2 moved 3-10% away' WHEN toward7 < 3 THEN '3 flat' WHEN toward7 < 10 THEN '4 moved 3-10% TOWARD the level' ELSE '5 moved 10%+ toward' END"
SD = "CASE WHEN long_event THEN 'happens' ELSE 'does not' END"; DR = "CASE WHEN direction = '↑' THEN 'up level' ELSE 'down level' END"
def tab(keys, where="TRUE", minusd=20000):
    t = db.execute(f"SELECT {', '.join(f'{k} AS k{i}' for i, k in enumerate(keys))}, sum(bet_usd) AS usd, sum(pnl) AS pnl, count(*) AS fills, count(DISTINCT condition_id) AS levels FROM G WHERE {where} GROUP BY ALL ORDER BY ALL").df()
    t = t[t.usd >= minusd]; t["$m"] = (t.usd / 1e6).round(2); t["pnl $k"] = (t.pnl / 1e3).round(0); t["ret %"] = (t.pnl / t.usd * 100).round(1); return t.drop(columns=["usd", "pnl"])
print("\n=== 1. EVERY TAKER: return by side and distance in typical moves ('happens' = bet the level is touched; 'does not' = bet it is not) ===")
for fam in ("weekly", "monthly"):
    t = tab([SD, MV], f"family = '{fam}'"); print(f"-- {fam} ladder"); print(t.pivot_table(index="k1", columns="k0", values=["$m", "ret %", "pnl $k", "levels"]).to_string())
print("\n-- both ladders, 'does not happen' bets by distance and time left: ret % (and $m)")
t = tab([MV, DL], "NOT long_event"); print(t.assign(v=t["ret %"].astype(str) + " (" + t["$m"].astype(str) + ")").pivot_table(index="k0", columns="k1", values="v", aggfunc="first").to_string())
print("\n-- both ladders, 'happens' bets by distance and time left: ret % (and $m)")
t = tab([MV, DL], "long_event"); print(t.assign(v=t["ret %"].astype(str) + " (" + t["$m"].astype(str) + ")").pivot_table(index="k0", columns="k1", values="v", aggfunc="first").to_string())
print("\n-- both ladders, by which way the price moved over the previous 7 days, relative to the level")
t = tab([TW, SD]); print(t.pivot_table(index="k0", columns="k1", values=["$m", "ret %"]).to_string())
print("\n-- up levels against down levels"); t = tab([DR, SD]); print(t.pivot_table(index="k0", columns="k1", values=["$m", "ret %", "pnl $k"]).to_string())
print("\n\n=== 2. THE TWO LARGEST CONSISTENT WALLETS (A, B), THE OTHER CONSISTENT WALLETS (C) AND EVERYONE ELSE (Z): where each puts its money and what it returns ===")
def mix(key, nm, where="TRUE"):
    t = db.execute(f"SELECT grp, {key} AS k, sum(bet_usd) AS usd, sum(pnl) AS pnl FROM G WHERE {where} GROUP BY 1, 2").df(); t["share"] = t.usd / t.groupby("grp").usd.transform("sum") * 100; t["ret"] = t.pnl / t.usd * 100
    o = t.pivot_table(index="k", columns="grp", values=["share", "ret", "pnl"]).round(1); o["pnl"] = (o["pnl"] / 1e3).round(0)
    grps = sorted({b_ for _, b_ in o.columns}); o = o[[(a_, g_) for g_ in grps for a_ in ("share", "ret", "pnl")]]
    o.columns = [f"{g_[0]}: {'% of $' if a_ == 'share' else 'ret %' if a_ == 'ret' else 'pnl $k'}" for a_, g_ in o.columns]; print(f"-- by {nm}   (A = {grps[0][2:]}, B = {grps[1][2:]}, C = the other consistent wallets, Z = everyone else)"); print(o.to_string())
mix("family || ' ' || " + SD, "ladder and side"); mix(DR + " || ', ' || " + SD, "direction of the level and side"); mix(MV + " || ' ' || " + SD, "distance in typical moves and side")
mix(DL, "time left"); mix(TW + " || ': ' || " + SD, "the previous 7 days' move and side")
mix("CASE WHEN bet_px < 0.1 THEN '1 under 10c' WHEN bet_px < 0.25 THEN '2 10-25c' WHEN bet_px < 0.5 THEN '3 25-50c' WHEN bet_px < 0.75 THEN '4 50-75c' WHEN bet_px < 0.9 THEN '5 75-90c' WHEN bet_px < 0.97 THEN '6 90-97c' ELSE '7 97c+' END", "price of the bet")
print("\n=== 4. FILLS AT OR AFTER THE TOUCH (weekly and monthly ladders): bets that it HAPPENS on levels Polymarket resolved Yes, by time from the touching candle's open ===")
print("These are excluded from sections 1-3. A level that has been touched pays $1, so any Yes still on offer under $1 is a sure profit to whoever takes it first.")
print("\n".join("   " + x for x in NOTE))
H = db.execute("""SELECT wallet, grp, ts - touch_ts AS sec, CASE WHEN buy THEN price ELSE 1 - price END AS px, CASE WHEN buy THEN price ELSE 1 - price END * size AS usd, size * (1 - CASE WHEN buy THEN price ELSE 1 - price END) AS pnl, family, condition_id
                  FROM F WHERE touch_ts IS NOT NULL AND ts >= touch_ts - 600 AND (yes = buy) AND outcome = 1""").df()
H["when"] = pd.cut(H.sec, [-601, -60, 0, 10, 30, 60, 120, 300, 900, 3600, 1e12], right=False, labels=["1-10 min before", "the minute before", "0-10 s", "10-30 s", "30-60 s", "1-2 min", "2-5 min", "5-15 min", "15-60 min", "over 1h"])
print(H.groupby("when", observed=True).agg(fills=("usd", "size"), wallets=("wallet", "nunique"), usd=("usd", lambda s: round(s.sum())), avg_price=("px", lambda s: round(np.average(s, weights=H.loc[s.index, "usd"]), 4)), profit=("pnl", lambda s: round(s.sum()))).assign(ret_pct=lambda x: (x.profit / x.usd * 100).round(1)).to_string())
aft = H[H.sec >= 0]; w = aft.groupby("wallet").agg(usd=("usd", "sum"), profit=("pnl", "sum"), fills=("usd", "size"), levels=("condition_id", "nunique"), avg_px=("px", "mean"), median_sec=("sec", "median")).sort_values("profit", ascending=False)
print(f"\nfrom the touching candle's open onward: ${aft.usd.sum():,.0f} put up, profit ${aft.pnl.sum():,.0f}, {aft.wallet.nunique():,} wallets on {aft.condition_id.nunique()} levels; the top 5 wallets took {w.profit.head(5).sum() / w.profit.sum() * 100:.0f}% of the profit, the top 20 took {w.profit.head(20).sum() / w.profit.sum() * 100:.0f}%")
w.index = [x[:6] + ".." + x[-4:] for x in w.index]; print(w.head(10).round({"usd": 0, "profit": 0, "avg_px": 3, "median_sec": 0}).to_string())
print("by group: " + "; ".join(f"{g}: ${q.usd.sum():,.0f} put up, profit ${q.pnl.sum():,.0f}" for g, q in aft.groupby("grp")))
print("\n=== 3. HOW A AND B TRADE ===")
for w in TOP:
    x = db.execute("SELECT * FROM G WHERE wallet = ?", [w]).df(); x["day"] = pd.to_datetime(x.ts, unit="s", utc=True).dt.tz_convert("America/New_York"); d = x.groupby(x.day.dt.strftime("%Y-%m")).agg(usd=("bet_usd", "sum"), pnl=("pnl", "sum"), fills=("pnl", "size"))
    per = x.groupby("condition_id").agg(n=("pnl", "size"), usd=("bet_usd", "sum"), span_h=("ts", lambda s: (s.max() - s.min()) / 3600), sides=("long_event", "nunique"))
    lv = x.groupby([x.day.dt.strftime("%Y-%m-%d"), "asset", "family"]).condition_id.nunique()
    print(f"-- {w[:6]}..{w[-4:]}: {len(x):,} fills on {x.condition_id.nunique():,} levels; median fill ${x.bet_usd.median():,.0f}, largest ${x.bet_usd.max():,.0f}; median {per.n.median():.0f} fills per level over a median {per.span_h.median():.0f}h; "
          f"both sides traded on {(per.sides > 1).mean() * 100:.0f}% of levels; a median {lv.median():.0f} levels of a ladder traded per active day (max {lv.max()}); sells {(~x.buy).mean() * 100:.0f}% of fills")
    print("   hour of day (New York), % of fills: " + " ".join(f"{h:02d}:{v:.0f}" for h, v in (x.day.dt.hour.value_counts(normalize=True).sort_index() * 100).items()))
    print("   by month ($k put up / pnl $k): " + "; ".join(f"{m}: {r.usd / 1e3:,.0f} / {r.pnl / 1e3:+,.0f}" for m, r in d.iterrows()))
    print(f"   profitable months: {(d.pnl > 0).sum()} of {len(d)}; pct away median {x.pct.median():.1f}%, moves away median {x.mv.median():.2f}, days left median {x.days_left.median():.1f}")
db.close()
for f_ in os.listdir(tmp): os.remove(os.path.join(tmp, f_))
os.rmdir(tmp)
