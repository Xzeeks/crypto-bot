#!/usr/bin/env python3
"""c40_wallets.py — who makes money in Polymarket's BTC/ETH price ladders, and how (asked 2026-12-13).

    python research/scripts/c40_wallets.py [--data-dir research/data] > research/data/c40_wallets.txt

Data: the taker fills already pulled for every ladder (c1, c7, c25): daily close ladder ("above"), daily touch ladder ("hit"), weekly
and monthly touch ladders, BTC and ETH. Each fill carries the taker's wallet. Resolved markets only.
P&L of a fill, held to resolution: BUY s shares at p -> s x (payoff - p); SELL -> s x (p - payoff). Summed per wallet this equals cash
out + cash in + the settlement of whatever is left. No fees (taker fees here are a few hundredths of a cent per share).
Every fill is also read as the BET it creates: buying Yes or selling No = betting the event happens; buying No or selling Yes = betting
it does not. 'price of the bet' = what that side cost (the price for a buy, 1 - price for a sell).
LIMITS, read before trusting a number:
  * TAKER FILLS ONLY. A wallet's resting (maker) orders are invisible, and so is inventory it got by minting or transfers. A wallet that
    buys passively and sells as a taker looks like a pure seller here.
  * A wallet is an address, not a person: one trader can run several, and a market maker's inventory can sit elsewhere.
  * Past profit is not skill. Section 3 asks for many days and a profit not owed to one day before calling a wallet consistent.
Works in DuckDB on a scratch file (the fills do not fit in memory as a table).
"""
import argparse, os, tempfile
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 60)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--top", type=int, default=25); a = ap.parse_args()
P = lambda n: os.path.join(a.data_dir, n); tmp = tempfile.mkdtemp(prefix="c40_"); db = duckdb.connect(os.path.join(tmp, "w.duckdb")); db.execute("SET memory_limit='1500MB'"); db.execute(f"SET temp_directory='{tmp}'"); db.execute("SET threads=2")
SRC = [("eth_above", "ETH", "daily close"), ("btc_above", "BTC", "daily close"), ("eth_hit", "ETH", "daily touch"), ("btc_hit", "BTC", "daily touch"),
       ("eth_hit_weekly", "ETH", "weekly touch"), ("btc_hit_weekly", "BTC", "weekly touch"), ("eth_hit_monthly", "ETH", "monthly touch"), ("btc_hit_monthly", "BTC", "monthly touch")]
first = True
for n, asset, fam in SRC:
    if not os.path.exists(P(n + ".duckdb")): continue
    db.execute(f"ATTACH '{P(n + '.duckdb')}' AS s (READ_ONLY)"); mc = [c[0] for c in db.execute("describe s.markets").fetchall()]; end = "resolve_ts" if "resolve_ts" in mc else "window_end"
    q = f"""SELECT f.wallet, f.condition_id, CAST(f.ts AS BIGINT) AS ts, CAST(f.price AS DOUBLE) AS price, CAST(f.size AS DOUBLE) AS size, upper(f.side) = 'BUY' AS buy, lower(f.outcome_label) = 'yes' AS yes,
                   CAST(m.outcome AS DOUBLE) AS outcome, (m.{end} - f.ts) / 3600.0 AS hrs, '{asset}' AS asset, '{fam}' AS family
            FROM s.fills f JOIN s.markets m USING (condition_id) WHERE m.outcome IS NOT NULL AND f.wallet IS NOT NULL AND f.price > 0 AND f.price < 1 AND f.size > 0"""
    db.execute(("CREATE TABLE raw AS " if first else "INSERT INTO raw ") + q); db.execute("DETACH s"); first = False
db.execute("""CREATE TABLE F AS SELECT *, price * size AS usd, CASE WHEN yes THEN outcome ELSE 1 - outcome END AS payoff, (yes = buy) AS long_event, CASE WHEN buy THEN price ELSE 1 - price END AS bet_px,
              strftime(to_timestamp(ts) AT TIME ZONE 'America/New_York', '%Y-%m-%d') AS day FROM raw""")
db.execute("ALTER TABLE F ADD COLUMN pnl DOUBLE"); db.execute("UPDATE F SET pnl = CASE WHEN buy THEN size * (payoff - price) ELSE size * (price - payoff) END")
db.execute("ALTER TABLE F ADD COLUMN bet_usd DOUBLE"); db.execute("UPDATE F SET bet_usd = bet_px * size"); db.execute("DROP TABLE raw")
PBQ = "CASE WHEN bet_px < 0.03 THEN '01 <3c' WHEN bet_px < 0.10 THEN '02 3-10c' WHEN bet_px < 0.25 THEN '03 10-25c' WHEN bet_px < 0.50 THEN '04 25-50c' WHEN bet_px < 0.75 THEN '05 50-75c' WHEN bet_px < 0.90 THEN '06 75-90c' WHEN bet_px < 0.95 THEN '07 90-95c' WHEN bet_px < 0.975 THEN '08 95-97.5c' WHEN bet_px < 0.99 THEN '09 97.5-99c' ELSE '10 99c+' END"
HBQ = "CASE WHEN hrs < 0 THEN '0 after end' WHEN hrs < 1 THEN '1 <1h' WHEN hrs < 3 THEN '2 1-3h' WHEN hrs < 6 THEN '3 3-6h' WHEN hrs < 12 THEN '4 6-12h' WHEN hrs < 24 THEN '5 12-24h' ELSE '6 >24h' END"
tot = db.execute("SELECT count(*), count(DISTINCT wallet), sum(usd), min(day), max(day) FROM F").fetchone()
print(f"##### c40 wallets: {tot[0]:,} taker fills, {tot[1]:,} wallets, ${tot[2] / 1e6:,.0f}m traded, {tot[3]} .. {tot[4]}; resolved markets only")
print(db.execute("SELECT family, count(*) AS fills, count(DISTINCT wallet) AS wallets, round(sum(usd) / 1e6, 1) AS usd_m, round(sum(pnl) / 1e3, 1) AS taker_pnl_k, round(sum(pnl) / sum(bet_usd) * 100, 2) AS taker_ret_pct, min(day) AS first, max(day) AS last FROM F GROUP BY 1 ORDER BY 1").df().to_string(index=False))
print("\ntaker_pnl = what all takers together made, held to resolution. The other side of every fill is a resting order, so makers as a group made the opposite.")
print("\n=== 1. WHERE TAKERS AS A GROUP MAKE OR LOSE MONEY: every taker fill as the bet it creates, by ladder and by the price of that bet ===")
print("ret % = P&L / dollars put up. A positive cell is one where simply taking the offer has paid; a negative one is where the resting side has been paid.")
t = db.execute(f"SELECT family, {PBQ} AS pb, long_event, sum(bet_usd) AS usd, sum(pnl) AS pnl FROM F GROUP BY 1, 2, 3").df()
for fam in ["daily touch", "daily close", "weekly touch", "monthly touch"]:
    x = t[t.family == fam].pivot_table(index="pb", columns="long_event", values=["usd", "pnl"], aggfunc="sum")
    if x.empty: continue
    o = pd.DataFrame({"it HAPPENS: $m": (x[("usd", True)] / 1e6).round(2), "ret %": (x[("pnl", True)] / x[("usd", True)] * 100).round(1), "pnl $k": (x[("pnl", True)] / 1e3).round(0), "it does NOT: $m": (x[("usd", False)] / 1e6).round(2), "ret % ": (x[("pnl", False)] / x[("usd", False)] * 100).round(1), "pnl $k ": (x[("pnl", False)] / 1e3).round(0)})
    print(f"\n-- {fam} ('happens' = the level is touched; for the close ladder = closes above the strike)"); print(o.to_string())
print("\n=== 2. THE HIGH-PRICE END BY TIME LEFT (daily ladders): bets costing 90c or more, i.e. the trades our selling rules and carry make ===")
t = db.execute(f"SELECT family, {HBQ} AS hb, CASE WHEN bet_px < 0.95 THEN '90-95c' WHEN bet_px < 0.975 THEN '95-97.5c' WHEN bet_px < 0.99 THEN '97.5-99c' ELSE '99c+' END AS pb, CASE WHEN long_event THEN 'happens' ELSE 'does not' END AS side, sum(bet_usd) AS usd, sum(pnl) AS pnl FROM F WHERE bet_px >= 0.90 AND family LIKE 'daily%' GROUP BY 1, 2, 3, 4").df()
t["ret %"] = (t.pnl / t.usd * 100).round(2); t["$m"] = (t.usd / 1e6).round(2)
for fam in ("daily touch", "daily close"):
    print(f"\n-- {fam}"); print(t[t.family == fam].pivot_table(index=["hb", "side"], columns="pb", values=["$m", "ret %"]).to_string())

db.execute("CREATE TABLE D AS SELECT wallet, day, sum(pnl) AS pnl FROM F GROUP BY 1, 2")
W = db.execute("""SELECT w.*, d.best_day, d.worst_day, d.up_days, d.t FROM
   (SELECT wallet, sum(pnl) AS pnl, sum(usd) AS usd, sum(bet_usd) AS bet_usd, count(*) AS fills, count(DISTINCT condition_id) AS markets, count(DISTINCT day) AS days, min(day) AS first, max(day) AS last FROM F GROUP BY 1) w
   JOIN (SELECT wallet, max(pnl) AS best_day, min(pnl) AS worst_day, avg(CASE WHEN pnl > 0 THEN 1.0 ELSE 0 END) * 100 AS up_days, avg(pnl) / nullif(stddev_samp(pnl), 0) * sqrt(count(*)) AS t FROM D GROUP BY 1) d USING (wallet)""").df().set_index("wallet")
W["best_share"] = (W.best_day / W.pnl * 100).where(W.pnl > 0)
print(f"\n\n=== 3. WALLETS ===\n{len(W):,} wallets; {(W.pnl > 0).mean() * 100:.0f}% ended ahead on these ladders; the top 1% by profit made ${W.pnl.nlargest(len(W) // 100).sum() / 1e6:,.1f}m, the bottom 1% lost ${-W.pnl.nsmallest(len(W) // 100).sum() / 1e6:,.1f}m; all takers together: ${W.pnl.sum() / 1e6:,.2f}m")
for lo, hi in ((1, 5), (5, 20), (20, 60), (60, 99999)):
    x = W[(W.days >= lo) & (W.days < hi)]; print(f"   active {lo}-{hi - 1 if hi < 99999 else '...'} days: {len(x):,} wallets, {(x.pnl > 0).mean() * 100:.0f}% ahead, median P&L ${x.pnl.median():,.0f}, total ${x.pnl.sum() / 1e3:,.0f}k on ${x.usd.sum() / 1e6:,.0f}m traded")
C = W[(W.days >= 30) & (W.pnl >= 5000) & (W.t >= 2) & (W.best_share <= 35)].sort_values("pnl", ascending=False)
big = W[W.pnl >= 5000]
print(f"\n{len(big)} wallets made $5,000 or more. Of those, {int((big.days < 30).sum())} traded on fewer than 30 days and {int((big.best_share > 50).sum())} owe over half of it to a single day.")
print(f"'consistent' = active on 30+ days, profit of $5,000+, daily P&L t-statistic of 2+, and no single day worth more than 35% of the profit: {len(C)} wallets, ${C.pnl.sum() / 1e6:,.2f}m between them on ${C.usd.sum() / 1e6:,.0f}m traded")
C.reset_index().to_csv(P("c40_consistent_wallets.csv"), index=False)
if len(C):
    db.execute("CREATE TABLE CW AS SELECT * FROM (VALUES " + ", ".join(f"('{w}')" for w in C.index) + ") t(wallet)")
    top = list(C.index[:a.top]); db.execute("CREATE TABLE TW AS SELECT * FROM (VALUES " + ", ".join(f"('{w}')" for w in top) + ") t(wallet)")
    X = db.execute("SELECT F.* FROM F JOIN TW USING (wallet)").df(); rows = []
    for w in top:
        x = X[X.wallet == w]; tot_ = x.bet_usd.sum(); fam = (x.groupby("family").bet_usd.sum() / tot_ * 100).sort_values(ascending=False); pf = x.groupby("family").pnl.sum().sort_values(ascending=False)
        nb = x.groupby(["condition_id", "yes"]).apply(lambda q: q[~q.buy]["size"].sum() > q[q.buy]["size"].sum() * 1.05, include_groups=False).mean() * 100
        rows.append({"wallet": w[:6] + ".." + w[-4:], "profit $": f"{x.pnl.sum():,.0f}", "put up $k": f"{tot_ / 1e3:,.0f}", "return on $ put up %": round(x.pnl.sum() / tot_ * 100, 1), "active days": x.day.nunique(), "first .. last": f"{x.day.min()} .. {x.day.max()}", "fills": len(x), "t-stat": round(W.t[w], 1), "up days %": round(W.up_days[w]),
                     "best day share %": round(W.best_share[w]), "ladders ($ share)": "; ".join(f"{k} {v:.0f}%" for k, v in fam.head(3).items()), "profit by ladder $k": "; ".join(f"{k} {v / 1e3:,.1f}" for k, v in pf.items()), "BTC % of $": round(x[x.asset == "BTC"].bet_usd.sum() / tot_ * 100),
                     "bets it does NOT happen, % of $": round(x[~x.long_event].bet_usd.sum() / tot_ * 100), "$ in bets at 90c+ %": round(x[x.bet_px >= 0.9].bet_usd.sum() / tot_ * 100), "$ in bets under 10c %": round(x[x.bet_px < 0.1].bet_usd.sum() / tot_ * 100),
                     "profit from 90c+ bets $k": round(x[x.bet_px >= 0.9].pnl.sum() / 1e3, 1), "profit from 25-90c bets $k": round(x[(x.bet_px >= 0.25) & (x.bet_px < 0.9)].pnl.sum() / 1e3, 1), "profit from bets under 25c $k": round(x[x.bet_px < 0.25].pnl.sum() / 1e3, 1),
                     "sell fills %": round((~x.buy).mean() * 100), "markets where it sold more than it bought %": round(nb), "median hours left": round(float(x.hrs.median()), 1), "median fill $": round(float(x.usd.median())), "fills per active day": round(len(x) / x.day.nunique(), 1)})
    print(f"\n-- the top {len(top)} consistent wallets by profit (taker fills only; see the limits at the top)"); PRF = pd.DataFrame(rows)
    print(PRF[["wallet", "profit $", "put up $k", "return on $ put up %", "active days", "first .. last", "fills", "fills per active day", "median fill $", "t-stat", "up days %", "best day share %", "BTC % of $"]].to_string(index=False)); print()
    print(PRF[["wallet", "bets it does NOT happen, % of $", "$ in bets at 90c+ %", "$ in bets under 10c %", "profit from 90c+ bets $k", "profit from 25-90c bets $k", "profit from bets under 25c $k", "sell fills %", "markets where it sold more than it bought %", "median hours left"]].to_string(index=False)); print()
    print(PRF[["wallet", "ladders ($ share)", "profit by ladder $k"]].to_string(index=False))
    print("\n=== 4. WHAT THE CONSISTENT WALLETS DO DIFFERENTLY: share of dollars put up and return, consistent wallets against everyone else ===")
    def cmp(col_sql, nm, where="TRUE"):
        t = db.execute(f"SELECT {col_sql} AS k, (CW.wallet IS NOT NULL) AS c, sum(bet_usd) AS usd, sum(pnl) AS pnl FROM F LEFT JOIN CW USING (wallet) WHERE {where} GROUP BY 1, 2").df()
        x = t.pivot_table(index="k", columns="c", values=["usd", "pnl"], aggfunc="sum").fillna(0)
        o = pd.DataFrame({"consistent: % of $": (x[("usd", True)] / x[("usd", True)].sum() * 100).round(1), "consistent: ret %": (x[("pnl", True)] / x[("usd", True)] * 100).round(1), "consistent: pnl $k": (x[("pnl", True)] / 1e3).round(0),
                          "everyone else: % of $": (x[("usd", False)] / x[("usd", False)].sum() * 100).round(1), "everyone else: ret %": (x[("pnl", False)] / x[("usd", False)] * 100).round(1), "everyone else: pnl $k": (x[("pnl", False)] / 1e3).round(0)})
        print(f"-- by {nm}"); print(o.to_string())
    cmp("family", "ladder"); cmp("asset", "asset"); cmp(PBQ, "price of the bet"); cmp("CASE WHEN long_event THEN 'it happens' ELSE 'it does not' END", "side")
    cmp(HBQ, "time left, daily touch ladder", "family = 'daily touch'"); cmp(HBQ, "time left, daily close ladder", "family = 'daily close'")
    cmp(PBQ + " || CASE WHEN long_event THEN ' happens' ELSE ' does not' END", "price and side, daily touch ladder", "family = 'daily touch'")
    cmp(PBQ + " || CASE WHEN long_event THEN ' happens' ELSE ' does not' END", "price and side, daily close ladder", "family = 'daily close'")
db.close()
for f_ in os.listdir(tmp): os.remove(os.path.join(tmp, f_))
os.rmdir(tmp)
