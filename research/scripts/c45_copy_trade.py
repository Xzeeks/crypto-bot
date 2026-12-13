#!/usr/bin/env python3
"""c45_copy_trade.py — would copying a profitable wallet's ladder trades have made money? (asked 2026-12-13)

    python research/scripts/c45_copy_trade.py [--data-dir research/data] [--wallets 0x...,0x...] > research/data/c45_copy_trade.txt

A wallet's fills are public within seconds, so its trades can be followed. This replays that on the taker fills already pulled for the
BTC/ETH daily, weekly and monthly ladders. Each of the wallet's fills is read as a bet (buying a token, or selling one = buying the
opposite token at 1 - price). The copier buys the same token LATER, at the price of the first purchase anyone else made of that token
at least D seconds after the wallet's fill (a real print at the offer; if nobody bought it within --max-wait hours, no copy).
  1. EVERY FILL copied dollar for dollar: what the copier pays against what the wallet paid, and the copier's return, by delay.
  2. A PRACTICAL VERSION: one $50 bet per level and side per day, placed after the wallet's first fill there that day, held to the end
     (the wallet's later exits are not followed).
Returns are P&L / dollars put up, held to resolution, before fees. Default wallets: the taker-only wallets from c44 that are verified
profitable on the ladders. This is one period (a falling market) and a handful of wallets chosen BECAUSE they did well: it shows whether
their edge survives the delay, not whether they will keep having one.
"""
import argparse, csv, os, tempfile
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--wallets", default=""); ap.add_argument("--max-wait", type=float, default=6); ap.add_argument("--stake", type=float, default=50)
a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n)
if a.wallets: WL = [w.strip().lower() for w in a.wallets.split(",") if w.strip()]
else:
    v = pd.read_csv(P("c44_wallet_verify.csv")); full = {r["wallet"][:6] + ".." + r["wallet"][-4:]: r["wallet"] for r in csv.DictReader(open(P("c40_consistent_wallets.csv")))}
    lc = [c for c in v.columns if c.startswith("ladders $k since")][0]; v = v[(v.group == "consistent") & (v[lc] >= 20) & (v["resting share of fills, 45d %"].fillna(0) <= 25)].sort_values(lc, ascending=False)
    WL = [full[w] for w in v.wallet if w in full]
tmp = tempfile.mkdtemp(prefix="c45_"); db = duckdb.connect(os.path.join(tmp, "w.duckdb")); db.execute("SET memory_limit='2800MB'"); db.execute(f"SET temp_directory='{tmp}'"); db.execute("SET threads=2"); db.execute("SET preserve_insertion_order=false")
SRC = [("eth_above", "daily close"), ("btc_above", "daily close"), ("eth_hit", "daily touch"), ("btc_hit", "daily touch"), ("eth_hit_weekly", "weekly touch"), ("btc_hit_weekly", "weekly touch"), ("eth_hit_monthly", "monthly touch"), ("btc_hit_monthly", "monthly touch")]
wl_sql = ", ".join(f"'{w}'" for w in WL); first = True
for n, fam in SRC:
    if not os.path.exists(P(n + ".duckdb")): continue
    db.execute(f"ATTACH '{P(n + '.duckdb')}' AS s (READ_ONLY)"); mc = [c[0] for c in db.execute("describe s.markets").fetchall()]; end = "resolve_ts" if "resolve_ts" in mc else "window_end"
    db.execute(("CREATE TABLE M AS " if first else "INSERT INTO M ") + f"SELECT condition_id, CAST(yes_token AS VARCHAR) AS yes_token, CAST(no_token AS VARCHAR) AS no_token, CAST(outcome AS DOUBLE) AS outcome, CAST({end} AS BIGINT) AS end_ts, '{fam}' AS family, '{n[:3].upper()}' AS asset FROM s.markets WHERE outcome IS NOT NULL")
    # the wallets' fills, as bets on a target token
    db.execute(("CREATE TABLE W AS " if first else "INSERT INTO W ") + f"""SELECT f.wallet, f.condition_id, CAST(f.ts AS BIGINT) AS ts, CAST(f.size AS DOUBLE) AS size,
          CASE WHEN upper(f.side) = 'BUY' THEN CAST(f.token AS VARCHAR) WHEN CAST(f.token AS VARCHAR) = CAST(m.yes_token AS VARCHAR) THEN CAST(m.no_token AS VARCHAR) ELSE CAST(m.yes_token AS VARCHAR) END AS tok,
          CASE WHEN upper(f.side) = 'BUY' THEN CAST(f.price AS DOUBLE) ELSE 1 - CAST(f.price AS DOUBLE) END AS px, upper(f.side) = 'BUY' AS was_buy
          FROM s.fills f JOIN s.markets m USING (condition_id) WHERE m.outcome IS NOT NULL AND f.wallet IN ({wl_sql}) AND f.price > 0 AND f.price < 1 AND f.size > 0""")
    # everyone else's purchases, kept only for tokens the wallets bet on
    db.execute(("CREATE TABLE O AS " if first else "INSERT INTO O ") + f"SELECT CAST(f.token AS VARCHAR) AS tok, CAST(f.ts AS BIGINT) AS ts, CAST(f.price AS DOUBLE) AS price FROM s.fills f WHERE upper(f.side) = 'BUY' AND f.wallet NOT IN ({wl_sql}) AND f.price > 0 AND f.price < 1 AND f.condition_id IN (SELECT DISTINCT condition_id FROM s.fills WHERE wallet IN ({wl_sql}))")
    db.execute("DETACH s"); first = False
db.execute("CREATE TABLE B AS SELECT w.*, m.family, m.asset, m.end_ts, CASE WHEN w.tok = m.yes_token THEN m.outcome ELSE 1 - m.outcome END AS payoff, strftime(to_timestamp(w.ts) AT TIME ZONE 'America/New_York', '%Y-%m') AS month, strftime(to_timestamp(w.ts) AT TIME ZONE 'America/New_York', '%Y-%m-%d') AS day FROM W w JOIN M m USING (condition_id)")
print(f"##### c45 copy-trade replay: {len(WL)} wallets, their taker fills on the BTC/ETH ladders; a copy needs someone else to have bought the same token within {a.max_wait:g}h after the delay")
DEL = [(10, "10 s"), (60, "1 min"), (300, "5 min"), (1800, "30 min"), (7200, "2 h")]
for w in WL:
    nm = w[:6] + ".." + w[-4:]; own = db.execute("SELECT count(*), sum(px * size), sum(size * (payoff - px)), count(DISTINCT condition_id), min(day), max(day) FROM B WHERE wallet = ?", [w]).fetchone()
    if not own[0]: continue
    print(f"\n================ {nm}: {own[0]:,} fills on {own[3]:,} levels, {own[4]} .. {own[5]}; ${own[1] / 1e6:,.2f}m put up, own result ${own[2] / 1e3:,.0f}k = {own[2] / own[1] * 100:+.1f}% ================")
    rows = []; keep = {}
    for d, lab in DEL:
        x = db.execute(f"""SELECT b.family, b.month, b.day, b.condition_id, b.tok, b.ts, b.size, b.px, b.payoff, b.end_ts, o.price AS cpx, o.ts AS cts FROM (SELECT * FROM B WHERE wallet = ?) b
                           ASOF LEFT JOIN O o ON b.tok = o.tok AND o.ts >= b.ts + {d}""", [w]).df()
        ok = x.cpx.notna() & (x.cts <= x.ts + d + a.max_wait * 3600) & (x.cts < x.end_ts); y = x[ok].copy(); y["cusd"] = y.cpx * y["size"]; y["cpnl"] = y["size"] * (y.payoff - y.cpx); y["ousd"] = y.px * y["size"]; y["opnl"] = y["size"] * (y.payoff - y.px)
        rows.append({"copy delay": lab, "fills copied %": round(ok.mean() * 100), "$ copied %": round(y.ousd.sum() / (x.px * x["size"]).sum() * 100), "wallet paid (avg)": round(y.ousd.sum() / y["size"].sum(), 4), "copier paid (avg)": round(y.cusd.sum() / y["size"].sum(), 4),
                     "median wait for a print, min": round(float(((y.cts - y.ts - d) / 60).median()), 1), "wallet's return on those %": round(y.opnl.sum() / y.ousd.sum() * 100, 1), "COPIER'S RETURN %": round(y.cpnl.sum() / y.cusd.sum() * 100, 1),
                     "copier P&L per $1m of the wallet's stake, $k": round(y.cpnl.sum() / y.ousd.sum() * 1000, 1)}); keep[d] = y
    print("-- 1. every fill copied dollar for dollar"); print(pd.DataFrame(rows).to_string(index=False))
    y = keep[300]; fm = y.groupby("family").agg(usd=("cusd", "sum"), pnl=("cpnl", "sum"), own=("opnl", "sum"), ousd=("ousd", "sum")); print("   at a 5-minute delay, by ladder (copier's return % | wallet's own %): " + "; ".join(f"{k}: {r.pnl / r.usd * 100:+.1f} | {r.own / r.ousd * 100:+.1f}" for k, r in fm.iterrows()))
    mm = y.groupby("month").agg(usd=("cusd", "sum"), pnl=("cpnl", "sum")); print(f"   at a 5-minute delay, by month: copier ahead in {(mm.pnl > 0).sum()} of {len(mm)} months; " + "; ".join(f"{k}: {r.pnl / r.usd * 100:+.0f}%" for k, r in mm.iterrows()))
    pb = y.groupby(pd.cut(y.px, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97, 1.0]), observed=True).agg(usd=("cusd", "sum"), pnl=("cpnl", "sum"), own=("opnl", "sum"), ousd=("ousd", "sum")); print("   at a 5-minute delay, by the wallet's price (copier % | wallet %): " + "; ".join(f"{k}: {r.pnl / r.usd * 100:+.1f} | {r.own / r.ousd * 100:+.1f}" for k, r in pb.iterrows()))
    rows = []
    for d, lab in ((60, "1 min"), (300, "5 min"), (1800, "30 min")):
        y = keep[d].sort_values("ts").groupby(["condition_id", "tok", "day"], as_index=False).first(); y["net"] = a.stake * (y.payoff / y.cpx - 1); dd = y.groupby("day").net.sum(); mm = y.groupby("month").net.sum(); eq = dd.sort_index().cumsum()
        rows.append({"copy delay": lab, "bets": len(y), "wins": int((y.payoff == 1).sum()), "avg price": round(y.cpx.mean(), 3), "staked $": round(len(y) * a.stake), "net $": round(y.net.sum()), "return %": round(y.net.sum() / (len(y) * a.stake) * 100, 1), "days": len(dd), "bets per day": round(len(y) / len(dd), 1),
                     "months ahead": f"{(mm > 0).sum()} of {len(mm)}", "worst month $": round(mm.min()), "worst day $": round(dd.min()), "largest fall from peak $": round((eq - eq.cummax()).min()), "most open on a day $": round(y.groupby("day").size().max() * a.stake)})
    print(f"-- 2. practical version: one ${a.stake:g} bet per level and side per day after the wallet's first fill there, held to the end"); print(pd.DataFrame(rows).to_string(index=False))
    y = keep[300].sort_values("ts").groupby(["condition_id", "tok", "day"], as_index=False).first(); y["net"] = a.stake * (y.payoff / y.cpx - 1)
    print("   5-minute delay, by ladder: " + "; ".join(f"{k}: {len(q)} bets, {q.net.sum() / (len(q) * a.stake) * 100:+.1f}%" for k, q in y.groupby("family")) + ";  by month: " + "; ".join(f"{k}: {q.net.sum():+,.0f}" for k, q in y.groupby("month")))
db.close()
for f_ in os.listdir(tmp): os.remove(os.path.join(tmp, f_))
os.rmdir(tmp)
