#!/usr/bin/env python3
"""c44_wallet_verify.py — Polymarket's own record for the wallets picked out by c40/c41 (pulled by c42), against the taker-only estimates.

    python research/scripts/c44_wallet_verify.py [--data-dir research/data] > research/data/c44_wallet_verify.txt

For each wallet in <data-dir>/wallets/*.json.gz:
  * Polymarket's all-time figures (profit, volume, trades, fees and rebates);
  * every position's total profit (realised + unrealised, resting-order fills included), sorted into market families by the event's slug:
    the four BTC/ETH ladders we study, other crypto price markets, and everything else;
  * the ladders' profit since 2025-09 next to c40's taker-only estimate for the same wallet;
  * the share of its last 45 days of fills that were resting (maker) orders: (all fills - taker fills) / all fills.
Then, across the consistent wallets: which market families their profit comes from, to see what else they trade.
Positions come from the Data API as it stood at the pull; a wallet's position list can be cut off at the pull's page limit (noted per wallet).
"""
import argparse, csv, glob, gzip, json, os, re
from collections import defaultdict
import pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 70)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--since", default="2025-09-01"); a = ap.parse_args()
P = lambda n: os.path.join(a.data_dir, n)
EST = {r["wallet"].lower(): float(r["pnl"]) for r in csv.DictReader(open(P("c40_consistent_wallets.csv")))} if os.path.exists(P("c40_consistent_wallets.csv")) else {}
MON = r"(january|february|march|april|may|june|july|august|september|october|november|december)"
def family(slug, title=""):
    s = (slug or "").lower(); t = (title or "").lower()
    m = re.match(r"what-price-will-(bitcoin|ethereum)-hit-(.*)", s)
    if m:
        r_ = m.group(2)
        if r_.startswith("on-"): return "daily touch ladder"
        if r_.startswith("in-"): return "monthly touch ladder"
        if r_.startswith("before-") or r_.startswith("by-"): return "other crypto markets"           # yearly / open-dated touch ladders: not one of the four ladders studied
        return "weekly touch ladder"
    if re.match(r"(bitcoin|ethereum)-above-on-", s) or re.match(r"(bitcoin|ethereum)-price-on-", s): return "daily close ladder"
    if re.search(r"(bitcoin|btc|ethereum|eth|solana|sol|xrp|dogecoin|doge|crypto|hype|bnb)", s): return "other crypto markets"
    return "non-crypto markets"
def pattern(slug):
    s = re.sub(MON, "M", (slug or "").lower()); s = re.sub(r"\\d+(pt\\d+)?k?", "N", s); s = re.sub(r"\\b(am|pm|et|utc)\\b", "", s); s = re.sub(r"(-N|-M)+", "-#", s); return re.sub(r"-+", "-", s).strip("-")[:60]
rows = []; FAM = defaultdict(lambda: defaultdict(float)); PAT = defaultdict(lambda: [0.0, 0, set()]); src = {}
for fp in sorted(glob.glob(P("wallets/*.json.gz"))):
    r = json.load(gzip.open(fp)); w = r["wallet"]; src[w] = r.get("source"); st = (r.get("stats") or {}).get("data") or {}; at = st.get("all_time_pnl") or {}
    fam = defaultdict(float); famn = defaultdict(int); lad_since = 0.0; npos = 0
    for status, ps in r["positions"].items():
        for p in ps:
            f = family(p.get("event_slug") or p.get("slug"), p.get("title")); v = float(p.get("total_pnl") or 0.0); fam[f] += v; famn[f] += 1; npos += 1
            if "ladder" in f and (p.get("end_date") or "9999") >= a.since: lad_since += v
            if r.get("source") == "consistent":
                FAM[f][w] += v; k = (f, pattern(p.get("event_slug") or p.get("slug"))); PAT[k][0] += v; PAT[k][1] += 1; PAT[k][2].add(w)
    tk, al = r["trades"].get("taker") or [], r["trades"].get("all") or []; usd = lambda x: sum(float(t.get("size") or 0) * float(t.get("price") or 0) for t in x)
    cut = any("stopped" in str(v) for v in (r.get("notes") or {}).values())
    rows.append({"wallet": w[:6] + ".." + w[-4:], "group": r.get("source"), "all-time profit $": round(at.get("realized_pnl") or 0), "volume $m": round((at.get("volume_usdc") or 0) / 1e6, 1), "trades": at.get("trade_count"), "fees paid $k": round(-(at.get("fees_paid") or 0) / 1e3, 1),
                 "rebates+rewards $k": round(((at.get("maker_rebate") or 0) + (at.get("taker_rebate") or 0) + (at.get("reward_income") or 0)) / 1e3, 1), "positions": npos,
                 "ladders $k (all time)": round(sum(v for k, v in fam.items() if "ladder" in k) / 1e3, 1), f"ladders $k since {a.since[:7]}": round(lad_since / 1e3, 1), "c40 taker-only estimate $k": round(EST[w] / 1e3, 1) if w in EST else None,
                 "other crypto $k": round(fam["other crypto markets"] / 1e3, 1), "non-crypto $k": round(fam["non-crypto markets"] / 1e3, 1), "positions' total $k": round(sum(fam.values()) / 1e3, 1),
                 "resting share of fills, 45d %": round((len(al) - len(tk)) / len(al) * 100) if al and not cut else None, "resting share of $, 45d %": round((usd(al) - usd(tk)) / usd(al) * 100) if al and usd(al) > 0 and not cut else None, "fills 45d": len(al), "note": "trade pull cut off" if cut else ""})
R = pd.DataFrame(rows); C = R[R.group == "consistent"].sort_values("all-time profit $", ascending=False); T = R[R.group != "consistent"].sort_values("all-time profit $", ascending=False)
print(f"##### c44: Polymarket's own record for {len(R)} wallets ({len(C)} 'consistent' from c40, {len(T)} post-touch from c41)")
print("\n=== 1. the consistent wallets: Polymarket's all-time figures (all markets, resting orders included) ===")
print(C[["wallet", "all-time profit $", "volume $m", "trades", "fees paid $k", "rebates+rewards $k", "positions", "resting share of fills, 45d %", "resting share of $, 45d %", "fills 45d"]].to_string(index=False))
print(f"\nall {len(C)} together: all-time profit ${C['all-time profit $'].sum():,.0f} on ${C['volume $m'].sum():,.0f}m; in profit all-time: {(C['all-time profit $'] > 0).sum()} of {len(C)}")
print("\n=== 2. where that profit comes from: every position's total profit by market family ($k), and the ladders against c40's taker-only estimate ===")
lc = f"ladders $k since {a.since[:7]}"
print(C[["wallet", "ladders $k (all time)", lc, "c40 taker-only estimate $k", "other crypto $k", "non-crypto $k", "positions' total $k", "all-time profit $"]].to_string(index=False))
x = C.dropna(subset=["c40 taker-only estimate $k"]); same = ((x[lc] > 0) == (x["c40 taker-only estimate $k"] > 0)).sum()
print(f"\nladders since {a.since[:7]}: Polymarket's figure ${x[lc].sum():,.0f}k against the taker-only estimate ${x['c40 taker-only estimate $k'].sum():,.0f}k; same sign for {same} of {len(x)} wallets; "
      f"within a factor of two for {int(((x[lc] / x['c40 taker-only estimate $k']).between(0.5, 2)).sum())}; Polymarket's figure is lower than half the estimate, or negative, for {int((x[lc] < 0.5 * x['c40 taker-only estimate $k']).sum())}")
tot = {f: sum(v.values()) for f, v in FAM.items()}; print("\nthe consistent wallets' position profit by family: " + "; ".join(f"{f}: ${v / 1e3:,.0f}k ({sum(1 for z in FAM[f].values() if z > 0)} of {len(FAM[f])} wallets ahead)" for f, v in sorted(tot.items(), key=lambda z: -z[1])))
print("\n=== 3. WHAT ELSE THE CONSISTENT WALLETS TRADE: market types (event names with dates and numbers removed) by their combined profit ===")
pt = pd.DataFrame([{"family": k[0], "market type": k[1], "profit $k": round(v[0] / 1e3, 1), "positions": v[1], "wallets": len(v[2])} for k, v in PAT.items()])
for f in ("other crypto markets", "non-crypto markets"):
    y = pt[pt.family == f].sort_values("profit $k", ascending=False); print(f"-- {f}: best 14 and worst 6 market types"); print(pd.concat([y.head(14), y.tail(6)]).drop(columns="family").to_string(index=False))
print("\n=== 4. the post-touch wallets (c41) ===")
print(T[["wallet", "all-time profit $", "volume $m", "trades", "fees paid $k", "rebates+rewards $k", "ladders $k (all time)", "other crypto $k", "non-crypto $k", "resting share of fills, 45d %", "note"]].to_string(index=False))
R.to_csv(P("c44_wallet_verify.csv"), index=False)
