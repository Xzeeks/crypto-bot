#!/usr/bin/env python3
"""c54_live_vs_shadow.py — what the live trader did against what its rule offered, trade by trade (added 2026-12-18).

    python research/scripts/c54_live_vs_shadow.py [--since 2026-12-13] > research/data/c54_live_vs_shadow.txt

Reads the copy of the trader's ledger (research/data/trader.sqlite) and the shadow review's trades (c11_trades.pkl, strategy v1m = the live rule;
run c11 first). The live trader takes one level per rule, asset and day, so the shadow's FIRST trade of each rule, asset and day is the yardstick.
  1. every trade the rule offered since --since: traded live (with the live fill) or missed, and why
  2. totals: taken, missed by reason, and what the misses would have made at the size live was trading that day
  3. what the trader itself reported: MISSED and SECOND TRADE (report only) events, each with its result where the shadow knows it
"""
import argparse, json, os, sqlite3
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--since", default="2026-12-13"); a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n)
if not (os.path.exists(P("trader.sqlite")) and os.path.exists(P("c11_trades.pkl"))): print("needs research/data/trader.sqlite and c11_trades.pkl"); raise SystemExit(0)
c = sqlite3.connect(f"file:{P('trader.sqlite')}?mode=ro", uri=True); SH = {"bitcoin": "BTC", "ethereum": "ETH"}
L = pd.read_sql("SELECT code, asset, event_date AS event, direction, strike, cost, shares, avg_px, outcome, pnl, COALESCE(note, '') AS note FROM positions WHERE mode='live' ORDER BY entry_ts, id", c)
L["cell"] = L.asset.map(SH) + " " + L.code; L["market"] = [f"{d}{k:g}" for d, k in zip(L.direction, L.strike)]
T = pd.read_pickle(P("c11_trades.pkl")); ALLS = T[T.strategy == "v1m"].copy(); S = ALLS[ALLS.code.isin(["sellUp", "sellDn"]) & (ALLS.event >= a.since)].sort_values("entry").groupby(["cell", "event"], as_index=False).first(); S["ret"] = S.pnl / S.usd
ev = pd.read_sql("SELECT ts, kind, detail FROM events WHERE kind IN ('missed', 'second_seen', 'last_look_stop')", c); E = pd.DataFrame([dict(ts=t, kind=k, **json.loads(d)) for t, k, d in zip(ev.ts, ev.kind, ev.detail)]) if len(ev) else pd.DataFrame(columns=["ts", "kind", "cell", "event_date", "direction", "strike", "why", "price", "moves", "hours"])
why_ev = {(r.cell, r.event_date): ("last look: " if r.kind == "last_look_stop" else "") + str(r.why) for r in E[E.kind.isin(["missed", "last_look_stop"])].itertuples()} if len(E) else {}
allv = L[L.cost > 0].copy(); allv["nth"] = allv.groupby(["cell", "event"]).cumcount() + 1; live = allv[allv.nth == 1]; seconds = allv[allv.nth > 1]; rej = L[L.cost == 0].groupby(["cell", "event"]).note.first().to_dict()
m = S.merge(live[["cell", "event", "market", "cost", "avg_px", "pnl"]].rename(columns={"market": "live_market", "cost": "live_cost", "avg_px": "live_px", "pnl": "live_pnl"}), on=["cell", "event"], how="left")
def why(r):
    if pd.notna(r.live_cost): return "TRADED" + ("" if r.live_market == r.market else " (another level)")
    k = (r.cell, r.event)
    if k in why_ev: return "missed: " + why_ev[k]
    n = rej.get(k, "")
    if "POLY_1271" in n: return "missed: signing fault"
    if "balance" in n: return "missed: order bounced, not enough cash"
    if n: return "missed: " + n[:50]
    return "missed: no record (trader not live, blocked before 2026-12-18, or price moved)"
m["status"] = m.apply(why, axis=1) if len(m) else []
print(f"##### c54 live trader against its rule since {a.since}")
print("\n=== 1. every trade the live rule offered (shadow, first per rule, asset and day) ===")
if m.empty: print("none yet")
else:
    print(m.assign(shadow_ret=(m.ret * 100).round(2))[["event", "cell", "market", "entry", "vwap", "win", "shadow_ret", "status", "live_cost", "live_px", "live_pnl"]].rename(columns={"vwap": "shadow_px", "shadow_ret": "shadow_ret_%"}).sort_values(["event", "entry"]).round(4).to_string(index=False))
    tk = m[m.status.str.startswith("TRADED")]; ms = m[~m.status.str.startswith("TRADED")]; size = live.groupby("event").cost.mean(); typ = live.cost.mean() if len(live) else 0.0
    est = sum((size.get(r.event, typ) or 0) * r.ret for r in ms.dropna(subset=["ret"]).itertuples())
    print(f"\n=== 2. totals ===\noffered {len(m)}; traded {len(tk)} ({int((tk.win == 0).sum())} lost), live net ${tk.live_pnl.sum():+.2f} on ${tk.live_cost.sum():.2f}; missed {len(ms)} ({int((ms.win == 0).sum())} of them lost, {int(ms.win.isna().sum())} not settled yet)")
    if len(ms): print(ms.groupby("status").agg(trades=("win", "size"), won=("win", lambda s: int((s == 1).sum())), lost=("win", lambda s: int((s == 0).sum()))).to_string()); print(f"what the settled misses would have made at the size live was trading that day (or its average size): about ${est:+.2f}")
    extra = live.merge(S[["cell", "event"]], on=["cell", "event"], how="left", indicator=True); extra = extra[extra._merge == "left_only"]
    if len(extra): print("\nlive trades with no shadow trade on that rule, asset and day (check these):"); print(extra[["event", "cell", "market", "cost", "avg_px", "pnl"]].to_string(index=False))
print("\n=== 2b. live SECOND trades (a second level on a rule, asset and day; live since 2026-12-21) ===")
if seconds.empty: print("none yet")
else:
    first_mkt = live.set_index(["cell", "event"]).market.to_dict(); x = seconds.assign(first=[first_mkt.get((r.cell, r.event)) for r in seconds.itertuples()], result=seconds.outcome.map({1: "won", 0: "LOST"}).fillna("open"))
    x["kind"] = ["nearer than the first" if ((float(m[1:]) < float(str(f)[1:])) == (m[0] == "↑")) else "further than the first" for m, f in zip(x.market, x["first"])]
    print(x[["event", "cell", "first", "market", "kind", "cost", "avg_px", "result", "pnl"]].round(4).to_string(index=False)); print(f"second trades: {len(x)}; lost {int((x.outcome == 0).sum())}; net ${x.pnl.sum():+.2f} on ${x.cost.sum():.2f}")
    print(x.groupby("kind").agg(trades=("cost", "size"), lost=("outcome", lambda s_: int((s_ == 0).sum())), net=("pnl", "sum")).round(2).to_string())
print("\n=== 3. what the trader reported in Lark ===")
if E.empty: print("no MISSED or SECOND TRADE events logged yet")
else:
    E["market"] = [f"{d}{k:g}" for d, k in zip(E.direction, E.strike)]; res = {(r.cell, r.event, r.market): r.win for r in T[T.strategy.isin(["v1m", "v1", "none"])].itertuples()}
    E["result"] = [{1: "won", 0: "LOST"}.get(res.get((r.cell, r.event_date, r.market)), "not known yet") for r in E.itertuples()]
    print(E[["ts", "kind", "cell", "event_date", "market", "price", "moves", "hours", "why", "result"]].fillna("").to_string(index=False))
