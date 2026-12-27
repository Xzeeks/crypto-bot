#!/usr/bin/env python3
"""c74_shared_wallet.py — how often does one wallet run out of cash with both live traders on it? (asked 2026-12-27)
    python research/scripts/c11_shadow_review.py research/data/books.sqlite --data-dir <scratch> --day-moves-from 2026-11-15   (Sunday 2.9 on every past Sunday)
    copy its c11_trades.pkl and c11_second.pkl to research/data/c74_in/, then:  python research/scripts/c74_shared_wallet.py > research/data/c74_shared_wallet.txt
Replays the 'hit' trader (firsts and second trades; a quarter of free cash + its own open trades, at most $50, at least $5) and the 4-hour trader ($10) in time order against
one wallet. The wallet's total is held level (no profits, losses, deposits or manual trades), so the table answers 'at THIS size', not how it grows. Nobody trades past the free cash:
a trade is missed when its full size is not free at the moment it first qualifies (live, it keeps trying while it still qualifies, so this slightly overstates misses).
Cash comes back only when a win is claimed. Every trade in the shadow record is assumed offered and filled; the last look and unfilled orders would lower the demand."""
import math, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); NY = ZoneInfo("America/New_York"); HK = ZoneInfo("Asia/Hong_Kong"); D = "research/data/"
S = pd.read_pickle(D + "c74_in/c11_trades.pkl"); S = S[(S.strategy == "v1m") & S.code.isin(["sellDn", "sellUp"])].copy(); X = pd.read_pickle(D + "c74_in/c11_second.pkl"); U = pd.read_pickle(D + "c62_updown_paper.pkl")
def when(ev, en): return datetime.strptime(ev[:4] + "-" + en, "%Y-%m-%d %H:%M").replace(tzinfo=NY).timestamp()
S["ts"] = [when(a, b) for a, b in zip(S.event, S.entry)]; X["ts"] = [when(a, b) for a, b in zip(X.event, X.entry)]; S = S.sort_values("ts").groupby(["cell", "event"], as_index=False).first(); keys = set(zip(S.cell, S.event)); X = X[[k in keys for k in zip(X.cell, X.event)]]
end = lambda e: (datetime.fromisoformat(e).replace(tzinfo=NY) + timedelta(days=1)).timestamp() + 120
U["t1"] = [datetime.fromisoformat(f"{d}T{w}").replace(tzinfo=NY).timestamp() + 14400 for d, w in zip(U.day, U.window)]; U["ts"] = U.t1 - U.left * 60
E = [("first", r.ts, end(r.event), r.vwap, r.usd, r.event) for r in S.itertuples()] + [("second", r.ts, end(r.event), r.vwap, r.usd, r.event) for r in X.itertuples()] + [("4-hour", r.ts, r.t1 + 180, r.price, 1e9, r.day) for r in U.itertuples()]
lo, hi = max(S.ts.min(), U.ts.min()), min(S.ts.max(), U.ts.max()); E = sorted([e for e in E if lo - 3600 * 12 <= e[1] <= hi + 86400], key=lambda e: e[1]); days = (hi - lo) / 86400
print(f"##### c74 shared wallet, {datetime.fromtimestamp(lo, NY):%Y-%m-%d} .. {datetime.fromtimestamp(hi, NY):%Y-%m-%d} ({days:.0f} days): " + ", ".join(f"{sum(e[0] == k for e in E)} {k}" for k in ("first", "second", "4-hour")) + " trades offered")
def claim(ts, mode):
    if mode == "at once": return ts + 900
    if "," in mode: return min(claim(ts, m) for m in mode.split(","))
    h = float(mode); d = datetime.fromtimestamp(ts, HK); c = d.replace(hour=int(h), minute=int(h % 1 * 60), second=0); c = c if c > d else c + timedelta(days=1); return c.timestamp()
def sim(W, mode="at once", share=1.0, slots=4, ud=10.0, kinds=("first", "second", "4-hour"), cap=50.0):
    out = []; op = []; low = W
    for k, ts, te, px, depth, ev in E:
        if k not in kinds: continue
        op = [o for o in op if o[0] > ts]; free = W - sum(o[2] for o in op); own = sum(o[2] for o in op if o[1] != "4-hour" and o[3] > ts)      # own = the hit trader's trades not yet settled; settled but unclaimed money is in neither figure
        if k == "4-hour": need = ud
        else:
            need = min(cap, math.floor(.995 * share * (free + own) / slots * 100) / 100, depth)
            if need < 5: out.append((k, ts, "too small", need, ev)); continue
        if need * 1.002 > free + 1e-9: out.append((k, ts, "no cash", need, ev)); continue
        op.append((claim(te, mode), k, need, te)); low = min(low, free - need); out.append((k, ts, "ok", need, ev))
    return pd.DataFrame(out, columns=["kind", "ts", "res", "size", "ev"])
def row(lab, r):
    o = {"case": lab}
    for k in ("first", "second", "4-hour"): x = r[r.kind == k]; o[f"{k}: missed"] = f"{(x.res != 'ok').sum()}/{len(x)}" if len(x) else "-"
    f = r[(r.kind != "4-hour") & (r.res == "ok")]; o["all missed %"] = round((r.res != "ok").mean() * 100); o["days with a miss"] = r[r.res != "ok"].ev.nunique(); o["avg hit size $"] = round(f["size"].mean(), 1) if len(f) else 0; o["put to work $ a day"] = round(r[r.res == "ok"]["size"].sum() / days); return o
WS = (20, 30, 40, 60, 80, 100, 150, 200, 220, 250, 300, 350, 400, 450)
for m, t in (("at once", "winnings claimed within 15 minutes"), ("13.5", "winnings claimed once a day at 13:30 Hong Kong (just after the hit trades settle)"), ("9", "winnings claimed once a day at 09:00 Hong Kong"), ("0.5", "winnings claimed once a day at 00:30 Hong Kong (bedtime)"), ("13.5,0.5", "winnings claimed twice a day, 13:30 and 00:30 Hong Kong")): print(f"\n=== {t} ==="); print(pd.DataFrame([row(f"${w}", sim(w, m)) for w in WS]).to_string(index=False))
print("\n=== who takes whose cash: at $100 and $200, claimed at once ===")
for w in (100, 200): print(pd.DataFrame([row(f"${w}: both", sim(w)), row(f"${w}: hit trader alone", sim(w, kinds=("first", "second"))), row(f"${w}: 4-hour alone", sim(w, kinds=("4-hour",)))]).to_string(index=False))
print("\n=== alternatives, claimed at once ===")
for w in (60, 100, 150, 200): print(pd.DataFrame([row(f"${w}: {n}", sim(w, **k)) for n, k in (("now (quarters)", {}), ("quarters of 90%", dict(share=.9)), ("quarters of 80%", dict(share=.8)), ("fifths", dict(slots=5)), ("sixths", dict(slots=6)))]).to_string(index=False))
print("\n=== when the 4-hour trades come, and how busy it gets (every trade taken) ==="); u = pd.Series([datetime.fromtimestamp(e[1], HK).hour for e in E if e[0] == "4-hour"]); print("   4-hour trades by window (New York start): " + ", ".join(f"{k} {v}" for k, v in U[(U.ts >= lo)].window.value_counts().sort_index().items()))
pk = {}
for k, ts, te, px, dp, ev in E: n = [e for e in E if e[1] <= ts < e[2]]; d = datetime.fromtimestamp(ts, NY).date(); pk[d] = max(pk.get(d, (0, 0)), (len(n), sum(e[0] == "4-hour" for e in n)))
q = pd.Series([v[0] for v in pk.values()]); print("   most trades open at once on a day: " + ", ".join(f"{k} trades on {v} days" for k, v in q.value_counts().sort_index().items()) + f"; quiet days {int(days) - len(q)}")
pd.set_option("display.max_rows", 500); r = sim(200); print("\n   misses at $200, claimed at once:"); m = r[r.res != "ok"]; print(m.assign(ny=[datetime.fromtimestamp(t, NY).strftime("%m-%d %H:%M") for t in m.ts])[["ny", "kind", "res", "size"]].to_string(index=False) if len(m) else "   none")
