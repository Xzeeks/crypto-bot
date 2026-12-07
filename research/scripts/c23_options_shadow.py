#!/usr/bin/env python3
"""c23_options_shadow.py — the options check as a shadow candidate on the touch ladder (rules frozen 2026-11-29).

    python research/scripts/c21_deribit_backfill.py --asset BTC && python research/scripts/c21_deribit_backfill.py --asset ETH   # refresh option trades first
    bash deploy/pull_deribit.sh                                                                                                  # and the live quotes
    python research/scripts/c23_options_shadow.py research/data/books.sqlite [--data-dir research/data]

c22 found that on the touch ladder, when Deribit options disagree with Polymarket, about half the gap is real (and that on the
close ladder the gap is noise — so the carry rule is not touched here). Two candidates follow from it, both entered as a taker
against the logged book exactly like c11 section 7 (first qualifying snapshot per market, walk the book, taker fee):

  SELL rules with an options check (sell downside: No on ↓ barriers 4-7% below, 2-6h left; sell upside: No on ↑ barriers 3-7%
  above, 3-9h left; No <= 0.975; $ cap per rule per event-day):
      none      the rule with no filter                          v1        filter v1 (the 24h-move rules of 2026-11-26)
      opt       only when options say No is cheap:  (1 - option touch probability) - No price >= --edge (0.5c), level by level
      v1+opt    both
  BUY rule  buyOpt   buy Yes on ANY touch barrier with 6-24h left, Yes offered between 2c and 50c, when the option-implied touch
                     probability is at least --buy-gap (5c) above the offer. Every level bought keeps that gap. Smaller cap
                     (--buy-cap, $1,000 per asset per event-day): it is a lottery-side trade.

Option-implied probability: optlib.py. Where the droplet's logged Deribit quotes exist (research/data/deribit.sqlite, brought over by
deploy/pull_deribit.sh; logged since 2026-11-29) the latest quote tick at most 15 minutes before the snapshot is used; otherwise
Deribit trades from the two hours before the snapshot's hour. Neither looks ahead.
Snapshots taken after a barrier has been touched (its book can linger for minutes) are never used (added 2026-12-07 after the
2026-12-04 crash, where the options rule "bought" No at 2-5c on two Ethereum barriers that had been touched minutes earlier).
The thresholds (0.5c, 5c, 2-50c, 6-24h) were read off c22's tables on data to 2026-11-28, so event-days up to --frozen
(2026-11-29) are in-sample. Only later days test the candidates; the report shows the two periods separately.
"""
import argparse, json, os, sqlite3, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optlib import vol_clock, load_smiles, total_var, p_touch, load_quote_smiles, quote_key
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
NY = ZoneInfo("America/New_York"); EPS = 1e-9
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=5000)
ap.add_argument("--buy-cap", type=float, default=1000); ap.add_argument("--fee-rate", type=float, default=0.01)
ap.add_argument("--edge", type=float, default=0.005, help="sell rules: options fair value of No minus the No price must be at least this")
ap.add_argument("--buy-gap", type=float, default=0.05, help="buyOpt: option touch probability minus the Yes offer must be at least this")
ap.add_argument("--frozen", default="2026-11-29", help="event-days after this date are out of sample")
ap.add_argument("--trades", action="store_true", help="also list every trade")
a = ap.parse_args()
D = a.data_dir
SELL = [dict(code="sellDn", limit=0.975, hours=(2, 6), pct=(4, 7), dirs="↓"), dict(code="sellUp", limit=0.975, hours=(3, 9), pct=(3, 7), dirs="↑")]
BUY = dict(hours=(6, 24), lo=0.02, hi=0.50)
SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}; PRE = {"ethereum": "eth", "bitcoin": "btc"}
KEYS = ["event_date", "direction", "strike"]; DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ---- from c11_shadow_review.py (filter v1 needs the 24h move) ----
def load_k(asset):
    parts = []
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_hit.duckdb", f"{PRE[asset]}_above.duckdb"):
        p_ = os.path.join(D, n)
        if os.path.exists(p_):
            try:
                d = duckdb.connect(p_, read_only=True); parts.append(d.execute("SELECT open_ts, close FROM klines").df()); d.close()
            except Exception: pass
    if not parts: return None
    return pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts").set_index("open_ts").close
def keep_v1(kk, code, ts, spot):
    if kk is None: return False
    prev = kk.get((int(ts) - 86400) // 60 * 60, np.nan)
    if prev != prev: return False
    r24 = (spot / prev - 1) * 100
    return r24 >= -2 if code == "sellDn" else (-4 <= r24 <= 2)
def wend(ed):
    d = datetime.fromisoformat(ed); return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())
def walk(r, side, limit, rem):
    if side == "yes": lev = [(p, p * z) for p, z in sorted(json.loads(r.asks_json)) if 0 < p <= limit + EPS]
    else: lev = [(1 - p, (1 - p) * z) for p, z in sorted(json.loads(r.bids_json), reverse=True) if 1 - p <= limit + EPS and p < 1]
    cost = shares = 0.0
    for px, usd in lev:
        if rem <= EPS: break
        take = min(usd, rem); cost += take; shares += take / px; rem -= take
    return cost, shares


def add_opt(q, sm, V, qs):
    """Option-implied touch probability for each snapshot row, and where it came from: 'quotes' = the droplet's logged Deribit
    quotes (latest tick at most 15 minutes before the snapshot), 'trades' = Deribit trades of the two hours before the snapshot's hour."""
    near, far, exps = sm; out = pd.Series(np.nan, index=q.index); src = pd.Series("none", index=q.index)
    key = pd.Series(-1, index=q.index, dtype="int64")
    if qs is not None: key[:] = quote_key(qs[2], q.ts.values)
    for (ed, d, k, kq), g in q.groupby(["event_date", "direction", "strike", key], sort=False):
        if kq < 0: continue
        w = total_var(qs[0], {}, qs[1], V, int(kq), g.ts.values.astype(float), float(wend(ed)), np.array([float(k)]))
        if w is None: continue
        p = p_touch(g.spot.values, float(k), w[:, 0], d == "↑"); out.loc[g.index] = p; src.loc[g.index[~np.isnan(p)]] = "quotes"
    rest = q[out.isna()]
    for (ed, d, k, use), g in rest.groupby(["event_date", "direction", "strike", rest.ts // 3600], sort=False):
        w = total_var(near, far, exps, V, int(use), g.ts.values.astype(float), float(wend(ed)), np.array([float(k)]))
        if w is None: continue
        p = p_touch(g.spot.values, float(k), w[:, 0], d == "↑"); out.loc[g.index] = p; src.loc[g.index[~np.isnan(p)]] = "trades"
    return out, src


con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
T, cover, stale_n = [], [], {}
for asset in ("ethereum", "bitcoin"):
    for need in (f"{PRE[asset]}_hit.duckdb", f"deribit_{PRE[asset]}.duckdb"):
        if not os.path.exists(os.path.join(D, need)): raise SystemExit(f"missing {need} in {D}")
    kk = load_k(asset)
    near, far, exps, (d_lo, d_hi) = load_smiles(D, asset); V, _ = vol_clock(D, asset, d_lo, d_hi)
    qs = load_quote_smiles(D, asset)
    b = pd.read_sql("SELECT ts, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json FROM books "
                    "WHERE family='hit' AND asset=? AND spot IS NOT NULL ORDER BY ts", con, params=(asset,))
    if b.empty: continue
    if d_hi < b.ts.max() - 6 * 3600:
        print(f"NOTE {SHORT[asset]}: option trades end {datetime.fromtimestamp(d_hi, NY):%m-%d %H:%M} NY, books run to {datetime.fromtimestamp(b.ts.max(), NY):%m-%d %H:%M} — rerun c21 to refresh")
    b["hours"] = (b.event_date.map(wend) - b.ts) / 3600
    b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100)
    dd = duckdb.connect(os.path.join(D, f"{PRE[asset]}_hit.duckdb"), read_only=True)
    out = {(str(ed)[:10], d_, float(k)): int(o) for ed, d_, k, o in dd.execute("SELECT event_date, direction, strike, outcome FROM markets WHERE outcome IS NOT NULL").fetchall()}
    # A touched barrier's book can stay up for several minutes before Polymarket resolves it. If the price has bounced back by
    # then, the barrier looks "4-7% away" again while its No trades at a few cents: not an opportunity, the bet is already lost.
    # So drop every snapshot taken after the barrier was touched, judged from Binance candles that had FINISHED by that snapshot.
    kl = dd.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df(); kts, khi, klo = kl.open_ts.values, kl.high.values, kl.low.values
    wins = {(str(ed)[:10], d_, float(k)): (int(ws), int(we)) for ed, d_, k, ws, we in dd.execute("SELECT event_date, direction, strike, window_start, window_end FROM markets").fetchall()}; dd.close()
    touch_at = {}
    for key_, (ws, we) in wins.items():
        i0, i1 = np.searchsorted(kts, ws), np.searchsorted(kts, we)
        if i1 <= i0: continue
        hit_ = (khi[i0:i1] >= key_[2]) if key_[1] == "↑" else (klo[i0:i1] <= key_[2])
        if hit_.any(): touch_at[key_] = int(kts[i0:i1][np.argmax(hit_)]) + 60          # the touching candle has finished by this time
    tk = pd.Series([touch_at.get((e_, d_, float(k_)), np.inf) for e_, d_, k_ in zip(b.event_date, b.direction, b.strike)], index=b.index)
    stale = b.ts >= tk; stale_n[SHORT[asset]] = (int(stale.sum()), int(b[stale].groupby(KEYS).ngroups)); b = b[~stale].copy()
    # ---------- sell rules ----------
    for c in SELL:
        q = b[b.pct.between(*c["pct"]) & b.hours.between(*c["hours"]) & (b.direction == c["dirs"])].copy()
        if q.empty: continue
        q["px"] = 1 - q.best_bid; q = q[q.px.notna() & (q.px <= c["limit"] + EPS)].sort_values(["ts", "pct"])
        if q.empty: continue
        q["opt"], q["src"] = add_opt(q, (near, far, exps), V, qs); q["fair"] = 1 - q.opt; q["edge"] = q.fair - q.px
        q["v1"] = [keep_v1(kk, c["code"], ts_, sp_) for ts_, sp_ in zip(q.ts, q.spot)]
        cover.append(dict(cell=f"{SHORT[asset]} {c['code']}", snapshots=len(q), with_options=int(q.opt.notna().sum()), from_quotes=int((q.src == "quotes").sum())))
        masks = {"none": pd.Series(True, index=q.index), "v1": q.v1, "opt": q.edge >= a.edge - EPS, "v1+opt": q.v1 & (q.edge >= a.edge - EPS)}
        for sname, m in masks.items():
            seen, spent = set(), {}
            for r in q[m].itertuples():
                k_ = (r.event_date, r.direction, r.strike)
                if k_ in seen: continue
                seen.add(k_)
                # with the options check, every level bought must itself leave the required edge against the options' fair value
                # (2026-12-07: before this, the check looked at the best price only and then walked the book up to the rule's limit)
                lim = min(c["limit"], r.fair - a.edge) if "opt" in sname else c["limit"]
                cost, shares = walk(r, "no", lim, a.cap - spent.get(r.event_date, 0.0))
                if cost <= 0: continue
                spent[r.event_date] = spent.get(r.event_date, 0.0) + cost
                o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else 1 - o
                vw = cost / shares
                T.append(dict(strategy=sname, cell=f"{SHORT[asset]} {c['code']}", kind="sell", event=r.event_date, market=f"{r.direction}{r.strike:g}",
                              entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"), pct=round(r.pct, 2), hrs=round(r.hours, 1), px=round(vw, 4),
                              opt_fair=None if r.fair != r.fair else round(r.fair, 4), src=r.src, usd=cost, shares=shares, fee=shares * a.fee_rate * vw * (1 - vw), win=win))
    # ---------- buyOpt ----------
    q = b[b.hours.between(*BUY["hours"]) & b.best_ask.between(BUY["lo"], BUY["hi"]) & (b.pct > 0)].copy()
    if len(q):
        q["opt"], q["src"] = add_opt(q, (near, far, exps), V, qs); q["gap"] = q.opt - q.best_ask
        cover.append(dict(cell=f"{SHORT[asset]} buyOpt", snapshots=len(q), with_options=int(q.opt.notna().sum()), from_quotes=int((q.src == "quotes").sum())))
        seen, spent = set(), {}
        for r in q[q.gap >= a.buy_gap - EPS].sort_values(["ts", "pct"]).itertuples():
            k_ = (r.event_date, r.direction, r.strike)
            if k_ in seen: continue
            seen.add(k_)
            cost, shares = walk(r, "yes", min(BUY["hi"], r.opt - a.buy_gap), a.buy_cap - spent.get(r.event_date, 0.0))
            if cost <= 0: continue
            spent[r.event_date] = spent.get(r.event_date, 0.0) + cost
            o = out.get((r.event_date, r.direction, float(r.strike))); vw = cost / shares
            T.append(dict(strategy="buyOpt", cell=f"{SHORT[asset]} buyOpt", kind="buy", event=r.event_date, market=f"{r.direction}{r.strike:g}",
                          entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"), pct=round(r.pct, 2), hrs=round(r.hours, 1), px=round(vw, 4),
                          opt_fair=round(r.opt, 4), src=r.src, usd=cost, shares=shares, fee=shares * a.fee_rate * vw * (1 - vw), win=o))

t = pd.DataFrame(T)
if t.empty: raise SystemExit("no trades")
pend = t[t.win.isna()]; t = t[t.win.notna()].copy()
t["net"] = t.shares * t.win - t.usd - t.fee; t["lost"] = (t.win == 0).astype(int); t["period"] = np.where(t.event > a.frozen, "forward", "in-sample")
t.to_pickle(os.path.join(D, "c23_trades.pkl"))
days = sorted(t.event.unique()); fwd = [d for d in days if d > a.frozen]
print(f"=== c23 options check — {len(days)} resolved event-days ({days[0]} .. {days[-1]}); in-sample to {a.frozen}; forward days so far: {len(fwd)} ===")
print(f"pending (unresolved) trades excluded: {len(pend)}")
print("book snapshots left out because the barrier had already been touched (book still up, awaiting resolution): "
      + ", ".join(f"{a_} {n_:,} snapshots on {m_} barriers" for a_, (n_, m_) in stale_n.items()))
print("\nsnapshots inside each rule for which the options gave a usable probability, and how many of those used the droplet's live quotes")
print("(deploy/pull_deribit.sh; logged since 2026-11-29 09:52 UTC) rather than Deribit trades from the two hours before:")
print(pd.DataFrame(cover).assign(share=lambda x: (100 * x.with_options / x.snapshots).round(0)).to_string(index=False))
fmt = lambda x: f"{x:,.2f}" if abs(x) < 10 else f"{x:,.0f}"
def summ(g): return pd.Series(dict(trades=len(g), losses=int(g.lost.sum()), usd=g.usd.sum(), avg_px=g.usd.sum() / g.shares.sum(), net=g.net.sum(),
                                   roi=100 * g.net.sum() / g.usd.sum(), worst_day=g.groupby("event").net.sum().min()))
def show(df, idx):
    if df.empty: print("  (no trades)"); return
    x = df.groupby(idx, sort=False).apply(summ, include_groups=False).reset_index()
    for c_ in ("trades", "losses"): x[c_] = x[c_].astype(int)
    x["avg_px"] = x.avg_px.map(lambda v: f"{v:.4f}"); x["roi"] = x.roi.map(lambda v: f"{v:+.1f}%")
    print(x.to_string(index=False, float_format=fmt))
ORDER = ["none", "v1", "opt", "v1+opt"]
s = t[t.kind == "sell"].copy(); s["strategy"] = pd.Categorical(s.strategy, ORDER); s = s.sort_values(["strategy", "cell"])
for per in ("in-sample", "forward"):
    sp = s[s.period == per]
    print(f"\n=== 1. SELL RULES, {per.upper()} ({sp.event.nunique()} event-days): both touch-selling rules, both assets ===")
    show(sp, ["strategy"])
    print(f"\n=== 2. SELL RULES BY RULE, {per.upper()} ===")
    show(sp.sort_values(["cell", "strategy"]), ["cell", "strategy"])
print("\n=== 3. WHAT THE OPTIONS CHECK DID TO THE UNFILTERED RULE (all days) ===")
base = s[s.strategy == "none"].set_index(["cell", "event", "market"]); kept = set(s[s.strategy == "opt"].set_index(["cell", "event", "market"]).index)
base = base.assign(kept_by_opt=[i in kept for i in base.index])
x = base.groupby("kept_by_opt").apply(summ, include_groups=False).reset_index(); x["roi"] = x.roi.map(lambda v: f"{v:+.1f}%"); x["avg_px"] = x.avg_px.map(lambda v: f"{v:.4f}")
print(x.to_string(index=False, float_format=fmt))
lose = base[base.lost == 1].reset_index()
if len(lose): print("\nlosing trades of the unfiltered rule, and whether the options check kept them:"); print(lose[["cell", "event", "market", "entry", "px", "opt_fair", "usd", "net", "kept_by_opt"]].to_string(index=False, float_format=fmt))
bu = t[t.kind == "buy"]
for per in ("in-sample", "forward"):
    bp = bu[bu.period == per]
    print(f"\n=== 4. BUY-TOUCH WHEN OPTIONS SEE MORE RISK (buyOpt), {per.upper()} ({bp.event.nunique()} event-days), cap ${a.buy_cap:,.0f} per asset per day ===")
    show(bp, ["cell"])
    if len(bp): print(f"  winners {int(bp.win.sum())} of {len(bp)}; average option probability at entry {np.average(bp.opt_fair, weights=bp.usd):.3f} vs price paid {bp.usd.sum() / bp.shares.sum():.3f}")
print("\n=== 5. NET BY EVENT-DAY ===")
p = t.pivot_table(index="event", columns="strategy", values="net", aggfunc="sum").round(0).reindex(columns=ORDER + ["buyOpt"])
p.insert(0, "period", ["forward" if d > a.frozen else "in-sample" for d in p.index])
print(p.to_string(na_rep=""))
if a.trades:
    print("\n=== every trade ===")
    print(t.sort_values(["strategy", "event", "cell"])[["strategy", "cell", "event", "market", "entry", "pct", "hrs", "px", "opt_fair", "usd", "win", "net"]].to_string(index=False, float_format=fmt))
