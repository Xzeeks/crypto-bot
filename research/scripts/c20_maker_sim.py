#!/usr/bin/env python3
"""c20_maker_sim.py — resting-order (maker) simulation of the shadow rules, next to the taker entry of c11 section 7.

    python research/scripts/c20_maker_sim.py research/data/books.sqlite [--data-dir research/data] [--cap 5000] [--every 120]

Same four rules, same filters (none / v1 / v2 / v3), same $ cap per rule per event-day as c11 section 7. The only change is HOW
the trade is entered:

  taker    (c11 section 7) buy at the first snapshot where the rule passes and the offered price is inside the limit; pay the
           offer, walking the book; taker fee.
  join     rest a buy order at the best bid on our side (never above the rule's limit), at the BACK of the queue shown there.
  improve  rest a buy order one tick better than the best bid (never crossing the offer, never above the limit), at the front.

"Our side" is Yes for carry and buy-touch, and No for the two selling rules (a No bid at q is a Yes offer at 1 - q).
Makers pay no fee.

How a resting order is filled (from the real taker prints in the fills DBs, in time order):
  * an order is placed at the first logger tick where the rule's band, window and filter pass — it does NOT need the offer to
    be inside the limit, which is what limits the taker; it is re-checked every tick (2 minutes), and cancelled at the first
    tick where the rule no longer passes. Fills that arrive before that tick stand: that is the adverse selection of a bot
    that reacts every 2 minutes.
  * a taker print at a price worse than ours (it traded through our level) fills us in full, up to our remaining size.
  * a print at our price first uses up the queue that was ahead of us when we joined; only the excess fills us. The queue ahead
    is also cut to the size shown at our price at each later tick (orders ahead that were cancelled).
  * prints at better prices than ours do not fill us.
  * if the best bid moves above our price (still inside the limit) the order follows it and goes to the back of the new queue.
  * the cap is shared by all markets of a rule on an event-day, spent in time order.
'join' is the cautious case. 'improve' assumes nobody steps back in front of us and that every taker who sold at the old best
bid would have sold to us — read it as a ceiling.
"""
import argparse, json, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
NY = ZoneInfo("America/New_York"); EPS = 1e-9
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=5000)
ap.add_argument("--fee-rate", type=float, default=0.01, help="taker fee rate (taker column only): fee = shares x rate x price x (1 - price)")
ap.add_argument("--out", default=None, help="pickle of every simulated position (default <data-dir>/c20_maker.pkl)")
ap.add_argument("--every", type=int, default=0, help="use at most one snapshot per this many seconds (0 = all). The logger ran at 120s to 2026-11-29 12:00 UTC "
                                                     "and 60s after: --every 120 puts both periods on the same footing (a bot that looks every 2 minutes)")
a = ap.parse_args()

CELLS = [
    dict(code="carry",  fam="above", side="yes", limit=0.975, hours=(12, 24), pct={"ethereum": (5, 8), "bitcoin": (4, 8)}, dirs=None),
    dict(code="sellDn", fam="hit",   side="no",  limit=0.975, hours=(2, 6),   pct=(4, 7), dirs="↓"),
    dict(code="sellUp", fam="hit",   side="no",  limit=0.975, hours=(3, 9),   pct=(3, 7), dirs="↑"),
    dict(code="buyT",   fam="hit",   side="yes", limit=0.13,  hours=(12, 18), pct=(3, 5), dirs=None),
]
SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}; PRE = {"ethereum": "eth", "bitcoin": "btc"}
KEYS = ["event_date", "direction", "strike"]; DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
STRATS = ("none", "v1", "v2", "v3"); MODES = ("taker", "join", "improve")

# ---- helpers copied from c11_shadow_review.py (kept identical so the taker column reproduces section 7) ----
def load_k(asset):
    parts = []
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_hit.duckdb", f"{PRE[asset]}_above.duckdb"):
        p_ = os.path.join(a.data_dir, n)
        if os.path.exists(p_):
            try:
                d = duckdb.connect(p_, read_only=True); parts.append(d.execute("SELECT open_ts, close FROM klines").df()); d.close()
            except Exception: pass
    if not parts: return None
    kk = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts").set_index("open_ts").close
    f0 = datetime.fromtimestamp(kk.index[0], NY).date() + timedelta(days=1); f1 = datetime.fromtimestamp(kk.index[-1], NY).date()
    dl = [f0 + timedelta(days=i) for i in range((f1 - f0).days + 1)]
    dc = pd.Series({d: kk.get(int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp()), np.nan) for d in dl}).ffill()
    rv = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100
    return kk, dc, dc.rolling(30).mean(), rv
def tag(K, code, ts, event_date, spot):
    dow = DOW[datetime.fromisoformat(event_date).weekday()]
    if K is None: return dict(r24=None, trend=None, dow=dow, keep=False, rv=None)
    kk, dc, ma, rvs = K
    prev = kk.get((int(ts) - 86400) // 60 * 60, np.nan); r24 = (spot / prev - 1) * 100 if prev == prev else np.nan
    de = datetime.fromtimestamp(int(ts), NY).date(); c_, m_ = dc.get(de, np.nan), ma.get(de, np.nan)
    above = None if (c_ != c_ or m_ != m_) else bool(c_ >= m_)
    if r24 != r24: keep = False
    elif code == "carry": keep = r24 >= -2 and above is True
    elif code == "sellDn": keep = r24 >= -2
    elif code == "sellUp": keep = -4 <= r24 <= 2
    else: keep = abs(r24) > 4 and dow != "Sat"
    rv_ = rvs.get(de, np.nan)
    return dict(r24=None if r24 != r24 else round(r24, 2), trend=None if above is None else ("above" if above else "below"), dow=dow, keep=bool(keep), rv=None if rv_ != rv_ else round(float(rv_), 1))
def wend(ed):
    d = datetime.fromisoformat(ed); return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())
H3 = {"carry": 24, "sellDn": 6, "sellUp": 9, "buyT": 18}; Z3 = {"carry": 2.5, "sellDn": 3.5, "sellUp": 2.5}
def zscore(code, pct, rv): return pct / (rv / np.sqrt(365) * np.sqrt(H3[code] / 24)) if rv is not None and rv == rv and rv > 0 else np.nan
def passes(strategy, code, asset, pct, tg):
    if strategy == "none": return True
    if not tg["keep"]: return False
    if strategy == "v1" or code == "buyT": return True
    if strategy == "v2":
        if code == "carry": return pct >= 6 and tg["dow"] not in ("Mon", "Tue")
        if code == "sellDn": return pct >= 5 and tg["dow"] != "Sun"
        return tg["dow"] != "Mon" and pct >= (4 if asset == "ethereum" else 3)
    z = zscore(code, pct, tg["rv"])
    if z != z or z < Z3[code]: return False
    return not ((code == "sellDn" and tg["dow"] == "Sun") or (code == "sellUp" and tg["dow"] == "Mon"))
def walk(r, side, limit, rem):
    if side == "yes": lev = [(p, p * z) for p, z in sorted(json.loads(r.asks_json)) if 0 < p <= limit + EPS]
    else: lev = [(1 - p, (1 - p) * z) for p, z in sorted(json.loads(r.bids_json), reverse=True) if 1 - p <= limit + EPS and p < 1]
    cost = shares = 0.0
    for px, usd in lev:
        if rem <= EPS: break
        take = min(usd, rem); cost += take; shares += take / px; rem -= take
    return cost, shares

# ---- resting-order mechanics ----
def tick_of(p): return 0.001 if (p > 0.96 - EPS or p < 0.04 + EPS) else 0.01
def our_book(r, side):
    """Our side's bids as {price: size} plus best bid and best offer, all in our token's price."""
    if side == "yes":
        bids = {round(p, 4): z for p, z in json.loads(r.bids_json) if 0 < p < 1}
        bb, ba = r.best_bid, r.best_ask
    else:
        bids = {round(1 - p, 4): z for p, z in json.loads(r.asks_json) if 0 < p < 1}
        bb = None if r.best_ask is None or r.best_ask != r.best_ask else 1 - r.best_ask
        ba = None if r.best_bid is None or r.best_bid != r.best_bid else 1 - r.best_bid
    bb = None if bb is None or bb != bb or bb <= 0 else round(bb, 4); ba = None if ba is None or ba != ba or ba >= 1 else round(ba, 4)
    return bids, bb, ba
def quote(mode, bids, bb, ba, limit):
    """Price to rest at, and the queue ahead of us there. None if nothing sensible can be posted."""
    if bb is None: return None
    q = bb
    if mode == "improve":
        up = round(bb + tick_of(bb), 4)
        if (ba is None or up < ba - EPS): q = up
    q = min(q, limit)
    q = round(np.floor(q / tick_of(q) + 1e-6) * tick_of(q), 4)
    if q <= 0 or (ba is not None and q >= ba - EPS): return None
    return q, bids.get(q, 0.0)

def sim_market(sub, pr, side, mode, limit):
    """sub: this market's snapshots in time order with column ok (rule passes). pr: its taker prints (ts, p_our, size) that can hit
    a resting order on our side, time-sorted. -> list of (ts, price, shares available to us)"""
    pts, pp, ps = pr; ev = []; order = None; i = 0; n = len(pts)
    def run_prints(until):
        nonlocal i, order
        while i < n and pts[i] <= until:
            if order is not None:
                q, ahead = order
                if pp[i] < q - 1e-6: ev.append((pts[i], q, ps[i])); order = (q, 0.0)
                elif abs(pp[i] - q) <= 1e-6:
                    exc = ps[i] - ahead
                    if exc > EPS: ev.append((pts[i], q, exc))
                    order = (q, max(0.0, ahead - ps[i]))
            i += 1
    for r in sub.itertuples():
        run_prints(r.ts)                                   # prints since the last tick hit the order as it stood
        if not r.ok: order = None; continue
        bids, bb, ba = our_book(r, side); qt = quote(mode, bids, bb, ba, limit)
        if qt is None: order = None; continue
        q, shown = qt
        if order is None or abs(q - order[0]) > 1e-6: order = (q, shown)      # new order, or re-priced: back of the queue shown
        else: order = (q, min(order[1], shown))                               # same price: orders ahead may have been cancelled
    run_prints(sub.ts.iloc[-1] + 120)
    return ev

con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
pos = []        # one row per (mode, strategy, cell, market-day) with money in it
opp = []        # one row per (strategy, cell, market-day) that ever passed the rule: the opportunity set
stale_n = {}
for asset in ("ethereum", "bitcoin"):
    K = load_k(asset)
    for fam in ("above", "hit"):
        path = os.path.join(a.data_dir, f"{PRE[asset]}_{fam}.duckdb")
        if not os.path.exists(path): print(f"missing {path} — skipping {asset} {fam}"); continue
        b = pd.read_sql("SELECT ts, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json FROM books "
                        "WHERE family=? AND asset=? AND spot IS NOT NULL ORDER BY ts", con, params=(fam, asset))
        if b.empty: continue
        if a.every > 0:                                    # thin to one tick per --every seconds (10% tolerance for jitter in tick times)
            keep, last = [], -1e18
            for t_ in np.sort(b.ts.unique()):
                if t_ - last >= 0.9 * a.every: keep.append(t_); last = t_
            b = b[b.ts.isin(keep)].reset_index(drop=True)
        b["direction"] = b.direction.fillna("")
        if fam == "above":
            b["hours"] = (b.resolve_ts - b.ts) / 3600; b["pct"] = (b.spot - b.strike) / b.strike * 100
        else:
            b["hours"] = (b.event_date.map(wend) - b.ts) / 3600
            b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100)
        dd = duckdb.connect(path, read_only=True)
        dcol = "direction" if fam == "hit" else "''"
        out = {(str(ed)[:10], d_, float(k)): int(o) for ed, d_, k, o in
               dd.execute(f"SELECT event_date, {dcol}, strike, outcome FROM markets WHERE outcome IS NOT NULL").fetchall()}
        if fam == "hit":
            # A touched barrier's book can stay up for minutes before Polymarket resolves it; if the price has bounced back the barrier
            # looks in range again while the bet is already lost. Never use a snapshot taken after the touch, judged from Binance
            # candles that had FINISHED by that snapshot (guard added 2026-12-07; it removed no trade from the review to that date).
            kl_ = dd.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df(); kts_, khi_, klo_ = kl_.open_ts.values, kl_.high.values, kl_.low.values
            touch_at = {}
            for ed_, d_, k_, ws_, we_ in dd.execute("SELECT event_date, direction, strike, window_start, window_end FROM markets").fetchall():
                i0_, i1_ = np.searchsorted(kts_, int(ws_)), np.searchsorted(kts_, int(we_))
                if i1_ <= i0_: continue
                h_ = (khi_[i0_:i1_] >= float(k_)) if d_ == "↑" else (klo_[i0_:i1_] <= float(k_))
                if h_.any(): touch_at[(str(ed_)[:10], d_, float(k_))] = int(kts_[i0_:i1_][np.argmax(h_)]) + 60
            tk_ = pd.Series([touch_at.get((e_, d_, float(k_)), np.inf) for e_, d_, k_ in zip(b.event_date, b.direction, b.strike)], index=b.index)
            stale_ = b.ts >= tk_; stale_n[SHORT[asset]] = (int(stale_.sum()), int(b[stale_].groupby(KEYS).ngroups)); b = b[~stale_].copy()
        f = dd.execute(f"""SELECT CAST(m.event_date AS VARCHAR) AS event_date, {('m.direction' if fam == 'hit' else "''")} AS direction, m.strike,
                                  f.ts, f.price, f.size, f.side, (f.token = m.yes_token) AS is_yes
                           FROM fills f JOIN markets m USING (condition_id) WHERE f.ts >= {int(b.ts.min())} ORDER BY f.ts""").df(); dd.close()
        f["event_date"] = f.event_date.str[:10]
        f["p_yes"] = np.where(f.is_yes, f.price, 1 - f.price); f["buy_yes"] = np.where(f.is_yes, f.side == "BUY", f.side == "SELL")
        fg = {k: g for k, g in f.groupby(KEYS)}
        bg = {k: g for k, g in b.groupby(KEYS)}
        for c in CELLS:
            if c["fam"] != fam: continue
            plo, phi = c["pct"][asset] if isinstance(c["pct"], dict) else c["pct"]
            inb = b.pct.between(plo, phi) & b.hours.between(*c["hours"])
            if c["dirs"]: inb &= (b.direction == c["dirs"])
            q = b[inb]
            if q.empty: continue
            name = f"{SHORT[asset]} {c['code']}"; side, limit = c["side"], c["limit"]
            tags = {i_: tag(K, c["code"], ts_, ed_, sp_) for i_, ts_, ed_, sp_ in zip(q.index, q.ts, q.event_date, q.spot)}
            px_now = q.best_ask if side == "yes" else 1 - q.best_bid
            for sname in STRATS:
                ok = pd.Series([passes(sname, c["code"], asset, p_, tags[i_]) for i_, p_ in zip(q.index, q.pct)], index=q.index, dtype=bool)
                if not ok.any(): continue
                for k_, g in q[ok].groupby(KEYS):
                    o = out.get((k_[0], k_[1], float(k_[2])))
                    opp.append(dict(strategy=sname, cell=name, code=c["code"], event=k_[0], market=f"{k_[1]}{k_[2]:g}", win=None if o is None else (o if side == "yes" else 1 - o)))
                # taker, exactly as c11 section 7
                sel = q[ok & (px_now <= limit + EPS)].sort_values(["ts", "pct"]); seen, spent = set(), {}
                for r in sel.itertuples():
                    k_ = (r.event_date, r.direction, r.strike)
                    if k_ in seen: continue
                    seen.add(k_)
                    cost, shares = walk(r, side, limit, a.cap - spent.get(r.event_date, 0.0))
                    if cost <= 0: continue
                    spent[r.event_date] = spent.get(r.event_date, 0.0) + cost
                    o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else (o if side == "yes" else 1 - o)
                    vw = cost / shares
                    pos.append(dict(mode="taker", strategy=sname, cell=name, code=c["code"], event=r.event_date, market=f"{r.direction}{r.strike:g}", first=r.ts,
                                    usd=cost, shares=shares, fee=shares * a.fee_rate * vw * (1 - vw), win=win))
                # makers
                okset = set(ok.index[ok.values])
                for mode in ("join", "improve"):
                    events = []
                    for k_ in q[ok].groupby(KEYS).groups:
                        full = bg[k_]; mine = full.index.isin(okset)
                        t0, t1 = full.ts[mine].min(), full.ts[mine].max()
                        sub = full[(full.ts >= t0) & (full.ts <= t1 + 300)].assign(ok=lambda x: x.index.isin(okset))
                        fm = fg.get(k_)
                        if fm is None: continue
                        # prints that can hit a resting order on our side, priced in our token. Within one second the order of prints is
                        # not known from the data (and the database returns ties in no fixed order), so fix it: highest price first, the
                        # order a sweeping taker trades in — which also uses up the queue ahead of us before any print trades through.
                        hit_ = (fm[~fm.buy_yes].assign(p_our=lambda x: x.p_yes) if side == "yes" else fm[fm.buy_yes].assign(p_our=lambda x: 1 - x.p_yes))
                        hit_ = hit_.sort_values(["ts", "p_our", "size"], ascending=[True, False, False], kind="mergesort")
                        pr = (hit_.ts.values, hit_.p_our.values, hit_["size"].values)
                        for ts_, q_, sh_ in sim_market(sub, pr, side, mode, limit): events.append((ts_, k_, q_, sh_))
                    spent, agg = {}, {}
                    for ts_, k_, q_, sh_ in sorted(events, key=lambda x: x[0]):
                        rem = a.cap - spent.get(k_[0], 0.0)
                        if rem <= EPS: continue
                        usd = min(sh_ * q_, rem); spent[k_[0]] = spent.get(k_[0], 0.0) + usd
                        d_ = agg.setdefault(k_, dict(usd=0.0, shares=0.0, first=ts_)); d_["usd"] += usd; d_["shares"] += usd / q_
                    for k_, d_ in agg.items():
                        o = out.get((k_[0], k_[1], float(k_[2]))); win = None if o is None else (o if side == "yes" else 1 - o)
                        pos.append(dict(mode=mode, strategy=sname, cell=name, code=c["code"], event=k_[0], market=f"{k_[1]}{k_[2]:g}", first=d_["first"],
                                        usd=d_["usd"], shares=d_["shares"], fee=0.0, win=win))

P = pd.DataFrame(pos); O = pd.DataFrame(opp)
if P.empty: raise SystemExit("no positions simulated")
pend = P[P.win.isna()]; P = P[P.win.notna()].copy(); O = O[O.win.notna()].copy()
P["pnl"] = P.shares * P.win - P.usd; P["net"] = P.pnl - P.fee; P["px"] = P.usd / P.shares; P["lost"] = (P.win == 0).astype(int)
P["sell"] = P.code.isin(["carry", "sellDn", "sellUp"])
P.to_pickle(a.out or os.path.join(a.data_dir, "c20_maker.pkl"))
days = sorted(O.event.unique())
print(f"=== c20 resting-order simulation — {len(days)} resolved event-days ({days[0]} .. {days[-1]}), cap ${a.cap:,.0f} per rule per event-day ===")
print(f"pending (unresolved) positions excluded: {len(pend)}")
print("touch-ladder snapshots left out because the barrier had already been touched (book still up): " + (", ".join(f"{a_} {n_:,} on {m_} barriers" for a_, (n_, m_) in stale_n.items()) or "none"))
print(("snapshots thinned to one per " + str(a.every) + "s" if a.every > 0 else "all logged snapshots used (120s ticks to 2026-11-29 12:00 UTC, 60s after; --every 120 puts both on one footing)") + "\n")

def summ(g):
    return pd.Series(dict(trades=len(g), losses=int(g.lost.sum()), usd=g.usd.sum(), avg_px=g.usd.sum() / g.shares.sum() if g.shares.sum() else np.nan,
                          net=g.net.sum(), roi=100 * g.net.sum() / g.usd.sum() if g.usd.sum() else np.nan,
                          usd_on_losers=g.usd[g.lost == 1].sum(), worst_day=g.groupby("event").net.sum().min()))
fmt = lambda x: f"{x:,.2f}" if abs(x) < 10 else f"{x:,.0f}"
def show(df, idx):
    t = df.groupby(idx, sort=False).apply(summ, include_groups=False).reset_index()
    t["mode"] = pd.Categorical(t["mode"], MODES); t = t.sort_values([c_ for c_ in idx if c_ != "mode"] + ["mode"])
    for c_ in ("trades", "losses"): t[c_] = t[c_].astype(int)
    t["avg_px"] = t.avg_px.map(lambda x: f"{x:.4f}"); t["roi"] = t.roi.map(lambda x: f"{x:+.1f}%")
    print(t.to_string(index=False, float_format=fmt))

print("=== 1. SELLING BOOK (carry + sell downside + sell upside, both assets): taker vs resting orders ===")
print("trades = market-days with money in; avg_px = average price paid for our side; net = after taker fees (makers pay none)")
show(P[P.sell], ["strategy", "mode"])

print("\n=== 2. THE SAME, RULE BY RULE (both assets together) ===")
show(P[P.sell], ["strategy", "code", "mode"])

print("\n=== 3. BUY TOUCH (lottery side), both assets ===")
show(P[~P.sell], ["strategy", "mode"])

print("\n=== 4. WERE RESTING ORDERS FILLED ON THE WRONG DAYS? (selling book) ===")
print("opportunities = market-days where the rule passed at least once. A resting order that is filled mostly on the market-days that")
print("go on to lose is being picked off. 'fill %' = share of opportunities that got any money in.")
rows = []
Os = O[O.code.isin(["carry", "sellDn", "sellUp"])]
for s in STRATS:
    og = Os[Os.strategy == s]
    if og.empty: continue
    lose_keys = set(map(tuple, og[og.win == 0][["cell", "event", "market"]].values))
    for m in MODES:
        g = P[P.sell & (P.strategy == s) & (P["mode"] == m)]
        gl = g[[tuple(x) in lose_keys for x in g[["cell", "event", "market"]].values]] if len(g) else g
        rows.append(dict(strategy=s, mode=m, opportunities=len(og), opp_losers=len(lose_keys), filled=len(g), fill_pct=100 * len(g) / len(og),
                         losers_filled=len(gl), usd_per_winner=g.usd[g.lost == 0].mean() if (g.lost == 0).any() else 0.0,
                         usd_per_loser=gl.usd.mean() if len(gl) else 0.0))
print(pd.DataFrame(rows).to_string(index=False, float_format=fmt))

print("\n=== 5. SELLING BOOK, NET BY EVENT-DAY ===")
d = P[P.sell].pivot_table(index="event", columns=["strategy", "mode"], values="net", aggfunc="sum").round(0)
d = d.reindex(columns=[(s, m) for s in STRATS for m in MODES if (s, m) in d.columns])
print(d.to_string(na_rep=""))

print("\n=== 6. LOSING POSITIONS, RESTING ORDERS (selling book) ===")
L = P[P.sell & (P.lost == 1) & (P["mode"] != "taker")].copy()
if L.empty: print("none")
else:
    L["first_fill"] = L["first"].map(lambda t: datetime.fromtimestamp(int(t), NY).strftime("%m-%d %H:%M"))
    print(L.sort_values(["strategy", "mode", "event"])[["strategy", "mode", "cell", "event", "market", "first_fill", "usd", "px", "net"]].to_string(index=False, float_format=fmt))
