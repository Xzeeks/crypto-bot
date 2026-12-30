#!/usr/bin/env python3
"""c77_both_regimes.py — can anything earn both when prices are loose and when they are tight? (asked 2026-12-30)
    python research/scripts/c77_both_regimes.py > research/data/c77_both_regimes.txt
Loose = 22 Nov - 14 Dec, tight = 15 Dec on (c75: the profit on offer in the 4-hour markets for the same lead roughly halved). $50 a trade unless said.
4-HOUR MARKETS (real trades, loss model fitted on 2020-24): A today's rule. B price rule: buy the leader whenever its price is below 1 - k x estimated loss, any lead, at least 1c of
gap. C the other side: buy the trailing side when its price is below the leader's estimated loss / k. D resting orders on the leader at the price B would pay, filled only when a later
trade goes THROUGH the order (cautious), checked each minute.
HIT LADDERS (order books): the same A, B and C. Trades are chosen with the 2020-24 loss model and judged with the 2025-26 one, and by what happened."""
import contextlib, io, math, runpy, sys
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); sys.argv = ["c62"]; FEE = .01; CUT = "2026-12-15"
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c62_updown_paper.py")
K, M, loss = (g[k] for k in ("K", "M", "loss")); F = duckdb.connect("research/data/updown.duckdb", read_only=True).execute("SELECT f.condition_id c, f.ts, f.price, f.size, f.side, f.label FROM fills f JOIN markets m USING(condition_id) WHERE m.win_min = 240 AND f.ts >= m.t1 - 7500 ORDER BY f.ts").df()
# every print as a price for 'Up': who the taker was buying. buying Up at p = lifting Up's offer; selling Up at p = hitting Up's bid; Down likewise mirrored
F["buyup"] = (F.side == "BUY") == (F.label == "Up"); F["pu"] = np.where(F.label == "Up", F.price, 1 - F.price); FG = {c: x[["ts", "pu", "size", "buyup"]].to_numpy(float) for c, x in F.groupby("c")}; R = []
for m in M.itertuples():
    k = K[m.asset]
    if (int(m.t1) - k.t0) // 60 > k.n or m.condition_id not in FG or m.outcome is None: continue
    a = FG[m.condition_id]; ts = a[:, 0]; ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); wk, eve = float(ny.day_of_week >= 5), float(ny.hour == 20)
    for L in range(120, 9, -1):
        t = m.t1 - L * 60; s = k.signal(m.t0, m.t1, t)
        if not s or min(s[1], s[2]) < .3: continue
        i, j = np.searchsorted(ts, t + 15), np.searchsorted(ts, t + 75); w = a[i:j]; lead = w[w[:, 3] == s[0]]; dog = w[w[:, 3] != s[0]]; pl = lambda q: q[:, 1] if s[0] else 1 - q[:, 1]
        lp = np.average(pl(lead), weights=lead[:, 2]) if len(lead) else np.nan; ls = (pl(lead) * lead[:, 2]).sum() if len(lead) else 0; dp = np.average(1 - pl(dog), weights=dog[:, 2]) if len(dog) else np.nan; ds = ((1 - pl(dog)) * dog[:, 2]).sum() if len(dog) else 0; low = pl(dog).min() if len(dog) else np.nan      # dog buyers / leader sellers: the worst price at which someone gave up the leader
        R.append((m.condition_id, m.asset, ny.strftime("%Y-%m-%d"), L, s[1], s[2], loss(s[1], s[2], wk, eve, L), lp, ls, dp, ds, low, float((m.outcome == 1) == s[0])))
D = pd.DataFrame(R, columns="c a day L z30 z4 p lp ls dp ds low win".split()); D["era"] = np.where(D.day < CUT, "loose", "tight"); nd = {e: D[D.era == e].day.nunique() for e in ("loose", "tight")}
def net(px, win, fee=True): return np.where(win == 1, 1 / px - 1, -1.) - (FEE * (1 - px) if fee else 0)
def show(n, x, px, st, win, pl, fee=True):
    o = {"rule": n}
    for e in ("loose", "tight"):
        m = (x.era == e).values; s, q, w, l_ = st[m], px[m], win[m], pl[m]
        if not m.any(): o[f"{e}: trades"] = 0; continue
        r = net(q, w, fee); er = (1 - l_) / q - 1 - (FEE * (1 - q) if fee else 0); o.update({f"{e}: trades": len(s), f"{e}: a day": round(len(s) / nd_[e], 1), f"{e}: lost": int((w == 0).sum()), f"{e}: exp. lost": round(l_.sum(), 1), f"{e}: avg px": round(q.mean(), 3), f"{e}: net $": round((s * r).sum(), 1), f"{e}: exp $": round((s * er).sum(), 1), f"{e}: per $ %": round((s * r).sum() / s.sum() * 100, 1)})
    return o
nd_ = nd; print(f"##### c77 4-HOUR MARKETS, {D.day.min()} .. {D.day.max()} (loose {nd['loose']} days, tight {nd['tight']} days). 'exp' uses the 2020-24 loss model that also CHOOSES the trades in B, C and D, so read 'net' and 'lost' against it"); T = []
def first(m): return D[m].sort_values("L", ascending=False).groupby("c", as_index=False).first()
def leader(n, m): x = first(m); return show(n, x, x.lp.values, np.minimum(50, x.ls).values, x.win.values, x.p.values)
T.append(leader("A today's rule", (D.L >= 30) & (D.z30 >= 1.5) & (D.z4 >= 1.5) & (D.lp <= .975)))
for k_ in (1.25, 1.5, 2, 3): T.append(leader(f"B price rule, k {k_}", (D.L >= 30) & (D.lp <= 1 - k_ * D.p) & (D.lp <= .99) & (D.lp >= .6)))
for k_ in (1.0, 1.5, 2): x = first((D.L >= 30) & (D.dp <= D.p / k_) & (D.dp >= .005) & (D.dp <= .3)); T.append(show(f"C other side, k {k_}, $5", x, x.dp.values, np.minimum(5, x.ds).values, 1 - x.win.values, 1 - x.p.values))
for k_ in (1.5, 2, 3):
    x = D[(D.L >= 30)].copy(); x["bid"] = np.floor(np.minimum(.985, 1 - k_ * x.p) * 1000) / 1000; x = x[(x.bid >= .6) & (x.low < x.bid - 1e-9) & (x[["z30", "z4"]].min(axis=1) >= .75)]; x = x.sort_values("L", ascending=False).groupby("c", as_index=False).first(); T.append(show(f"D resting order, k {k_}", x, x.bid.values, np.full(len(x), 50.), x.win.values, x.p.values, False))
print(pd.DataFrame(T).to_string(index=False))
# hit ladders
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path("research/scripts/c70_sunday_and_quiet_evenings.py")
B, run1 = h["B"], h["run1"]; R_ = run1.__globals__; R_["B"] = B; B["era"] = np.where(B.event_date < CUT, "loose", "tight"); nd_ = {e: B[B.era == e].event_date.nunique() for e in ("loose", "tight")}; need = np.where(B.dow == 6, 2.9, 2.25); fl = np.where(B.up, B.pct >= 3, B.pct >= 4)
print(f"\n##### HIT LADDERS, {B.event_date.min()} .. {B.event_date.max()} (loose {nd_['loose']} evenings, tight {nd_['tight']}). Chosen with the 2020-24 model, 'exp' judged with the 2025-26 one"); T = []
def hit(n, m): x = run1(m); x["era"] = np.where(x.day.astype(str) < CUT, "loose", "tight"); return show(n, x, x.px.values, x.stake.values, x.win.values, x.p.values)
T.append(hit("A today's rule", fl & (B.mv.values >= need)))
for k_ in (1.25, 1.5, 2, 3):
    run_l = np.minimum(.99, 1 - k_ * B.p.values); T.append(hit(f"B price rule, k {k_}", (B.no.values <= run_l) & (B.no.values >= .6))) if False else None
    try: x = run1((B.no.values >= .6), run_l)
    except Exception: x = run1((B.no.values >= .6) & (B.no.values <= run_l), .99)
    x["era"] = np.where(x.day.astype(str) < CUT, "loose", "tight"); T.append(show(f"B price rule, k {k_}", x, x.px.values, x.stake.values, x.win.values, x.p.values))
import json
E_ = B[(B.no > .7)].copy(); con = None
for k_ in (1.0, 1.5, 2):
    x = E_[(1 - E_.no + .01 <= E_.p / k_)].sort_values(["ts", "pct"]).groupby(["asset", "up", "event_date"], as_index=False).first(); hit_ = np.array([np.isfinite(t) for t in x.tt], float); px = np.clip(1 - x.no.values + .01, .005, 1); T.append(show(f"C buy the hit (bid + 1c), k {k_}, $5", x, px, np.full(len(x), 5.), hit_, 1 - x.pj.values))
print(pd.DataFrame(T).to_string(index=False))
# ---- stress tests on the 4-hour ideas that made money in both periods
print("\n##### STRESS TESTS, 4-hour markets. range = 90% of 4,000 redraws of whole days; 'thin' = a resting order fills only for the dollars that really traded through it in that minute, at least $5"); rng = np.random.default_rng(3); T = []
TH = {}                                                                   # dollars that traded through a bid, per window and minute
def through(c, L, up, bid, t1): a = FG[c]; ts = a[:, 0]; t = t1 - L * 60; i, j = np.searchsorted(ts, t + 15), np.searchsorted(ts, t + 75); w = a[i:j]; w = w[w[:, 3] != up]; p = w[:, 1] if up else 1 - w[:, 1]; return float((p * w[:, 2])[p < bid - 1e-9].sum())
t1 = dict(zip(M.condition_id, M.t1)); UP = {(m.condition_id): m.outcome for m in M.itertuples()}
def pack(n, x, px, st, fee=True):
    r = st * net(px, x.win.values, fee); d = pd.Series(r).groupby(x.day.values).sum(); days = sorted(D.day.unique()); o = {"rule": n}
    for lab, sel in (("loose", [q for q in days if q < CUT]), ("tight", [q for q in days if q >= CUT]), ("all", days), ("26 Dec on", [q for q in days if q >= "2026-12-26"])):
        v = d.reindex(sel).fillna(0).values; m = x.day.isin(sel).values
        if lab == "26 Dec on": o["26 Dec on: trades / lost / net"] = f"{m.sum()} / {int((x.win[m] == 0).sum())} / {v.sum():+.1f}"; continue
        b = v[rng.integers(0, len(v), (4000, len(v)))].sum(1); o[f"{lab}: net [90%]"] = f"{v.sum():+.0f} [{np.quantile(b, .05):+.0f} to {np.quantile(b, .95):+.0f}]"
    o["staked $"] = round(st.sum()); o["lost/exp"] = f"{int((x.win == 0).sum())}/{x.p.sum():.1f}"; o["worst day"] = round(d.min()); return o
x = first((D.L >= 30) & (D.z30 >= 1.5) & (D.z4 >= 1.5) & (D.lp <= .975)); T.append(pack("A today", x, x.lp.values, np.minimum(50, x.ls).values)); T.append(pack("A, 1c worse", x, x.lp.values + .01, np.minimum(50, x.ls).values))
for k_ in (1.5, 2, 2.5): x = first((D.L >= 30) & (D.lp <= 1 - k_ * D.p) & (D.lp <= .99) & (D.lp >= .6)); T.append(pack(f"B k {k_}", x, x.lp.values, np.minimum(50, x.ls).values)); T.append(pack(f"B k {k_}, 1c worse", x, np.minimum(x.lp.values + .01, .999), np.minimum(50, x.ls).values))
for k_ in (2, 3):
    x = D[D.L >= 30].copy(); x["bid"] = np.floor(np.minimum(.985, 1 - k_ * x.p) * 1000) / 1000; x = x[(x.bid >= .6) & (x.low < x.bid - 1e-9) & (x[["z30", "z4"]].min(axis=1) >= .75)]; x["up"] = [float(UP[c] == 1) if w == 1 else float(UP[c] != 1) for c, w in zip(x.c, x.win)]; x["usd"] = [through(c, L, u, b, t1[c]) for c, L, u, b in zip(x.c, x.L, x.up, x.bid)]; x = x[x.usd >= 5].sort_values("L", ascending=False).groupby("c", as_index=False).first(); T.append(pack(f"D k {k_}, thin", x, x.bid.values, np.minimum(50, x.usd).values, False)); T.append(pack(f"D k {k_}, thin, both minutes through again", x[x.usd >= 50], x[x.usd >= 50].bid.values, np.full((x.usd >= 50).sum(), 50.), False))
print(pd.DataFrame(T).to_string(index=False))
print("\n   losses against the estimate, all minutes' first trades, by how far the market disagrees with the model (price gap / estimated loss), leaders bought at 60-99c:"); x = D[(D.L >= 30) & D.lp.between(.6, .99)].copy(); x["g"] = pd.cut((1 - x.lp) / x.p, [0, .8, 1.2, 1.6, 2, 3, 99]); x = x.sort_values("L", ascending=False).groupby(["g", "c"], observed=True, as_index=False).first(); print("   " + "; ".join(f"{q}: est {v.p.mean() * 100:.1f}%, happened {(v.win == 0).mean() * 100:.1f}%, price said {(1 - v.lp).mean() * 100:.1f}% ({len(v)})" for q, v in x.groupby("g", observed=True)))
