#!/usr/bin/env python3
"""c75_updown_drought.py — why has the 4-hour up-or-down rule found nothing since 25 December? (asked 2026-12-30)
    python research/scripts/c75_updown_drought.py > research/data/c75_updown_drought.txt
Every minute with 30-120 minutes left in every BTC and ETH 4-hour window: the lead in typical moves on both measures, the real price paid for the leading side in the next minute
(taker buys printed 15-75 s later, as c62), and c62's frozen loss estimate. 1 how often each condition is met. 2 is the price higher for the SAME estimated risk than it was in
November (competition), or only because the recent hours are calm? 3 when the 30-day yardstick will come down. 4 what a looser rule would have found."""
import contextlib, io, math, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); sys.argv = ["c62"]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c62_updown_paper.py")
K, M, FG, loss = (g[k] for k in ("K", "M", "FG", "loss")); R = []; W = []
for m in M.itertuples():
    k = K[m.asset]
    if (int(m.t1) - k.t0) // 60 > k.n or m.condition_id not in FG: continue
    ts, px, sz, up = FG[m.condition_id]; ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); wk, eve = float(ny.day_of_week >= 5), float(ny.hour == 20); j0 = (int(m.t1) - k.t0) // 60 - 121; W.append((m.condition_id, m.asset, ny.strftime("%Y-%m-%d"), ny.hour, k.s30[j0] * math.sqrt(1440) * 100, k.s4[j0] / k.s30[j0], len(ts)))
    for L in range(120, 29, -1):
        t = m.t1 - L * 60; s = k.signal(m.t0, m.t1, t)
        if not s or min(s[1], s[2]) < .75: continue
        i, j = np.searchsorted(ts, t + 15), np.searchsorted(ts, t + 75); w = up[i:j] == s[0]; p = np.average(px[i:j][w], weights=sz[i:j][w]) if w.any() else np.nan
        R.append((m.condition_id, m.asset, ny.strftime("%Y-%m-%d"), L, s[1], s[2], p, loss(s[1], s[2], wk, eve, L), np.nan if m.outcome is None else float((m.outcome == 1) == s[0])))
W = pd.DataFrame(W, columns=["c", "a", "day", "h", "s30", "ratio", "fills"]); D = pd.DataFrame(R, columns=["c", "a", "day", "L", "z30", "z4", "px", "loss", "win"]); PER = [("22 Nov - 7 Dec", "2026-11-22", "2026-12-07"), ("8 - 20 Dec", "2026-12-08", "2026-12-20"), ("21 - 25 Dec", "2026-12-21", "2026-12-25"), ("26 Dec on", "2026-12-26", "2027-12-31")]
per = lambda d: next(n for n, a, b in PER if a <= d <= b); W["per"] = W.day.map(per); D["per"] = D.day.map(per); o = [p[0] for p in PER]; D["q"] = (D.z30 >= 1.5) & (D.z4 >= 1.5); D["r"] = D.z30 / D.z4
print(f"##### c75, windows to {W.day.max()}\n=== 1. windows, leads and prices ==="); a = W.groupby("per").agg(windows=("c", "size"), typical_30d_move=("s30", "median"), recent_vs_30d=("ratio", "median"), fills_a_window=("fills", "median")); q = D[D.q]; f = q.dropna(subset=["px"]).sort_values("L", ascending=False).groupby("c").first()
a["lead on 4h measure"] = D[D.z4 >= 1.5].groupby("per").c.nunique() / a.windows * 100; a["lead on 30d measure"] = D[D.z30 >= 1.5].groupby("per").c.nunique() / a.windows * 100; a["lead on both %"] = q.groupby("per").c.nunique() / a.windows * 100; a["median price at the first signal"] = f.groupby("per").px.median(); a["est. loss % there"] = f.groupby("per").loss.median() * 100; a["traded (<= 97.5c)"] = q[q.px <= .975].groupby("per").c.nunique(); print(a.reindex(o).round(2).T.to_string())
print("\n=== 2. like with like: average price paid by estimated loss (minutes with a 1.0+ lead on both). If competition were closing the gap, prices would rise down each column ==="); x = D[(D.z30 >= 1) & (D.z4 >= 1)].dropna(subset=["px"]).copy(); x["b"] = pd.cut(x.loss, [0, .003, .006, .01, .02, .04, .08], labels=["<0.3%", "0.3-0.6", "0.6-1", "1-2", "2-4", "4-8"])
u = x.groupby(["per", "b", "c"], observed=True).px.mean().reset_index(); print((u.groupby(["per", "b"], observed=True).px.mean() * 100).unstack().reindex(o).round(1).to_string()); print("windows behind each figure:"); print(u.groupby(["per", "b"], observed=True).size().unstack().reindex(o).to_string())
X = x.groupby(["c", "per"], as_index=False).agg(px=("px", "mean"), z30=("z30", "mean"), z4=("z4", "mean"), L=("L", "mean"), n=("px", "size")); X = X[(X.px > .5)]; y = np.log((1.001 - X.px)); C = np.column_stack([np.ones(len(X)), np.log(X.z30), np.log(X.z4), np.log(X.L)] + [(X.per == p).astype(float) for p in o[1:]]); b, *_ = np.linalg.lstsq(C, y, rcond=None); e = y - C @ b; cov = np.linalg.inv(C.T @ C) @ (C.T * e.values ** 2) @ C @ np.linalg.inv(C.T @ C); se = np.sqrt(np.diag(cov))
print("   regression of the gap to $1 on both leads, time left and period (one row per window). Gap against 22 Nov - 7 Dec at the same lead: " + "; ".join(f"{p}: x{np.exp(b[4 + i]):.2f} [{np.exp(b[4 + i] - 1.64 * se[4 + i]):.2f}-{np.exp(b[4 + i] + 1.64 * se[4 + i]):.2f}]" for i, p in enumerate(o[1:]))); print(f"   (power of each lead: 30-day {b[1]:.2f}, 4-hour {b[2]:.2f})")
print("\n=== 2.1 calm windows only, in every period (recent pace under 70% of the 30-day figure 2 hours before the end) ==="); cw = W[W.ratio < .7]; zz = pd.DataFrame({"calm windows": cw.groupby("per").size(), "lead on both": q[q.c.isin(cw.c)].groupby("per").c.nunique(), "median first price": f[f.index.isin(cw.c)].groupby("per").px.median(), "traded": q[(q.px <= .975) & q.c.isin(cw.c)].groupby("per").c.nunique()}).reindex(o).fillna(0).round(3); print(zz.to_string())
bw = W[W.ratio >= .7]; print("   the other windows:"); print(pd.DataFrame({"windows": bw.groupby("per").size(), "lead on both": q[q.c.isin(bw.c)].groupby("per").c.nunique(), "median first price": f[f.index.isin(bw.c)].groupby("per").px.median(), "traded": q[(q.px <= .975) & q.c.isin(bw.c)].groupby("per").c.nunique()}).reindex(o).fillna(0).round(3).to_string())
dt = q[q.px <= .975].groupby("day").c.nunique().reindex(sorted(W.day.unique()), fill_value=0); run = best = 0; runs = []
for d_, v in dt.items():
    if v == 0: run += 1
    elif run: runs.append((run, d_)); run = 0
print(f"\n   trades a day: average {dt[:'2026-12-25'].mean():.1f} to 25 Dec; quiet stretches before: " + (", ".join(f"{r_} day(s) ending before {d_}" for r_, d_ in runs)) + f"; now {run} days")
print("\n=== 3. the 30-day yardstick if the next days move like the last 5 (typical daily move, %) ===")
for a_, k in K.items():
    r2 = pd.Series(np.diff(np.log(k.c), prepend=np.nan) ** 2); last = r2[-7200:].mean(); n = k.n; o_ = []
    for dd in (0, 2, 4, 6, 8, 10, 14): keep = r2[n - 43200 + dd * 1440:]; o_.append(f"+{dd}d {math.sqrt((keep.sum() + last * dd * 1440) / 43200 * 1440) * 100:.2f}")
    print(f"   {a_}: " + ", ".join(o_) + f"   (pace of the last 5 days: {math.sqrt(last * 1440) * 100:.2f}; data to {pd.to_datetime(k.t0 + 60 * k.n, unit='s')} UTC)")
print("\n=== 4. a looser lead on the 30-day measure, 26 Dec on and before (windows traded at 97.5c or less | average estimated loss | break-even | lost) ===")
for k30 in (1.5, 1.25, 1.0, .75):
    s = []
    for n_, m_ in (("before", D.per != o[3]), ("26 Dec on", D.per == o[3])): t = D[m_ & (D.z30 >= k30) & (D.z4 >= 1.5) & (D.px <= .975)].sort_values("L", ascending=False).groupby("c").first(); s.append(f"{n_}: {len(t)} | {t.loss.mean() * 100:.1f}% | {(1 - t.px.mean()) * 100:.1f}% | {int((t.win == 0).sum())}" if len(t) else f"{n_}: 0")
    print(f"   30-day lead {k30}+: " + "   ".join(s))
