#!/usr/bin/env python3
"""c76_hit_price_trend.py — are the daily 'hit' ladders getting more expensive for the same risk, as the 4-hour markets are (c75)? (asked 2026-12-30)
    python research/scripts/c76_hit_price_trend.py > research/data/c76_hit_price_trend.txt
Logged order books, the live rule's hours and 24-hour conditions, levels 1.5-5 typical moves away. One row per level and day (the average over its minutes). The gap to $1 (the best No
offer) is compared between periods at the same distance, hours left, recent pace, side, coin and evening group. Loss estimate: c70's model, all years."""
import contextlib, io, runpy
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("research/scripts/c70_sunday_and_quiet_evenings.py")
B = g["B"]; B = B[(B.mv >= 1.5) & (B.mv <= 5) & B.pa.notna()].copy(); P = [("15 - 30 Nov", "2026-11-15", "2026-11-30"), ("1 - 14 Dec", "2026-12-01", "2026-12-14"), ("15 - 25 Dec", "2026-12-15", "2026-12-25"), ("26 Dec on", "2026-12-26", "2027-12-31")]; o = [p[0] for p in P]
B["per"] = B.event_date.map(lambda d: next((n for n, a, b in P if a <= d <= b), None)); B = B[B.per.notna()]; print(f"##### c76, {B.event_date.min()} .. {B.event_date.max()}")
B["b"] = pd.cut(B.pa, [0, .005, .01, .02, .04, .08, .2], labels=["<0.5%", "0.5-1", "1-2", "2-4", "4-8", "8-20"]); u = B.groupby(["per", "b", "asset", "event_date", "up", "strike"], observed=True).no.mean().reset_index()
print("\n=== average best No price (cents) by estimated loss ==="); print((u.groupby(["per", "b"], observed=True).no.mean() * 100).unstack().reindex(o).round(1).to_string()); print("levels behind each figure:"); print(u.groupby(["per", "b"], observed=True).size().unstack().reindex(o).to_string())
X = B.groupby(["asset", "event_date", "up", "strike", "per"], as_index=False).agg(no=("no", "mean"), mv=("mv", "mean"), hrs=("hrs", "mean"), r=("r24", "mean"), dow=("dow", "first")); y = np.log(np.maximum(1.0005 - X.no, .0005))
def reg(X, y, per):
    C = np.column_stack([np.ones(len(X)), np.log(X.mv), np.log(X.hrs), np.log(X.r), X.up.astype(float), (X.asset == "bitcoin").astype(float), (X.dow == 6).astype(float), X.dow.isin([4, 5]).astype(float)] + [(X.per == p).astype(float) for p in per[1:]]); b, *_ = np.linalg.lstsq(C, y, rcond=None); e = (y - C @ b).values; A = np.linalg.pinv(C.T @ C); S = np.zeros((C.shape[1],) * 2)
    for d in X.event_date.unique(): m = (X.event_date == d).values; v = C[m].T @ e[m]; S += np.outer(v, v)
    se = np.sqrt(np.diag(A @ S @ A)); return "; ".join(f"{p}: x{np.exp(b[8 + i]):.2f} [{np.exp(b[8 + i] - 1.64 * se[8 + i]):.2f}-{np.exp(b[8 + i] + 1.64 * se[8 + i]):.2f}]" for i, p in enumerate(per[1:]))
print("\n=== the gap to $1 at the same distance, hours, pace, side, coin and evening, against 15 - 30 Nov (days are the unit; 90% range) ==="); print("   all levels: " + reg(X, y, o)); m = X.mv >= 2.25; print("   2.25+ moves: " + reg(X[m], y[m], o))
q = B[(B.mv >= 2.25) & np.where(B.up, B.pct >= 3, B.pct >= 4)]; a = q.groupby("per").agg(days=("event_date", "nunique"), minutes=("no", "size"), within=("no", lambda s: (s <= .975 + 1e-9).mean() * 100)); d = q[q.no <= .975 + 1e-9]; f = d.sort_values("ts").groupby(["asset", "up", "event_date", "per"], as_index=False).first(); n = B.groupby("per").event_date.nunique(); a["first trades a day"] = f.groupby("per").size() / n; a["avg price"] = f.groupby("per").no.mean(); a["est. loss %"] = f.groupby("per").pa.mean() * 100; a["margin (break-even less est. loss), points"] = (1 - a["avg price"]) * 100 - a["est. loss %"]
print("\n=== the live rule (2.25 moves every day), by period ==="); print(a.reindex(o).rename(columns={"within": "% of its minutes at 97.5c or less"}).round(2).T.to_string())
