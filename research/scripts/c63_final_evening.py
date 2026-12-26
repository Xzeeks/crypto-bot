#!/usr/bin/env python3
"""c63_final_evening.py — the live touch rule on the LAST EVENING of the weekly and monthly "hit" ladders (asked 2026-12-26).

    python research/scripts/c63_final_evening.py [--data-dir research/data] > research/data/c63_final_evening.txt

In its last hours a weekly or monthly touch ladder settles exactly like the daily one: a level is hit or not before midnight New York. c47 tested
these ladders with days or weeks to go; this tests the live rule unchanged in their final hours.
Rule: sell upside = No on a level 3-7% above, 3-9h left, 24h move -4..+2%, not on Fed days; sell downside = No on a level 4-7% below, 2-6h left,
24h move >= -2%; both 2.25+ typical moves away for the time left (30-day volatility known at the day's start), No at 0.975 or less.
PART 1 real taker fills (No bought, or Yes sold, 15-75 s after each minute mark). PART 2 logged books since 2026-11-30, next to the daily ladder.
"""
import argparse, json, os, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=50); a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n); NY = ZoneInfo("America/New_York"); FEE = 0.01
FED = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")))["days"]); LIM = 0.975
class Px:
    def __init__(s, files):
        parts = []
        for f in files:
            if os.path.exists(P(f)): d = duckdb.connect(P(f), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
        k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); s.t0 = int(k.open_ts.iloc[0]); s.n = (int(k.open_ts.iloc[-1]) - s.t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - s.t0) // 60
        s.c, s.h, s.l = (np.full(s.n, np.nan) for _ in range(3)); s.c[i], s.h[i], s.l[i] = k.close.values, k.high.values, k.low.values; s.c = pd.Series(s.c).ffill(limit=5).values; s.sg = {}
    def at(s, t): i = (int(t) - s.t0) // 60 - 1; return s.c[i] if 0 <= i < s.n else np.nan
    def sigma(s, day):
        if day not in s.sg:
            m = [s.at(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp()) for d in (day - timedelta(days=j) for j in range(30, -1, -1))]; r = np.diff(np.log(m)); s.sg[day] = np.nanstd(r, ddof=1) if np.isfinite(r).sum() >= 25 else np.nan
        return s.sg[day]
def test(px, up, k, t, end):
    """(ok, moves, pct, r24) of the live rule at minute mark t."""
    s, s24, h = px.at(t), px.at(t - 86400), (end - t) / 3600; day = datetime.fromtimestamp(t, NY).date(); sg = px.sigma(day)
    if not (s > 0 and s24 > 0 and sg > 0): return False, np.nan, np.nan, np.nan
    pct = (k / s - 1 if up else 1 - k / s) * 100; mv = pct / (sg * 100 * np.sqrt(h / 24)); r24 = (s / s24 - 1) * 100
    ok = (3 <= h <= 9 and 3 <= pct <= 7 and -4 <= r24 <= 2 and str(day) not in FED) if up else (2 <= h <= 6 and 4 <= pct <= 7 and r24 >= -2); return ok and mv >= 2.25, mv, pct, r24
T, EV, KP = [], [], {}
for pre in ("btc", "eth", "sol", "xrp"):
    px = KP[pre] = Px([f"{pre}_hit_weekly.duckdb", f"{pre}_hit_monthly.duckdb", f"{pre}_hit.duckdb", f"{pre}_above.duckdb"])
    for fam in ("weekly", "monthly"):
        if not os.path.exists(P(f"{pre}_hit_{fam}.duckdb")): continue
        d = duckdb.connect(P(f"{pre}_hit_{fam}.duckdb"), read_only=True); cols = [c[0] for c in d.execute("DESCRIBE markets").fetchall()]; we = "window_end" if "window_end" in cols else "period_end"
        M = d.execute(f"SELECT *, {we} AS wend FROM markets WHERE outcome IS NOT NULL").df(); F = d.execute(f"SELECT f.condition_id, f.ts, CASE WHEN (f.token = m.no_token) THEN f.price ELSE 1 - f.price END AS no, f.size FROM fills f JOIN markets m USING (condition_id) WHERE f.ts > m.{we} - 33000 AND ((f.token = m.no_token AND f.side = 'BUY') OR (f.token = m.yes_token AND f.side = 'SELL')) ORDER BY 1, 2").df(); d.close()
        FG = {c: (g.ts.values, g.no.values, g["size"].values) for c, g in F.groupby("condition_id")}
        for end, g in M.groupby("wend"):
            end = int(end); i0, i1 = (end - 33000 - px.t0) // 60, (end - px.t0) // 60
            if datetime.fromtimestamp(end, NY).hour != 0 or i1 > px.n or i0 < 0: continue
            nm = str((datetime.fromtimestamp(end, NY) - timedelta(hours=1)).date()); EV.append((pre, fam, nm)); C = []; cand = 0
            for m in g.itertuples():
                up = m.direction == "↑"; f = FG.get(m.condition_id); hit = np.where((px.h[i0:i1] >= m.strike) if up else (px.l[i0:i1] <= m.strike))[0]; tt = px.t0 + 60 * (i0 + hit[0]) if len(hit) else np.inf; pre_hit = bool(m.outcome == 1 and not len(hit))
                if pre_hit: continue
                for t in range(end - 9 * 3600, end - 2 * 3600 + 1, 60):
                    if t >= tt: break
                    ok, mv, pct, r24 = test(px, up, m.strike, t, end)
                    if not ok: continue
                    cand += 1
                    if f is None: continue
                    x0, x1 = np.searchsorted(f[0], t + 15), np.searchsorted(f[0], t + 75); st = sh = 0.0
                    for p, z in zip(f[1][x0:x1], f[2][x0:x1]):
                        if 0.5 < p <= LIM + 1e-9 and st < a.cap: u = min(p * z, a.cap - st); st += u; sh += u / p
                    if st >= 5: C.append((t, pct, up, m.strike, mv, r24, st / sh, st, sh, 1 - int(m.outcome))); break
            EV[-1] += (cand > 0,)
            for side in (True, False):
                q = sorted(c for c in C if c[2] == side)
                if q: t, pct, up, k, mv, r24, p, st, sh, w = q[0]; T.append(dict(asset=pre.upper(), ladder=fam, night=nm, side="up" if up else "down", level=k, hrs=round((end - t) / 3600, 1), pct=round(pct, 1), moves=round(mv, 2), r24=round(r24, 1), price=round(p, 4), stake=round(st, 1), win=w, net=sh * w - st - sh * FEE * p * (1 - p)))
T = pd.DataFrame(T); EV = pd.DataFrame(EV, columns=["asset", "ladder", "night", "level_qualified"])
print("##### c63 PART 1: the live rule on the last evening of the weekly and monthly 'hit' ladders, real taker fills, $50 a trade")
print(EV.groupby(["asset", "ladder"]).agg(final_evenings=("night", "size"), first=("night", "min"), last=("night", "max"), with_a_far_enough_level=("level_qualified", "sum")).to_string())
s = lambda x: pd.Series(dict(trades=len(x), lost=int((x.win == 0).sum()), avg_price=round(x.price.mean(), 4), avg_stake=round(x.stake.mean()), median_moves=round(x.moves.median(), 2), net=round(x.net.sum(), 2), net_pct=round(x.net.sum() / x.stake.sum() * 100, 1)))
if len(T):
    print("\n" + T.groupby(["ladder", "asset"]).apply(s, include_groups=False).to_string()); print("\nall:", s(T).to_dict()); print("by price:"); print(T.groupby(pd.cut(T.price, [0, .9, .95, .976])).apply(s, include_groups=False).to_string()); print("\nevery trade:"); print(T.sort_values("night").round(2).to_string(index=False))
# ------------------------------------------------------------------ PART 2: books, weekly/monthly against the daily ladder on the same evening
c = sqlite3.connect(f"file:{P('books_period.sqlite')}?mode=ro", uri=True); mk = pd.read_sql("SELECT condition_id, family, asset, direction, strike, window_end FROM markets", c)
bk = pd.read_sql("SELECT b.ts, b.condition_id, b.best_bid, b.bids_json, m.family, m.asset, m.direction, m.strike, m.window_end FROM books b JOIN markets m USING (condition_id) WHERE b.ts BETWEEN m.window_end - 32400 AND m.window_end - 7200 AND b.best_bid IS NOT NULL", c); c.close()
AP = {"bitcoin": "btc", "ethereum": "eth", "solana": "sol", "xrp": "xrp"}; r = []
for x in bk.itertuples():
    ok, mv, pct, r24 = test(KP[AP[x.asset]], x.direction == "↑", x.strike, x.ts // 60 * 60, x.window_end); r.append((ok, mv, pct, sum((1 - p) * z for p, z in json.loads(x.bids_json) if 0.5 < 1 - p <= LIM + 1e-9)))
bk[["ok", "mv", "pct", "usd"]] = r; bk["no"] = 1 - bk.best_bid; bk["night"] = [str((datetime.fromtimestamp(e, NY) - timedelta(hours=1)).date()) for e in bk.window_end]
print(f"\n##### PART 2: logged order books, final evenings {sorted(bk.night.unique())}")
q = bk[bk.ok.astype(bool)]; print("levels far enough away by the live rule, by final evening:")
if len(q): print(q.groupby(["night", "family", "asset", "direction", "strike"]).agg(snaps=("ts", "size"), moves=("mv", "median"), no_min=("no", "min"), no_median=("no", "median"), snaps_at_limit=("no", lambda v: int((v <= LIM + 1e-9).sum())), usd_at_limit=("usd", lambda v: round(v[v > 0].median()) if (v > 0).any() else 0)).round(3).to_string())
pc = []
for f, assets in (("books.sqlite", ("bitcoin", "ethereum")), ("books_alts.sqlite", ("solana", "xrp"))):
    if not os.path.exists(P(f)): continue
    c = sqlite3.connect(f"file:{P(f)}?mode=ro", uri=True)
    for n_ in sorted(bk.night.unique()): pc.append(pd.read_sql("SELECT ts, asset, event_date AS night, direction, strike, best_bid AS dbid FROM books WHERE family='hit' AND event_date=? AND best_bid IS NOT NULL", c, params=(n_,)))
    c.close()
D = pd.concat([x for x in pc if len(x)]).astype({"ts": "int64", "strike": float}).sort_values("ts"); j = pd.merge_asof(bk.astype({"ts": "int64", "strike": float}).sort_values("ts"), D, on="ts", by=["asset", "night", "direction", "strike"], direction="nearest", tolerance=150).dropna(subset=["dbid"]); j["cheaper_c"] = (j.best_bid - j.dbid) * 100; j = j[(1 - j.dbid).between(.8, .995)]
print(f"\nthe SAME level at the same minute on the daily ladder, No between 80c and 99.5c: {len(j)} snapshots, {j.groupby(['night', 'asset', 'direction', 'strike', 'family']).ngroups} levels. How much cheaper No was on the longer ladder, cents (negative = dearer):")
if len(j): print(j.groupby(["family", "asset"]).cheaper_c.describe(percentiles=[.1, .5, .9]).round(2).to_string())
