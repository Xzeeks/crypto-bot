#!/usr/bin/env python3
"""c10_logger_audit.py — is the droplet book logger's data complete, accurate and usable?

    python research/scripts/c10_logger_audit.py research/data/books.sqlite --asset ethereum \
        --hit research/data/eth_hit.duckdb --above research/data/eth_above.duckdb

Checks, each against an independent source where one exists:
  A. Continuity   tick spacing (120s to 2026-11-29, 60s after), gaps > 5 min, uptime.
  B. Coverage     per event-day: outcomes logged vs markets Polymarket listed (fills DBs); books per tick.
  C. Spot         logged Binance spot vs the 1m kline for that minute (kline low/high and close).
  D. Book sanity  empty sides, crossed books, prices outside (0,1).
  E. Outcomes     touch ladder: logger's early-resolve mark vs resolved outcome. close ladder: provisional vs resolved.
  F. Books vs prints   every taker print vs the logged best bid/ask at the last snapshot before it (<= 150s earlier).
Ends with a PASS / CHECK line per test.
"""
import argparse, sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
NY = ZoneInfo("America/New_York")
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--asset", default="ethereum")
ap.add_argument("--hit", default=None); ap.add_argument("--above", default=None)
a = ap.parse_args()
verdict = []
def note(name, ok, msg): verdict.append((name, "PASS " if ok else "CHECK", msg))
fmt = lambda t: datetime.fromtimestamp(int(t), NY).strftime("%m-%d %H:%M")

con = sqlite3.connect(a.db)
b = pd.read_sql("SELECT ts, family, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask FROM books WHERE asset=?", con, params=(a.asset,))
sp = pd.read_sql("SELECT ts, price FROM spot WHERE asset=? ORDER BY ts", con, params=(a.asset,))
mk = pd.read_sql("SELECT * FROM markets WHERE asset=?", con, params=(a.asset,))
if b.empty: raise SystemExit("no rows for " + a.asset)
print(f"##### {a.asset}: {len(b):,} book rows, {fmt(b.ts.min())} .. {fmt(b.ts.max())} NY")

# ---------- A. continuity ----------
ticks = np.sort(b.ts.unique()); gaps = np.diff(ticks)
# the tick interval can change over the life of the log (120s to 2026-11-29, 60s after): expected ticks use the local interval, day by day
span = ticks[-1] - ticks[0]; cad = pd.Series(gaps).groupby(ticks[:-1] // 86400).transform("median").values
lost = (gaps[gaps > 300] - cad[gaps > 300]).sum(); expected = len(ticks) + int(round((gaps[gaps > 300] / cad[gaps > 300] - 1).sum()))
print(f"\n=== A. continuity ===\nticks {len(ticks):,} (expected ~{expected:,}); interval median {np.median(gaps):.0f}s (last 24h: {np.median(gaps[ticks[:-1] > ticks[-1] - 86400]):.0f}s), p99 {np.percentile(gaps, 99):.0f}s, max {gaps.max():.0f}s")
big = [(ticks[i], gaps[i]) for i in np.argsort(-gaps)[:8] if gaps[i] > 300]
for t, g in big: print(f"  gap {g/60:6.1f} min starting {fmt(t)} NY")
up = 1 - lost / span
print(f"gaps > 5 min: {(gaps > 300).sum()}; time not covered: {lost/3600:.1f}h of {span/3600:.0f}h -> uptime {up:.2%}")
print(f"spot rows {len(sp):,}; ticks with no spot: {len(set(ticks) - set(sp.ts))}")
note("A continuity", up > 0.99 and (gaps > 900).sum() == 0, f"uptime {up:.2%}, {(gaps > 300).sum()} gaps > 5 min, longest {gaps.max()/60:.0f} min")

# ---------- B. coverage ----------
print("\n=== B. coverage: outcomes logged per event-day vs markets listed by Polymarket ===")
logged = b.groupby(["family", "event_date"]).apply(lambda g: g[["direction", "strike"]].drop_duplicates().shape[0]).rename("logged").reset_index()
listed = []
for fam, path in (("hit", a.hit), ("above", a.above)):
    if not path: continue
    d = duckdb.connect(path, read_only=True)
    x = d.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, COUNT(*) AS listed FROM markets GROUP BY 1").df(); x["family"] = fam; listed.append(x); d.close()
cov = logged.merge(pd.concat(listed) if listed else pd.DataFrame(columns=["family", "event_date", "listed"]), on=["family", "event_date"], how="left")
cov["first_seen"] = cov.apply(lambda r: fmt(b[(b.family == r.family) & (b.event_date == r.event_date)].ts.min()), axis=1)
print(cov.pivot(index="event_date", columns="family", values=["logged", "listed", "first_seen"]).to_string())
short = cov[cov.listed.notna() & (cov.logged < cov.listed)]
per_tick = b.groupby(["ts", "family"]).size().unstack(fill_value=0)
print(f"books per tick: " + ", ".join(f"{c} median {int(per_tick[c].median())} min {int(per_tick[c].min())}" for c in per_tick.columns))
note("B coverage", short.empty, "all listed outcomes logged" if short.empty else f"{len(short)} event-days with fewer outcomes logged than listed (touch barriers hit before the first poll are expected)")

# ---------- C. spot ----------
kpath = a.hit or a.above
if kpath:
    d = duckdb.connect(kpath, read_only=True); kl = d.execute("SELECT open_ts, low, high, close FROM klines").df().set_index("open_ts"); d.close()
    s = sp.copy(); s["m"] = (s.ts // 60) * 60
    s = s.join(kl, on="m").dropna(subset=["close"])
    nxt = kl.reindex(s.m + 60); prv = kl.reindex(s.m - 60)
    lo = np.fmin(np.fmin(s.low.values, nxt.low.values), prv.low.values); hi = np.fmax(np.fmax(s.high.values, nxt.high.values), prv.high.values)
    inside = ((s.price.values >= lo * (1 - 1e-4)) & (s.price.values <= hi * (1 + 1e-4))).mean()
    dev = (s.price / s.close - 1).abs() * 100
    print(f"\n=== C. spot vs Binance 1m klines ({len(s):,} ticks with a kline) ===\ninside the minute's low-high range (±1 min): {inside:.2%}; "
          f"|spot/close - 1|: median {dev.median():.3f}%, p99 {dev.quantile(.99):.3f}%, max {dev.max():.3f}%")
    note("C spot", inside > 0.995 and dev.quantile(.99) < 0.5, f"{inside:.2%} inside kline range, p99 deviation {dev.quantile(.99):.2f}%")

# ---------- D. book sanity ----------
print("\n=== D. book sanity ===")
for fam, g in b.groupby("family"):
    crossed = (g.best_bid >= g.best_ask).mean(); bad = (((g.best_bid <= 0) | (g.best_bid >= 1)).sum() + ((g.best_ask <= 0) | (g.best_ask >= 1)).sum())
    print(f"{fam:5s} rows {len(g):,}: no bid {g.best_bid.isna().mean():.1%}, no ask {g.best_ask.isna().mean():.1%}, both empty {(g.best_bid.isna() & g.best_ask.isna()).mean():.1%}, "
          f"crossed/locked {crossed:.2%}, prices outside (0,1): {bad}")
crossed_all = (b.best_bid >= b.best_ask).mean()
note("D book sanity", crossed_all < 0.005, f"crossed/locked books {crossed_all:.2%} (one-sided books are normal on far strikes)")

# ---------- E. outcomes ----------
print("\n=== E. outcomes ===")
def wend(ed):
    d0 = datetime.fromisoformat(ed); return int((datetime(d0.year, d0.month, d0.day, tzinfo=NY) + timedelta(days=1)).timestamp())
if a.hit:
    d = duckdb.connect(a.hit, read_only=True)
    o = d.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, direction, strike, outcome FROM markets WHERE outcome IS NOT NULL").df(); d.close()
    h = mk[mk.family == "hit"].copy(); h["window_end"] = h.event_date.map(wend)
    # a pulled book is recorded as resolve_ts = time_of_404 - 7200; touched = pulled BEFORE the window end (untouched ones are pulled just after it)
    h = h[h.resolve_ts != h.window_end]
    h["mark_touched"] = (h.resolve_ts + 7200 < h.window_end).astype(int)
    j = h.merge(o, on=["event_date", "direction", "strike"])
    print("touch ladder — book pulled before the window end (rows) vs resolved outcome (cols: 0 = not touched, 1 = touched):")
    print(pd.crosstab(j.mark_touched, j.outcome).to_string())
    wrong = j[j.mark_touched != j.outcome]
    if len(wrong): print("disagreements:"); print(wrong[["event_date", "direction", "strike", "outcome", "mark_touched", "resolve_ts", "last_seen"]].head(12).to_string(index=False))
    note("E touch outcomes", len(wrong) == 0, f"{len(j) - len(wrong)}/{len(j)} marks agree" + ("" if len(wrong) == 0 else " — evaluators must keep using the fills DB outcome, not the mark"))
if a.above:
    d = duckdb.connect(a.above, read_only=True)
    o = d.execute("SELECT CAST(event_date AS VARCHAR) AS event_date, strike, outcome FROM markets WHERE outcome IS NOT NULL").df(); d.close()
    ab = b[(b.family == "above") & (b.ts <= b.resolve_ts)]
    last = ab.loc[ab.groupby(["event_date", "strike"]).ts.idxmax()]
    last = last[last.resolve_ts - last.ts < 900].assign(prov=lambda x: (x.spot > x.strike).astype(int))
    j = last.merge(o, on=["event_date", "strike"]); wrong = j[j.prov != j.outcome]
    print(f"close ladder — provisional outcome from logged spot at the print vs resolved: {len(j) - len(wrong)}/{len(j)} agree")
    if len(wrong): print(wrong[["event_date", "strike", "spot", "outcome"]].to_string(index=False))
    note("E close outcomes", len(wrong) <= 1, f"{len(j) - len(wrong)}/{len(j)} agree (a strike within a few $ of spot at noon can legitimately differ)")

# ---------- F. books vs prints ----------
print("\n=== F. taker prints vs the logged book just before them ===")
for fam, path in (("hit", a.hit), ("above", a.above)):
    if not path: continue
    d = duckdb.connect(path, read_only=True)
    dircol = "m.direction" if fam == "hit" else "''"
    f = d.execute(f"""SELECT CAST(m.event_date AS VARCHAR) AS event_date, {dircol} AS direction, m.strike, f.ts, f.price, f.size, f.side, (f.token = m.yes_token) AS is_yes
                      FROM fills f JOIN markets m USING (condition_id) WHERE f.ts >= {int(b.ts.min())} AND f.ts <= {int(b.ts.max())}""").df(); d.close()
    if f.empty: print(f"{fam}: no prints in the logged period"); continue
    f["p_yes"] = np.where(f.is_yes, f.price, 1 - f.price); f["buy_yes"] = np.where(f.is_yes, f.side == "BUY", f.side == "SELL")
    g = b[b.family == fam][["ts", "event_date", "direction", "strike", "best_bid", "best_ask"]].rename(columns={"ts": "snap_ts"}).sort_values("snap_ts")
    g["direction"] = g.direction.fillna("")
    w = g.groupby(["event_date", "direction", "strike"]).snap_ts.agg(t0="min", t1="max").reset_index()
    n_all = len(f); f = f.merge(w, on=["event_date", "direction", "strike"], how="left")
    f = f[(f.ts >= f.t0) & (f.ts <= f.t1 + 150)]
    print(f"{fam:5s} {n_all - len(f):,} of {n_all:,} prints fall outside the logging window of their market (event not yet polled, or already resolved) and are excluded")
    m = pd.merge_asof(f.sort_values("ts"), g, left_on="ts", right_on="snap_ts", by=["event_date", "direction", "strike"], tolerance=150, direction="backward")
    matched = m.dropna(subset=["snap_ts"])
    ref = np.where(matched.buy_yes, matched.best_ask, matched.best_bid)
    diff = pd.Series(np.where(matched.buy_yes, matched.p_yes - ref, ref - matched.p_yes), index=matched.index).dropna()
    usd = (matched["size"] * matched.p_yes).reindex(diff.index)
    w1 = (diff.abs() <= 0.0101).mean(); w3 = (diff.abs() <= 0.0301).mean()
    print(f"{fam:5s} prints {len(f):,}; with a snapshot <= 150s before: {len(matched)/len(f):.1%}; of those with a quote on that side {len(diff):,}: "
          f"within 1c of the logged quote {w1:.1%}, within 3c {w3:.1%}; median |diff| {diff.abs().median():.4f}; $-weighted mean diff {np.average(diff, weights=usd):+.4f} "
          f"(positive = print worse for the taker than the logged quote)")
    note(f"F {fam} prints", len(matched) / len(f) > 0.9 and w3 > 0.85, f"{len(matched)/len(f):.0%} of prints have a book, {w1:.0%} within 1c, {w3:.0%} within 3c")

# ---------- G. trade databases: are the stored trades and outcomes complete? ----------
print("\n=== G. trade databases (completeness of stored trades, outcomes and listings) ===")
import time as _time
_now = int(_time.time())
for fam, path, endcol in (("hit", a.hit, "window_end"), ("above", a.above, "resolve_ts")):
    if not path: continue
    d = duckdb.connect(path, read_only=True)
    v = d.execute(f"""SELECT m.condition_id, CAST(m.event_date AS VARCHAR) AS event_date, m.question, m.volume AS vol, m.outcome, m.closed, m.{endcol} AS end_ts,
                             COUNT(f.ts) AS n, COALESCE(SUM(f.size), 0) AS shares FROM markets m LEFT JOIN fills f USING (condition_id) GROUP BY ALL""").df()
    has_pulls = d.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'pulls'").fetchone()[0] > 0
    pl = d.execute("SELECT condition_id, complete FROM pulls").df() if has_pulls else pd.DataFrame(columns=["condition_id", "complete"])
    d.close()
    ended = v[v.end_ts < _now - 6 * 3600]
    # 1. Polymarket's listed volume is in shares, and taker trades cover all of it, so shares stored / listed volume should be 1.00
    e = ended[ended.vol >= 50].assign(r=lambda x: x.shares / x.vol); short = e[e.r < 0.97]
    miss = (short.vol - short.shares).sum() / max(e.vol.sum(), 1)
    # 2. markets that ended but were never re-listed afterwards (no outcome, stale volume -> check 1 cannot see them)
    unres = ended[ended.outcome.isna() | ~ended.closed.astype(bool)]
    # 3. markets that ended but whose trades were last fetched while they were still trading
    early = ended.merge(pl, on="condition_id", how="left"); early = early[early.complete.notna() & ~early.complete.astype(bool)]
    # 4. calendar days with no event between the first and the last
    days = pd.to_datetime(v.event_date).dt.date; gaps = sorted(set(pd.date_range(days.min(), days.max()).date) - set(days))
    # 5. window end is midnight (hit) / noon (above) New York time
    want = 0 if fam == "hit" else 12
    badend = v[[datetime.fromtimestamp(int(t), NY).hour != want for t in v.end_ts]]
    print(f"{fam:5s} {len(v):,} markets on {days.nunique()} event-days, {int(v.n.sum()):,} trades; ended markets with volume: {len(e):,}, shares stored / listed volume median {e.r.median():.3f}, lowest {e.r.min():.3f}")
    print(f"      trades missing (ratio < 0.97): {len(short)} markets on {short.event_date.nunique()} days = {miss:.2%} of all shares" + ("" if short.empty else "; days: " + ", ".join(sorted(short.event_date.unique())[:10])))
    print(f"      ended without an outcome / still marked open: {len(unres)} markets" + ("" if unres.empty else " on " + ", ".join(sorted(unres.event_date.unique())[:10])))
    print(f"      ended but trades last fetched before the end: {len(early)} markets" + ("" if early.empty else " on " + ", ".join(sorted(early.event_date.unique())[:10])) + ("" if has_pulls else "  (no pulls table yet — run the pull script once)"))
    print(f"      event-days missing between first and last: {len(gaps)}" + ("" if not gaps else ": " + ", ".join(str(x) for x in gaps[:12])))
    print(f"      markets whose end is not {'midnight' if fam == 'hit' else 'noon'} New York time: {len(badend)}" + ("" if badend.empty else " on " + ", ".join(sorted(badend.event_date.unique())[:6])))
    ok = short.empty and unres.empty and early.empty and badend.empty and has_pulls
    note(f"G {fam} trades", ok, "complete" if ok else f"{len(short)} markets short of trades, {len(unres)} unresolved, {len(early)} fetched early, {len(badend)} wrong end time" + ("" if has_pulls else ", no pulls table"))
    recent = [g_ for g_ in gaps if (datetime.now(NY).date() - g_).days <= 45]
    if recent: note(f"G {fam} days", False, f"{len(recent)} recent event-days absent ({recent[0]} .. {recent[-1]}) — re-run the pull")
    elif gaps: print(f"      (older absent days are retried by every pull; if they stay absent Polymarket did not list them)")
# the same 1m candle must be identical in both trade databases (a half-formed candle stored at pull time would differ)
if a.hit and a.above:
    d1 = duckdb.connect(a.hit, read_only=True); k1 = d1.execute("SELECT open_ts, high, low, close FROM klines").df(); d1.close()
    d2 = duckdb.connect(a.above, read_only=True); k2 = d2.execute("SELECT open_ts, high, low, close FROM klines").df(); d2.close()
    j = k1.merge(k2, on="open_ts", suffixes=("", "_2")); dif = j[(j.close != j.close_2) | (j.high != j.high_2) | (j.low != j.low_2)]
    gk = np.diff(np.sort(k2.open_ts.values)); holes = int((gk > 60).sum())
    print(f"candles: {len(j):,} minutes present in both trade databases, {len(dif)} differ; gaps in the close-ladder candles: {holes}")
    if len(dif): print("      differing minutes (NY): " + ", ".join(fmt(t) for t in dif.open_ts.head(12)))
    note("G candles", len(dif) == 0 and holes == 0, f"{len(dif)} minutes differ between databases, {holes} gaps")
# logger side: a close-ladder market must be logged up to its print (a stray 404 from the exchange would stop it early, for good)
ab_ = b[b.family == "above"]
if len(ab_):
    lastrow = ab_.groupby(["event_date", "strike"]).agg(last=("ts", "max"), rts=("resolve_ts", "first"), n=("ts", "size"), first=("ts", "min")).reset_index()
    done = lastrow[lastrow.rts < b.ts.max() - 600]; stopped = done[done["last"] < done.rts - 300]
    tk = np.sort(ab_.ts.unique()); exp = np.searchsorted(tk, lastrow["last"].values, "right") - np.searchsorted(tk, lastrow["first"].values, "left")   # ticks the logger ran between a market's first and last row
    thin = lastrow[(lastrow.n < 0.98 * exp) & (exp > 50)]
    print(f"logger close ladder: {len(done)} finished markets, logging stopped more than 5 min before the print on {len(stopped)}; markets missing more than 2% of their snapshots: {len(thin)}")
    if len(stopped): print(stopped.assign(stopped_at=stopped["last"].map(fmt), print_at=stopped.rts.map(fmt))[["event_date", "strike", "stopped_at", "print_at"]].head(10).to_string(index=False))
    note("G logger to print", stopped.empty and thin.empty, f"{len(stopped)} markets stopped early, {len(thin)} thin")

print("\n=== verdict ===")
for n, s, msg in verdict: print(f"{s} {n:18s} {msg}")
