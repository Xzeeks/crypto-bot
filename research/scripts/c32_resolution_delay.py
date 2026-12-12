#!/usr/bin/env python3
"""c32_resolution_delay.py — how long after a market ends does Polymarket actually resolve it (and so release the cash)?

    python research/scripts/c32_resolution_delay.py [--data-dir research/data] [--report-only]

For every event-day already stored in the trade databases (daily touch ladder and daily close ladder, ETH and BTC) it asks
Polymarket's Gamma API for the event again and records, per market: whether it is closed, when it closed (closedTime) and when it
was due to end (endDate). Stored in <data-dir>/resolution.duckdb (table res). Then prints the distribution of the delay
closedTime - endDate. A touch level that was hit closes early (Polymarket resolves it at the touch), so its delay is negative;
those are reported separately, because the live book's wins are levels that were NOT hit and are paid only after the day ends.
Read-only against Polymarket; about 650 requests, a few minutes. Progress is one line; details go to <data-dir>/c32_resolution.log.
"""
import argparse, json, os, sys, time
from datetime import datetime, timezone
import duckdb, numpy as np, pandas as pd, requests
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--report-only", action="store_true"); ap.add_argument("--pause", type=float, default=0.15)
a = ap.parse_args(); P = lambda n: os.path.join(a.data_dir, n); GAMMA = "https://gamma-api.polymarket.com"; S = requests.Session()
PRE = {"ethereum": "eth", "bitcoin": "btc"}
SLUG = {"hit": lambda s, d: f"what-price-will-{s}-hit-on-{d.strftime('%B').lower()}-{d.day}-{d.year}", "above": lambda s, d: f"{s}-above-on-{d.strftime('%B').lower()}-{d.day}-{d.year}"}
def get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429: time.sleep(2 + 2 * i); continue
            r.raise_for_status(); return r.json()
        except Exception:
            if i == tries - 1: raise
            time.sleep(1 + i)
def ts(s):
    """'2026-12-11T05:00:00Z' or '2026-12-11 05:29:44.003937+00' -> unix seconds; None if absent or unreadable."""
    if not s: return None
    s = str(s).strip().replace("Z", "+00:00").replace(" ", "T", 1)
    if s.endswith("+00"): s += ":00"
    if "." in s:                                   # trim fractional seconds to 6 digits so fromisoformat accepts it
        head, rest = s.split(".", 1); tz = ""
        for sep in ("+", "-"):
            if sep in rest: frac, tz = rest.split(sep, 1); tz = sep + tz; break
        else: frac = rest
        s = f"{head}.{frac[:6].ljust(6, '0')}{tz}"
    try:
        d = datetime.fromisoformat(s); return int((d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp())
    except Exception: return None

con = duckdb.connect(P("resolution.duckdb"))
con.execute("CREATE TABLE IF NOT EXISTS res(asset TEXT, family TEXT, event_date DATE, market_id TEXT, question TEXT, closed BOOLEAN, closed_ts BIGINT, end_ts BIGINT, yes_price DOUBLE, fetched_ts BIGINT, PRIMARY KEY(asset, family, market_id))")
if not a.report_only:
    log = open(P("c32_resolution.log"), "w"); jobs = []
    for asset, pre in PRE.items():
        for fam in ("hit", "above"):
            p = P(f"{pre}_{fam}.duckdb")
            if not os.path.exists(p): continue
            d = duckdb.connect(p, read_only=True); dates = [r[0] for r in d.execute("SELECT DISTINCT event_date FROM markets ORDER BY 1").fetchall()]; d.close()
            done = {r[0] for r in con.execute("SELECT DISTINCT event_date FROM res WHERE asset=? AND family=? GROUP BY event_date HAVING bool_and(closed)", [asset, fam]).fetchall()}
            jobs += [(asset, fam, x) for x in dates if x not in done]           # days fully closed on an earlier run are not asked for again
    t0 = time.time(); errs = 0
    for i, (asset, fam, d_) in enumerate(jobs):
        print(f"\r\033[K[{i * 100 // max(len(jobs), 1):3d}%] {i + 1} of {len(jobs)}: {asset} {fam} {d_}", end="", flush=True)
        try:
            ev = get(f"{GAMMA}/events", {"slug": SLUG[fam](asset, d_)})
            if not ev: log.write(f"{asset} {fam} {d_}: no event\n"); continue
            rows = []
            for m in ev[0].get("markets", []):
                closed = bool(m.get("closed")); ct = ts(m.get("closedTime"))
                if closed and ct is None:                                      # the event listing can omit it: ask for the market itself
                    try: ct = ts(get(f"{GAMMA}/markets/{m.get('id')}").get("closedTime")); time.sleep(a.pause)
                    except Exception as e: log.write(f"{asset} {fam} {d_} market {m.get('id')}: {e}\n")
                pr = m.get("outcomePrices"); pr = json.loads(pr) if isinstance(pr, str) else (pr or [])
                try: yp = float(pr[0])
                except Exception: yp = None
                rows.append((asset, fam, d_, str(m.get("id")), m.get("question"), closed, ct, ts(m.get("endDate")), yp, int(time.time())))
            con.executemany("INSERT OR REPLACE INTO res VALUES (?,?,?,?,?,?,?,?,?,?)", rows); log.write(f"{asset} {fam} {d_}: {len(rows)} markets, {sum(r[5] for r in rows)} closed\n")
        except Exception as e:
            errs += 1; log.write(f"{asset} {fam} {d_}: ERROR {e}\n")
        time.sleep(a.pause)
    log.close(); print(f"\r\033[K[100%] fetched {len(jobs)} event-days in {int(time.time() - t0) // 60} min, {errs} errors (see {P('c32_resolution.log')})")

R = con.execute("SELECT * FROM res").df()
if R.empty: sys.exit("nothing stored yet")
now = time.time(); R["delay_h"] = (R.closed_ts - R.end_ts) / 3600; R["month"] = pd.to_datetime(R.event_date).dt.strftime("%Y-%m"); R["event_date"] = pd.to_datetime(R.event_date).dt.strftime("%Y-%m-%d")
ended = R[R.end_ts < now - 3600]
out = [f"##### resolution delays: {len(R):,} markets on {R.groupby(['asset', 'family']).event_date.nunique().sum():,} asset-event-days ({R.event_date.min()} .. {R.event_date.max()}); delay = closed time - scheduled end, hours"]
late = ended[ended.closed & ended.closed_ts.notna() & (ended.delay_h > -0.05)]            # closed at or after the scheduled end: the ones that pay after the day is over
early = ended[ended.closed & ended.closed_ts.notna() & (ended.delay_h <= -0.05)]
def dist(x):
    q = x.delay_h; return {"markets": len(x), "median h": round(q.median(), 2), "90% within h": round(q.quantile(0.9), 2), "99% within h": round(q.quantile(0.99), 2), "longest h": round(q.max(), 1),
                           "over 1h %": round((q > 1).mean() * 100, 1), "over 6h %": round((q > 6).mean() * 100, 2), "over 24h %": round((q > 24).mean() * 100, 2), "over 72h %": round((q > 72).mean() * 100, 2)}
rows = [dict(ladder=f, asset=s, **dist(g)) for (f, s), g in late.groupby(["family", "asset"])]
out += ["", "markets that closed at or after their scheduled end (for the touch ladder: levels that were not hit):", pd.DataFrame(rows).to_string(index=False)]
out += ["", f"touch levels closed early (hit during the day, resolved at the touch): {len(early[early.family == 'hit']):,}; close-ladder markets closed early: {len(early[early.family == 'above']):,}"]
op = ended[~ended.closed]
out += ["", f"ended more than an hour ago and still not closed: {len(op)}"]
if len(op): out.append(op.assign(hours_since_end=((now - op.end_ts) / 3600).round(1))[["asset", "family", "event_date", "question", "yes_price", "hours_since_end"]].sort_values("hours_since_end", ascending=False).head(30).to_string(index=False))
nt = ended[ended.closed & ended.closed_ts.isna()]
if len(nt): out.append(f"\nclosed but with no closing time recorded by Polymarket: {len(nt)} (left out of the delay figures)")
bm = late.groupby(["family", "month"]).delay_h.agg(markets="size", median="median", p99=lambda q: q.quantile(0.99), longest="max").round(2).reset_index()
out += ["", "by month (all assets):", bm.to_string(index=False)]
w = late.sort_values("delay_h", ascending=False).head(15)
out += ["", "the fifteen slowest:", w[["asset", "family", "event_date", "question", "delay_h"]].round(1).to_string(index=False)]
# per event-day: when did the LAST market of the day close? (the day's cash is whole only then)
dl = late.groupby(["family", "asset", "event_date"]).delay_h.max()
out += ["", "per event-day, hours until the day's last market closed: " + "; ".join(f"{f}: median {g.median():.2f}h, 95% within {g.quantile(0.95):.1f}h, longest {g.max():.1f}h" for f, g in dl.groupby(level=0))]
txt = "\n".join(out); open(P("c32_resolution.txt"), "w").write(txt + "\n")
print(f"report written to {P('c32_resolution.txt')}")
