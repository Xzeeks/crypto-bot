#!/usr/bin/env python3
"""c46_copy_tracker.py — forward PAPER test of copying one wallet's trades (built 2026-12-13 after c45). No orders are placed.

    python research/scripts/c46_copy_tracker.py [--data-dir research/data] [--wallets 0x..] > research/data/c46_copy_tracker.txt

Each run (the check-in runs it): pulls the wallet's new fills from Polymarket's Data API, works out what a copier would have paid, and
scores the copies as markets resolve. State is kept in <data-dir>/copy_tracker.duckdb, so the record builds up run by run.
The rule is c45's, frozen 2026-12-13, and only fills from that day on count:
  * each fill is read as a bet: a BUY of a token, or a SELL = buying the market's other token at 1 - price;
  * the copier buys the same token at the price of the first purchase anyone else made of it at least 5 minutes after the wallet's
    fill; no such purchase within 6 hours (or before the market ends) = no copy;
  * held to resolution; taker fee taken as 0.01 x shares x price x (1 - price).
Two paper books:  PROPORTIONAL  every fill copied at --scale of the wallet's size, skipping copies under Polymarket's 5-share minimum;
                  FLAT          one --stake bet per market, side and New York day, after the wallet's first fill there.
Markets are sorted into the BTC/ETH ladders (what c45 tested) and everything else the wallet trades (reported apart, not tested before).
Default wallet: 0xf705..3ca7, the pure-taker wallet at the top of c40/c44. Its record so far is mostly from falling months (c45): the
point of this tracker is to see what a copy does when that changes. If anything fails (network, a changed API field) the script says
so in its output and still exits cleanly, so it never stops the check-in.
"""
import argparse, json, os, re, sys, time, traceback
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import duckdb, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--wallets", default="0xf705fa045201391d9632b7f3cde06a5e24453ca7")
ap.add_argument("--freeze", default="2026-12-13", help="only the wallet's fills from this New York day on are tracked"); ap.add_argument("--delay", type=int, default=300); ap.add_argument("--max-wait", type=float, default=6)
ap.add_argument("--scale", type=float, default=0.03); ap.add_argument("--stake", type=float, default=50); ap.add_argument("--fee-rate", type=float, default=0.01); ap.add_argument("--min-shares", type=float, default=5)
ap.add_argument("--db", default=None); ap.add_argument("--no-pull", action="store_true", help="report from what is already stored")
a = ap.parse_args(); NY = ZoneInfo("America/New_York"); DATA = "https://data-api.polymarket.com"; GAMMA = "https://gamma-api.polymarket.com"
WL = [w.strip().lower() for w in a.wallets.split(",") if w.strip()]; FREEZE_TS = int(datetime.fromisoformat(a.freeze).replace(tzinfo=NY).timestamp())
NOW = lambda: int(time.time())
def get(url, params=None, tries=5):
    import requests
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "crypto-bot-research/1.0"})
            if r.status_code == 429: time.sleep(float(r.headers.get("Retry-After", 2 + 2 * i))); continue
            if r.status_code >= 500: time.sleep(1 + 2 * i); continue
            r.raise_for_status(); return r.json()
        except Exception:
            if i == tries - 1: raise
            time.sleep(1 + i)
    raise RuntimeError(f"no answer from {url}")
def family(slug):
    s = (slug or "").lower(); m = re.match(r"what-price-will-(bitcoin|ethereum)-hit-(.*)", s)
    if m:
        r_ = m.group(2)
        if r_.startswith("on-"): return "daily touch ladder"
        if r_.startswith("in-"): return "monthly touch ladder"
        if r_.startswith("before-") or r_.startswith("by-"): return "other crypto markets"           # yearly / open-dated touch ladders: not one of the four ladders studied
        return "weekly touch ladder"
    if re.match(r"(bitcoin|ethereum)-above-on-", s): return "daily close ladder"
    return "other crypto markets" if re.search(r"(bitcoin|btc|ethereum|eth|solana|sol|xrp|dogecoin|doge|crypto|hype|bnb)", s) else "non-crypto markets"
def jl(v): return json.loads(v) if isinstance(v, str) else (v or [])
def iso_ts(s):
    try: return int(datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp())
    except Exception: return None

def pull(db, notes):
    for w in WL:
        last = db.execute("SELECT max(ts) FROM fills WHERE wallet = ?", [w]).fetchone()[0]; start = max(FREEZE_TS, (last or 0) - 3600); cursor = None; new = 0
        for _ in range(60):
            p = {"user": w, "taker_only": "false", "start": start, "limit": 1000}
            if cursor: p["cursor"] = cursor
            j = get(f"{DATA}/v2/trades", p); rows = j.get("data") or []
            for t in rows:
                ts = int(t["timestamp"])
                if ts < FREEZE_TS: continue
                key = f"{t.get('transaction_hash')}|{t.get('token_id')}|{t.get('side')}|{t.get('price')}|{t.get('size')}|{ts}"
                if db.execute("SELECT 1 FROM fills WHERE k = ?", [key]).fetchone(): continue
                db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?)", [key, w, ts, str(t.get("token_id")), t.get("condition_id"), str(t.get("side")).upper(), float(t["price"]), float(t["size"]), t.get("slug"), t.get("event_slug"), t.get("title")]); new += 1
            pg = j.get("pagination") or {}; cursor = pg.get("next_cursor")
            if not rows or not cursor or pg.get("has_more") is False: break
        notes.append(f"{w[:6]}..{w[-4:]}: {new} new fill(s) stored")
    # market details (tokens, end, outcome) from Gamma, one call per event; refresh events that still have an open market
    need = [r[0] for r in db.execute("""SELECT DISTINCT f.event_slug FROM fills f LEFT JOIN markets m ON (m.token0 = f.token_id OR m.token1 = f.token_id) WHERE f.event_slug IS NOT NULL AND (m.slug IS NULL OR (NOT m.closed AND m.fetched_ts < ?))""", [NOW() - 1800]).fetchall()]
    for es in need:
        try: ev = get(f"{GAMMA}/events", {"slug": es})
        except Exception as e: notes.append(f"event {es}: {type(e).__name__}"); continue
        for e in (ev if isinstance(ev, list) else [ev]):
            for m in (e or {}).get("markets") or []:
                toks = [str(x) for x in jl(m.get("clobTokenIds"))]; prices = [float(x) for x in jl(m.get("outcomePrices"))] if jl(m.get("outcomePrices")) else []
                if len(toks) != 2: continue
                closed = bool(m.get("closed")); settled = closed and len(prices) == 2 and max(prices) >= 0.99 and min(prices) <= 0.01
                db.execute("INSERT OR REPLACE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?)", [m.get("slug"), es, m.get("conditionId"), m.get("question"), toks[0], toks[1], iso_ts(m.get("endDate")), closed,
                           (prices[0] if settled else None), (prices[1] if settled else None), NOW()])
        time.sleep(0.1)
    # copy prices: for each market with fills still waiting, other people's purchases after the fill
    pend = db.execute("""SELECT f.k, f.wallet, f.ts, f.token_id, f.side, f.price, f.condition_id, m.token0, m.token1, m.end_ts FROM fills f JOIN markets m ON (m.token0 = f.token_id OR m.token1 = f.token_id) LEFT JOIN copies c ON c.k = f.k WHERE c.k IS NULL OR c.status = 'pending'""").df()
    for cid, g in pend.groupby("condition_id"):
        oldest = int(g.ts.min()); prints = []; cursor = None
        try:
            for _ in range(40):
                p = {"condition": cid, "taker_only": "true", "limit": 1000}
                if cursor: p["cursor"] = cursor
                j = get(f"{DATA}/v2/trades", p); rows = j.get("data") or []
                prints += [(int(t["timestamp"]), str(t.get("token_id")), str(t.get("side")).upper(), float(t["price"]), (t.get("proxy_wallet") or "").lower()) for t in rows]
                pg = j.get("pagination") or {}; cursor = pg.get("next_cursor")
                if not rows or not cursor or pg.get("has_more") is False or min(int(t["timestamp"]) for t in rows) < oldest: break
        except Exception as e: notes.append(f"prints for {str(cid)[:12]}: {type(e).__name__}"); continue
        buys = sorted((ts, tok, px) for ts, tok, side, px, wl in prints if side == "BUY" and wl not in WL)
        for r in g.itertuples():
            target = r.token_id if r.side == "BUY" else (r.token1 if r.token_id == r.token0 else r.token0); wpx = r.price if r.side == "BUY" else 1 - r.price
            lim = min(r.ts + a.delay + a.max_wait * 3600, r.end_ts or 9e18); hit = next(((ts, px) for ts, tok, px in buys if tok == target and r.ts + a.delay <= ts <= lim), None)
            status = "copied" if hit else ("pending" if NOW() < lim + 900 else "no print")
            db.execute("INSERT OR REPLACE INTO copies VALUES (?,?,?,?,?,?)", [r.k, target, wpx, hit[1] if hit else None, hit[0] if hit else None, status])

def report(db, notes):
    X = db.execute("""SELECT f.*, c.target, c.wpx, c.cpx, c.cts, c.status, m.question, m.end_ts, m.closed, m.token0, m.p0, m.p1 FROM fills f LEFT JOIN copies c USING (k) LEFT JOIN markets m ON (m.token0 = f.token_id OR m.token1 = f.token_id)""").df()
    print(f"##### c46 copy tracker (PAPER; rule frozen {a.freeze}; no orders are placed) - run {datetime.now(NY).strftime('%Y-%m-%d %H:%M')} New York")
    for n in notes: print("   " + n)
    if X.empty: print(f"no fills by the tracked wallet(s) since {a.freeze} yet"); return
    X["family"] = [family(s) for s in X.event_slug]; X["ladder"] = X.family.str.contains("ladder"); X["day"] = pd.to_datetime(X.ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    X["payoff"] = [None if pd.isna(p0) or pd.isna(tg) else (p0 if tg == t0 else p1) for p0, p1, tg, t0 in zip(X.p0, X.p1, X.target, X.token0)]; X["payoff"] = X.payoff.astype(float)
    X["wusd"] = X.wpx * X["size"]; C = X[X.status == "copied"].copy()
    for w in WL:
        x = X[X.wallet == w]; last = x.ts.max() if len(x) else None
        print(f"\nwallet {w[:6]}..{w[-4:]}: {len(x):,} fills since {a.freeze} on {x.slug.nunique()} markets; last fill {datetime.fromtimestamp(last, NY).strftime('%m-%d %H:%M') if last else 'none'}"
              + ("   ** no fills for over 3 days: the wallet may have stopped or moved **" if last and NOW() - last > 3 * 86400 else ""))
        print("   copies: " + "; ".join(f"{k}: {v}" for k, v in x.status.fillna("market details not fetched yet").value_counts().items()))
    if C.empty: print("\nno copies priced yet (a copy needs someone else's purchase at least 5 minutes after the wallet's fill)"); return
    C["sh_p"] = C["size"] * a.scale; C["ok_p"] = C.sh_p >= a.min_shares; C["cost_p"] = C.sh_p * C.cpx; C["fee_p"] = a.fee_rate * C.sh_p * C.cpx * (1 - C.cpx); C["pnl_p"] = C.sh_p * (C.payoff - C.cpx) - C.fee_p; C["wpnl"] = C["size"] * (C.payoff - C.wpx)
    Fl = C.sort_values("ts").groupby(["slug", "target", "day"], as_index=False).first(); Fl["sh"] = a.stake / Fl.cpx; Fl["fee"] = a.fee_rate * Fl.sh * Fl.cpx * (1 - Fl.cpx); Fl["pnl"] = Fl.sh * (Fl.payoff - Fl.cpx) - Fl.fee
    print(f"\nprice paid on copied fills: wallet {C.wusd.sum() / C['size'].sum():.4f}, copier {(C.cpx * C['size']).sum() / C['size'].sum():.4f} (c45's replay: about half a cent more); median wait for the copy {((C.cts - C.ts) / 60).median():.0f} min")
    def block(sel, title):
        c = C[sel(C)]; f = Fl[sel(Fl)]
        if c.empty: print(f"\n=== {title}: nothing yet ==="); return
        cr = c[c.payoff.notna()]; fr = f[f.payoff.notna()]; cp = cr[cr.ok_p]
        print(f"\n=== {title} ===")
        rows = [{"book": "the wallet itself (these fills, its own prices)", "bets": len(cr), "resolved stake $": round(cr.wusd.sum()), "net $": round(cr.wpnl.sum()), "return %": round(cr.wpnl.sum() / cr.wusd.sum() * 100, 1) if cr.wusd.sum() else None, "still open: bets": len(c) - len(cr), "open stake $": round(c[c.payoff.isna()].wusd.sum())},
                {"book": f"PROPORTIONAL copy at {a.scale:.0%} of its size, after fees", "bets": len(cp), "resolved stake $": round(cp.cost_p.sum()), "net $": round(cp.pnl_p.sum(), 2), "return %": round(cp.pnl_p.sum() / cp.cost_p.sum() * 100, 1) if cp.cost_p.sum() else None,
                 "still open: bets": int((c.payoff.isna() & c.ok_p).sum()), "open stake $": round(c[c.payoff.isna() & c.ok_p].cost_p.sum())},
                {"book": f"FLAT ${a.stake:g} per market, side and day, after fees", "bets": len(fr), "resolved stake $": round(len(fr) * a.stake), "net $": round(fr.pnl.sum(), 2), "return %": round(fr.pnl.sum() / (len(fr) * a.stake) * 100, 1) if len(fr) else None, "still open: bets": len(f) - len(fr), "open stake $": round((len(f) - len(fr)) * a.stake)}]
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"   proportional copy: {int((~c.ok_p).sum())} of {len(c)} copies skipped as under {a.min_shares:g} shares ({c[~c.ok_p].wusd.sum() / max(c.wusd.sum(), 1e-9) * 100:.0f}% of the wallet's dollars)")
        if len(fr):
            d = fr.groupby("day").agg(bets=("pnl", "size"), wins=("payoff", lambda s: int((s == 1).sum())), net=("pnl", "sum")); d["cum"] = d.net.cumsum(); d2 = cp.groupby("day").pnl_p.sum(); d["proportional net"] = d2.reindex(d.index).fillna(0).round(2); d["proportional cum"] = d["proportional net"].cumsum().round(2)
            print("   by the day of the wallet's fill (resolved bets): "); print(d.round(2).rename(columns={"net": "flat net", "cum": "flat cum"}).to_string())
            fm = fr.groupby("family").agg(bets=("pnl", "size"), net=("pnl", "sum")); print("   flat book by market family: " + "; ".join(f"{k}: {int(r.bets)} bets, ${r.net:+,.2f}" for k, r in fm.iterrows()))
    block(lambda z: z.ladder, "BTC/ETH LADDERS (the scope c45 tested)"); block(lambda z: ~z.ladder, "EVERYTHING ELSE THE WALLET TRADES (not tested before; for information)")
    o = C[C.payoff.isna() & C.ladder]
    if len(o): print("\nopen ladder positions copied (largest 12 by the wallet's stake):"); print(o.groupby(["question", "target"]).agg(fills=("k", "size"), wallet_usd=("wusd", "sum"), wallet_px=("wpx", "mean"), copy_px=("cpx", "mean")).sort_values("wallet_usd", ascending=False).head(12).round(3).reset_index().drop(columns="target").to_string(index=False))

def main():
    db = duckdb.connect(a.db or os.path.join(a.data_dir, "copy_tracker.duckdb"))
    db.execute("CREATE TABLE IF NOT EXISTS fills(k VARCHAR PRIMARY KEY, wallet VARCHAR, ts BIGINT, token_id VARCHAR, condition_id VARCHAR, side VARCHAR, price DOUBLE, size DOUBLE, slug VARCHAR, event_slug VARCHAR, title VARCHAR)")
    db.execute("CREATE TABLE IF NOT EXISTS markets(slug VARCHAR PRIMARY KEY, event_slug VARCHAR, condition_id VARCHAR, question VARCHAR, token0 VARCHAR, token1 VARCHAR, end_ts BIGINT, closed BOOLEAN, p0 DOUBLE, p1 DOUBLE, fetched_ts BIGINT)")
    db.execute("CREATE TABLE IF NOT EXISTS copies(k VARCHAR PRIMARY KEY, target VARCHAR, wpx DOUBLE, cpx DOUBLE, cts BIGINT, status VARCHAR)")
    notes = []
    if not a.no_pull:
        try: pull(db, notes)
        except Exception as e: notes.append(f"PULL FAILED ({type(e).__name__}: {str(e)[:160]}): the report below is from what was already stored")
    report(db, notes); db.close()
if __name__ == "__main__":
    try: main()
    except Exception:
        print("TRACKER ERROR (the check-in continues):"); print(traceback.format_exc()[-1500:])
    sys.exit(0)
