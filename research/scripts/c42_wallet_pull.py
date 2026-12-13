#!/usr/bin/env python3
"""c42_wallet_pull.py — pull Polymarket's own record for the wallets the wallet study (c40, c41) picked out, to check the taker-only estimates.

    python research/scripts/c42_wallet_pull.py [--data-dir research/data] [--only N] [--refresh] [--days 45]

Run on the Mac (needs data-api.polymarket.com). Public data, no key. For each wallet in c40_consistent_wallets.csv and
c41_post_touch_wallets.csv it saves, to <data-dir>/wallets/<wallet>.json.gz:
  stats       /v2/user-stats            Polymarket's all-time profit figure for the wallet, markets traded, join date
  positions   /v2/positions             every position by status (CLOSED, REDEEMABLE, REDEEMABLE_LOST, OPEN) with realised and total profit;
                                        this counts resting-order fills too, which the taker-only study cannot see
  trades      /v2/trades (last --days)  the wallet's fills twice: taker side only, and taker + maker, to see how much it trades by resting orders
Raw rows are kept as returned, so the report can be changed without pulling again. Resumable: a wallet already on disk is skipped
unless --refresh. Prints one progress line per wallet.
"""
import argparse, csv, gzip, json, os, sys, time
import requests
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--only", type=int, default=0); ap.add_argument("--refresh", action="store_true")
ap.add_argument("--days", type=int, default=45); ap.add_argument("--max-pages", type=int, default=80)
a = ap.parse_args(); DATA = "https://data-api.polymarket.com"; S = requests.Session(); S.headers["User-Agent"] = "crypto-bot-research/1.0"
out = os.path.join(a.data_dir, "wallets"); os.makedirs(out, exist_ok=True)
def get(path, params, tries=6):
    for i in range(tries):
        try:
            r = S.get(DATA + path, params=params, timeout=30)
            if r.status_code == 429: time.sleep(float(r.headers.get("Retry-After", 2 + 2 * i))); continue
            if r.status_code >= 500: time.sleep(1 + 2 * i); continue
            if r.status_code != 200: return {"_error": f"{r.status_code} {r.text[:200]}"}
            return r.json()
        except Exception as e:
            err = str(e); time.sleep(1 + 2 * i)
    return {"_error": f"gave up: {err if 'err' in dir() else 'server errors'}"}
def pages(path, params):
    rows, cursor, n, note = [], None, 0, ""
    while n < a.max_pages:
        p = dict(params); p["limit"] = 1000
        if cursor: p["cursor"] = cursor
        j = get(path, p); n += 1
        if "_error" in j: note = j["_error"]; break
        d = j.get("data") or []; rows += d; pg = j.get("pagination") or {}; cursor = pg.get("next_cursor")
        if not d or not cursor or pg.get("has_more") is False: break
        time.sleep(0.12)
    else: note = f"stopped at {a.max_pages} pages"
    return rows, note
wallets = []
for f, src in (("c40_consistent_wallets.csv", "consistent"), ("c41_post_touch_wallets.csv", "post-touch")):
    p = os.path.join(a.data_dir, f)
    if not os.path.exists(p): print(f"missing {p} (run the study script first)"); continue
    for r in csv.DictReader(open(p)):
        w = (r.get("wallet") or "").strip().lower()
        if w and w not in [x[0] for x in wallets]: wallets.append((w, src))
if a.only: wallets = wallets[:a.only]
t0 = time.time(); since = int(time.time()) - a.days * 86400
for i, (w, src) in enumerate(wallets, 1):
    fp = os.path.join(out, w + ".json.gz")
    if os.path.exists(fp) and not a.refresh: print(f"[{i}/{len(wallets)}] {w[:6]}..{w[-4:]} already on disk"); continue
    rec = {"wallet": w, "source": src, "pulled_ts": int(time.time()), "stats": get("/v2/user-stats", {"user": w}), "positions": {}, "trades": {}, "notes": {}}
    for st in ("CLOSED", "REDEEMABLE", "REDEEMABLE_LOST", "OPEN"):
        rows, note = pages("/v2/positions", {"user": w, "status": st}); rec["positions"][st] = rows
        if note: rec["notes"]["positions " + st] = note
    for nm, to in (("taker", "true"), ("all", "false")):
        rows, note = pages("/v2/trades", {"user": w, "taker_only": to, "start": since}); rec["trades"][nm] = rows
        if note: rec["notes"]["trades " + nm] = note
    with gzip.open(fp, "wt") as fh: json.dump(rec, fh)
    npos = sum(len(v) for v in rec["positions"].values())
    print(f"[{i}/{len(wallets)}] {w[:6]}..{w[-4:]} ({src}): {npos:,} positions, {len(rec['trades']['taker']):,} taker / {len(rec['trades']['all']):,} all fills in {a.days}d" + (f"; notes: {rec['notes']}" if rec["notes"] else "") + f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)
print(f"DONE: {len(wallets)} wallets in {(time.time() - t0) / 60:.1f} min -> {out}")
