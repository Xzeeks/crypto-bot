#!/usr/bin/env python3
"""c24_market_discovery.py — what crypto price markets does Polymarket list besides the BTC/ETH daily ladders?

    python research/scripts/c24_market_discovery.py [--days-back 14] [--out research/data/c24_discovery.json]

Read-only. Pages Polymarket's public event list (gamma-api) for the "crypto" tag — everything open now, plus everything that
ended in the last --days-back days — keeps the events that are about a coin's PRICE, and groups them into recurring series
(same wording, different date). For each series: how many events, how much traded, how many strikes per event, how far ahead
they settle, and one example with its resolution rule. The raw events are saved to --out for a closer look.
"""
import argparse, json, re, time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import requests

GAMMA = "https://gamma-api.polymarket.com"
S = requests.Session(); S.headers["User-Agent"] = "c24-discovery/0.1"
COINS = ["bitcoin", "btc", "ethereum", "eth", "solana", "sol", "xrp", "ripple", "dogecoin", "doge", "bnb", "hype", "hyperliquid", "cardano", "ada",
         "sui", "litecoin", "ltc", "chainlink", "link", "avalanche", "avax", "ton", "pepe", "shiba", "tron", "trx", "microstrategy", "mstr"]
PRICE_WORDS = ["price", "above", "below", "hit", "reach", "dip", "up or down", "higher", "lower", "all time high", "all-time high", "close", "between", "range", "$"]
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"


def get(url, params, tries=5):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 429: time.sleep(2 + 2 * i); continue
            r.raise_for_status(); return r.json()
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(1 + i)


def page(params, cap):
    """Page through /events. Polymarket refuses offsets beyond a limit (HTTP 422 at about 2,000), so the list is asked for busiest
    first (by 24h volume) and paging simply stops where the API stops: what is cut off is the long tail with the least trading."""
    out, off, order = [], 0, {"order": "volume24hr", "ascending": "false"}
    while off < cap:
        try:
            r = get(f"{GAMMA}/events", dict(params, limit=100, offset=off, **order), tries=2 if off else 1)
        except requests.exceptions.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if off == 0 and order: print(f"  (ordering by 24h volume refused with HTTP {code}; paging in the default order)", flush=True); order = {}; continue
            print(f"  (paging stopped at offset {off}: HTTP {code})", flush=True); break
        if not r: break
        out += r; off += len(r)
        if len(r) < 100: break
        time.sleep(0.15)
    return out


def num(x):
    try: return float(x)
    except (TypeError, ValueError): return 0.0


def pattern(slug):
    """the slug with dates, times and numbers blanked, so that every event of a recurring series maps to the same string."""
    s = slug.lower()
    s = re.sub(rf"\b({MONTHS})\b", "MON", s)
    s = re.sub(r"\d+(am|pm)\b", "T", s); s = re.sub(r"\b\d+k\b", "N", s); s = re.sub(r"\d+", "N", s)
    s = re.sub(r"(N-)+N", "N", s); s = re.sub(r"-et\b", "", s)
    return s


def is_price_event(ev):
    text = (ev.get("title", "") + " " + ev.get("slug", "")).lower()
    words = set(re.findall(r"[a-z]+", text))
    return any(c in words for c in COINS) and any(w in text for w in PRICE_WORDS)


def iso(s):
    if not s: return None
    try: return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError: return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-back", type=int, default=14); ap.add_argument("--out", default="research/data/c24_discovery.json")
    ap.add_argument("--cap", type=int, default=6000, help="most events to page through per query"); ap.add_argument("--tag", default="crypto")
    a = ap.parse_args()
    now = datetime.now(timezone.utc); since = now - timedelta(days=a.days_back)
    print(f"paging gamma events, tag '{a.tag}' ...", flush=True)
    live = page({"tag_slug": a.tag, "closed": "false"}, a.cap)
    done = page({"tag_slug": a.tag, "closed": "true", "end_date_min": since.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_date_max": now.strftime("%Y-%m-%dT%H:%M:%SZ")}, a.cap)
    seen, evs = set(), []
    for src, lst in (("open", live), ("ended", done)):
        for ev in lst:
            if ev.get("id") in seen: continue
            seen.add(ev.get("id")); ev["_src"] = src; evs.append(ev)
    kept = [ev for ev in evs if is_price_event(ev)]
    # an "ended" query that ignored the date filter would flood the list: keep ended events inside the window only
    kept = [ev for ev in kept if ev["_src"] == "open" or ((iso(ev.get("endDate")) or now) >= since - timedelta(days=1))]
    print(f"events returned: {len(live)} open, {len(done)} ended in the last {a.days_back} days; about a coin's price: {len(kept)}")
    if live: print(f"24h volume of the last open event returned: ${num(live[-1].get('volume24hr')):,.0f} (if this is near zero, nothing that trades was cut off)")
    slim = []
    for ev in kept:
        ms = ev.get("markets") or []
        ser = (ev.get("series") or [{}])[0] if isinstance(ev.get("series"), list) and ev.get("series") else {}
        slim.append(dict(id=ev.get("id"), slug=ev.get("slug"), title=ev.get("title"), src=ev["_src"], start=ev.get("startDate"), end=ev.get("endDate"), created=ev.get("createdAt"),
                         volume=num(ev.get("volume")), volume24hr=num(ev.get("volume24hr")), liquidity=num(ev.get("liquidity")), n_markets=len(ms),
                         series_slug=ser.get("slug"), recurrence=ser.get("recurrence"), resolution_source=ev.get("resolutionSource"),
                         description=(ev.get("description") or "")[:1500], neg_risk=ev.get("negRisk"),
                         markets=[dict(question=m.get("question"), group=m.get("groupItemTitle"), outcomes=m.get("outcomes"), prices=m.get("outcomePrices"), volume=num(m.get("volume")),
                                       liquidity=num(m.get("liquidity")), condition_id=m.get("conditionId"), end=m.get("endDate"), spread=m.get("spread"),
                                       fees=m.get("feesEnabled"), fee_type=m.get("feeType"), rewards_min=m.get("rewardsMinSize"), rewards_spread=m.get("rewardsMaxSpread")) for m in ms]))
    json.dump(dict(pulled=now.isoformat(), days_back=a.days_back, events=slim), open(a.out, "w"))
    print(f"saved {len(slim)} events to {a.out}\n")

    groups = defaultdict(list)
    for e in slim: groups[e["series_slug"] or pattern(e["slug"] or "")].append(e)
    rows = []
    for g, es in groups.items():
        ended = [e for e in es if e["src"] == "ended"]; opn = [e for e in es if e["src"] == "open"]
        horizon = []
        for e in opn:
            en, st = iso(e["end"]), iso(e["created"]) or iso(e["start"])
            if en and st: horizon.append((en - st).total_seconds() / 86400)
        rows.append(dict(series=g, rec=es[0]["recurrence"] or "", open=len(opn), ended=len(ended),
                         vol_per_ended=sum(e["volume"] for e in ended) / len(ended) if ended else 0.0, vol_open=sum(e["volume"] for e in opn),
                         vol24h=sum(e["volume24hr"] for e in es), liq=sum(e["liquidity"] for e in opn),
                         strikes=round(sum(e["n_markets"] for e in es) / len(es), 1), life_days=round(sorted(horizon)[len(horizon) // 2], 1) if horizon else None, example=es[0]["slug"]))
    rows.sort(key=lambda r: -(r["vol24h"] + r["vol_per_ended"] * max(r["ended"], 1) / max(a.days_back, 1)))
    print(f"{'series (or slug pattern)':58s} {'recur':8s} {'open':>4s} {'ended':>5s} {'$/ended event':>14s} {'$ open events':>14s} {'$ last 24h':>12s} {'liquidity':>11s} {'strikes':>7s} {'life d':>6s}")
    for r in rows[:70]:
        print(f"{r['series'][:58]:58s} {str(r['rec'])[:8]:8s} {r['open']:4d} {r['ended']:5d} {r['vol_per_ended']:14,.0f} {r['vol_open']:14,.0f} {r['vol24h']:12,.0f} {r['liq']:11,.0f} {r['strikes']:7.1f} {str(r['life_days'] or ''):>6s}")
    if len(rows) > 70: print(f"... and {len(rows) - 70} smaller series (all in the saved file)")
    print("\nexamples — the 25 largest series, one event each (title | strikes | how it resolves):")
    for r in rows[:25]:
        e = max(groups[r["series"]], key=lambda x: x["volume"])
        ks = [m["group"] or m["question"] for m in e["markets"]][:14]
        print(f"\n[{r['series']}]  {e['title']}  (slug {e['slug']}, ends {e['end']}, volume ${e['volume']:,.0f})")
        print("   strikes: " + " | ".join(str(k) for k in ks) + (" ..." if e["n_markets"] > 14 else ""))
        d = " ".join((e["description"] or "").split())
        print("   rule: " + d[:420] + ("..." if len(d) > 420 else ""))


if __name__ == "__main__":
    main()
