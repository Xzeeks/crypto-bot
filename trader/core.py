"""core.py — the trading rules of the live book, with no network and no database in it.

The same Engine is driven by live_trader.py (live books on the droplet) and by replay_check.py (the logged books on the Mac,
compared trade for trade with section 7 of research/scripts/c11_shadow_review.py). Keep the two in step: a rule changed here
must be changed in c11 too, and replay_check.py must still pass.

Rules (filter v1, fixed 2026-11-26), taker entry, one entry per level per event-day:
  carry    close ladder: buy Yes on strikes 5-8% (ETH) / 4-8% (BTC) below spot, 12-24h before noon ET, Yes <= 0.975;
           needs 24h move >= -2% and the day's opening price at or above its 30-day average
  sellDn   touch ladder: buy No on dip levels 4-7% below spot, 2-6h left, No <= 0.975; needs 24h move >= -2%
  sellUp   touch ladder: buy No on reach levels 3-7% above spot, 3-9h left, No <= 0.975; needs 24h move between -4% and +2%
Never a level that has already been touched (judged from Binance 1m candles that had finished by the snapshot).
Sell upside stands down on Fed decision days (trader/fed_days.json; decided 2026-12-12 after c33_event_calendar.py: it lost on about
30% of those days against 9% of others). This is the one place the live book differs from the shadow review's v1, which stays as
frozen; replay_check.py applies the same exclusion to the shadow's trades before comparing.
Size: whatever the book offers inside the limit, up to `cap` dollars per rule, per asset, per event-day.
"""
import json, os, math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York"); EPS = 1e-9
CELLS = [
    dict(code="carry",  fam="above", side="yes", limit=0.975, hours=(12, 24), pct={"ethereum": (5, 8), "bitcoin": (4, 8)}, dirs=None),
    dict(code="sellDn", fam="hit",   side="no",  limit=0.975, hours=(2, 6),   pct=(4, 7), dirs="↓"),
    dict(code="sellUp", fam="hit",   side="no",  limit=0.975, hours=(3, 9),   pct=(3, 7), dirs="↑"),
]
SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}


def load_fed_days(path=None):
    """Event-days (ISO dates) on which sell upside stands down."""
    with open(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "fed_days.json")) as fh:
        return set(json.load(fh)["days"])


def load_rules(path=None):
    """The rule codes the live trader runs (trader/live_rules.json). All of v1's rules if the file is missing."""
    try:
        with open(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_rules.json")) as fh:
            return set(json.load(fh)["rules"])
    except FileNotFoundError:
        return {c["code"] for c in CELLS}


def load_min_moves(path=None):
    """The fewest 'typical moves' a touch level must be away for the live trader to sell it (trader/live_rules.json, "min_moves"); None = no such rule."""
    try:
        with open(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_rules.json")) as fh:
            v = json.load(fh).get("min_moves")
        return None if v is None else float(v)
    except FileNotFoundError:
        return None


WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def load_day_moves(path=None):
    """Stricter minimums for some New York weekdays (trader/live_rules.json, "min_moves_by_day" and "min_moves_by_day_from").
    -> ({weekday number: moves}, first event-day they apply to); ({}, None) when there are none. A misspelt weekday raises, so it cannot be ignored silently."""
    try:
        with open(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_rules.json")) as fh: j = json.load(fh)
    except FileNotFoundError:
        return {}, None
    d = {WEEKDAYS.index(k): float(v) for k, v in (j.get("min_moves_by_day") or {}).items()}
    return (d, j.get("min_moves_by_day_from")) if d else ({}, None)


def need_moves(base, day_moves, event_date):
    """The minimum that applies to one event-day: `base`, or the weekday's own figure where that is stricter. It never loosens the rule."""
    if base is None or not day_moves or not day_moves[0]: return base
    if day_moves[1] and event_date < day_moves[1]: return base
    return max(base, day_moves[0].get(datetime.fromisoformat(event_date).weekday(), base))


def moves_away(pct, hours, rv):
    """Distance in typical moves for the time left. rv = the past 30 days' volatility, annualised %, known at the day's start (c11's 'rv').
    One typical move = rv / sqrt(365) (a day's move, %) scaled by sqrt(hours left / 24). None when rv is not known."""
    if rv is None or rv != rv or rv <= 0 or hours <= 0: return None
    return pct / (rv / math.sqrt(365) * math.sqrt(hours / 24))


def window_end(event_date):
    """Midnight New York at the end of the event day (the touch ladder's window end), as a UTC timestamp."""
    d = datetime.fromisoformat(event_date)
    return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())


def midnight(event_date):
    d = datetime.fromisoformat(event_date)
    return int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())


def walk(bids_json, asks_json, side, limit, rem):
    """Walk the Yes book inside the price limit, spending at most `rem` dollars on our side.
    -> (cost $, shares, worst price paid). A No buy at q is matched against a Yes bid at 1 - q."""
    if side == "yes":
        lev = [(p, p * z) for p, z in sorted(json.loads(asks_json)) if 0 < p <= limit + EPS]
    else:
        lev = [(1 - p, (1 - p) * z) for p, z in sorted(json.loads(bids_json), reverse=True) if 1 - p <= limit + EPS and p < 1]
    cost = shares = 0.0; worst = None
    for px, usd in lev:
        if rem <= EPS: break
        take = min(usd, rem); cost += take; shares += take / px; rem -= take; worst = px
    return cost, shares, worst


def v1_keep(code, r24, above):
    """Filter v1. r24 = move over the 24 hours before the snapshot, in %; above = day's opening price >= its 30-day average."""
    if r24 is None: return False
    if code == "carry": return r24 >= -2 and above is True
    if code == "sellDn": return r24 >= -2
    if code == "sellUp": return -4 <= r24 <= 2
    return False


class Engine:
    """Feed it one asset's book rows per logger tick; it returns the orders the rules want.

    prices must offer:
      close_at(asset, minute_ts)                      close of the 1m candle that opens at minute_ts, or None
      touched(asset, direction, strike, ws, ts)       True if a candle opening in [ws, ts) that had finished by ts reached the level
      above_avg(asset, date)                          True/False/None: the day's 00:00 ET price >= its 30-day average
      rv(asset, date)                                 the past 30 days' volatility, annualised %, as known at 00:00 ET of that date, or None (only used with min_moves)
    State (what has been entered, and how much of each cap is used) lives in `seen` and `spent`; the caller restores it after a restart.
    """
    def __init__(self, prices, cap, min_shares=0.0, no_sell_up_days=(), rules=None, min_moves=None, day_moves=None):
        self.prices, self.cap, self.min_shares = prices, float(cap), float(min_shares)
        self.rules = None if rules is None else set(rules)   # rule codes that may trade; None = all of v1's rules
        self.no_sell_up_days = set(no_sell_up_days)   # event-days on which sell upside takes no trade (Fed decision days)
        self.min_moves = None if min_moves is None else float(min_moves)   # touch rules only: a level must be at least this many typical moves away (None = no such rule)
        self.day_moves = day_moves                                         # load_day_moves(): stricter minimums on some weekdays (Sunday), or None
        self.seen = set()          # (code, asset, event_date, direction, strike)
        self.over = []             # report only: levels that passed everything after the cell's cap for the day was used (a 'second trade'); the caller reads and clears it
        self.first_ts = {}         # cap_key -> snapshot time of the cell's first intent of the day
        self.spent = {}            # (code, asset, event_date) -> $ used of the cap

    def candidates(self, asset, rows, ts):
        """rows: dicts with family, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json, window_start.
        -> list of intents for this tick, in the order they must be worked (rule by rule, nearest level first)."""
        out = []
        for c in CELLS:
            if self.rules is not None and c["code"] not in self.rules: continue
            plo, phi = c["pct"][asset] if isinstance(c["pct"], dict) else c["pct"]
            q = []
            for r in rows:
                if r["family"] != c["fam"] or (c["dirs"] and r["direction"] != c["dirs"]): continue
                if c["code"] == "sellUp" and r["event_date"] in self.no_sell_up_days: continue
                spot = r["spot"]
                if spot is None or spot <= 0: continue
                if c["fam"] == "above":
                    hours = (r["resolve_ts"] - ts) / 3600; pct = (spot - r["strike"]) / r["strike"] * 100
                else:
                    hours = (window_end(r["event_date"]) - ts) / 3600
                    pct = (r["strike"] - spot) / spot * 100 if r["direction"] == "↑" else (spot - r["strike"]) / spot * 100
                if not (plo <= pct <= phi and c["hours"][0] <= hours <= c["hours"][1]): continue
                if c["side"] == "yes": px = r["best_ask"]
                else: px = None if r["best_bid"] is None else 1 - r["best_bid"]
                if px is None or not (px <= c["limit"] + EPS): continue
                q.append((pct, hours, px, r))
            for pct, hours, px, r in sorted(q, key=lambda x: x[0]):
                key = (c["code"], asset, r["event_date"], r["direction"], float(r["strike"]))
                if key in self.seen: continue
                if c["fam"] == "hit" and self.prices.touched(asset, r["direction"], float(r["strike"]), r["window_start"], ts): continue
                prev = self.prices.close_at(asset, (int(ts) - 86400) // 60 * 60)
                r24 = None if prev is None else (r["spot"] / prev - 1) * 100
                above = self.prices.above_avg(asset, datetime.fromtimestamp(int(ts), NY).date())
                if not v1_keep(c["code"], r24, above): continue
                mv = None
                if self.min_moves is not None and c["fam"] == "hit":       # not far enough yet in typical moves: look again next tick, as time runs down
                    mv = moves_away(pct, hours, self.prices.rv(asset, datetime.fromtimestamp(int(ts), NY).date()))
                    if mv is None or mv < need_moves(self.min_moves, self.day_moves, r["event_date"]): continue
                self.seen.add(key)                                   # one look per level per day, as in the shadow review
                ck = (c["code"], asset, r["event_date"])
                cost, shares, worst = walk(r["bids_json"], r["asks_json"], c["side"], c["limit"], self.cap - self.spent.get(ck, 0.0))
                if cost <= 0 or shares < self.min_shares:
                    if c["fam"] == "hit" and self.spent.get(ck, 0.0) > 0 and int(ts) > self.first_ts.get(ck, 0):       # cap used by an earlier snapshot's trade: a 'second trade', handed to the caller apart from the ordinary intents
                        c2, s2, w2 = walk(r["bids_json"], r["asks_json"], c["side"], c["limit"], self.cap)
                        if c2 > 0 and s2 >= self.min_shares:
                            self.over.append(dict(key=key, cap_key=ck, code=c["code"], asset=asset, cell=f"{SHORT[asset]} {c['code']}", side=c["side"], event_date=r["event_date"], direction=r["direction"], strike=float(r["strike"]),
                                                  ts=int(ts), pct=pct, hours=hours, best_px=px, limit_px=round(w2, 4), cost=c2, shares=s2, vwap=c2 / s2, r24=r24, above=above, spot=r["spot"], moves=mv, second=True,
                                                  token=r.get("yes_token") if c["side"] == "yes" else r.get("no_token"), resolve_ts=r["resolve_ts"], window_start=r["window_start"]))       # a full intent: the caller may order it (live_trader --second-trades) or only report it
                    continue
                self.first_ts.setdefault(ck, int(ts))
                out.append(dict(key=key, cap_key=ck, code=c["code"], asset=asset, cell=f"{SHORT[asset]} {c['code']}", side=c["side"], event_date=r["event_date"],
                                direction=r["direction"], strike=float(r["strike"]), ts=int(ts), pct=pct, hours=hours, best_px=px, limit_px=round(worst, 4),
                                cost=cost, shares=shares, vwap=cost / shares, r24=r24, above=above, spot=r["spot"], moves=mv,
                                token=r.get("yes_token") if c["side"] == "yes" else r.get("no_token"), resolve_ts=r["resolve_ts"], window_start=r["window_start"]))
                self.spent[ck] = self.spent.get(ck, 0.0) + cost      # provisional: the caller corrects it with fill() once the real fill is known
        return out

    def fill(self, intent, filled_cost):
        """Replace the provisional spend of an intent with what was really filled."""
        ck = intent["cap_key"]; self.spent[ck] = max(0.0, self.spent.get(ck, 0.0) - intent["cost"] + filled_cost)
