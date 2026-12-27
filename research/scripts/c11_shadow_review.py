#!/usr/bin/env python3
"""c11_shadow_review.py — one collective review of every shadow trade: all cells, both assets, day by day.

    python research/scripts/c11_shadow_review.py research/data/books.sqlite [--data-dir research/data] [--cap 5000]

Expects the fills DBs in --data-dir: eth_above.duckdb, btc_above.duckdb, eth_hit.duckdb, btc_hit.duckdb (outcomes + taker prints).

Cells (the shadow set):
  carry    close ladder: buy Yes on strikes 5-8% (ETH) / 4-8% (BTC) below spot, 12-24h before noon ET, Yes <= 0.975
  sellDn   touch ladder: buy NO on ↓ barriers 4-7% below spot, 2-6h left, NO <= 0.975
  sellUp   touch ladder: buy NO on ↑ barriers 3-7% above spot, 3-9h left, NO <= 0.975
  buyT     touch ladder: buy Yes on barriers 3-5% away (either side), 12-18h left, Yes <= 0.13
TAKER paper = what could have been executed against the logged book: first qualifying snapshot per market-day, walking the
book levels inside the limit, up to --cap $ per cell per event-day. MAKER = ceiling: every taker print that hit a resting order
inside the cell's window, with the maker's P&L on it.
Days are event dates (the day the market resolves). Unresolved trades are listed as pending and excluded from P&L.
"""
import argparse, json, os, sqlite3, math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
NY = ZoneInfo("America/New_York"); EPS = 1e-9
ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--data-dir", default="research/data"); ap.add_argument("--cap", type=float, default=None, help="flat books: most staked per rule per asset per event-day ($). Default: a quarter of --bankroll")
ap.add_argument("--bankroll", type=float, default=1000, help="capital put on the platform ($), fixed (profits are not re-staked). Since 2026-12-10 the whole review is scaled to this: flat cap = 25%% of it per rule per asset per day; "
                "sized books (sections 8-9) use it in place of the model file's bankroll, with the day budget and trade cap kept at the same shares of it (10%% and 7.5%%). Use --bankroll 20000 for the earlier scale.")
ap.add_argument("--min-trade", type=float, default=5, help="sized books skip a trade smaller than this ($)")
ap.add_argument("--trades", action="store_true", help="also print every individual trade")
ap.add_argument("--moves-k", type=float, default=None, help="TEST ONLY: run section 13 with another multiple than the frozen one. It rewrites c11_trades.pkl, so rerun without it afterwards.")
ap.add_argument("--day-moves-from", default=None, help="TEST ONLY: apply section 13's Sunday minimum from this event-day. It rewrites c11_trades.pkl: use a scratch --data-dir.")
ap.add_argument("--fee-rate", type=float, default=0.01, help="Polymarket taker fee rate for these markets: fee = shares x rate x price x (1 - price). 0.01 = 'Crypto, all other markets' in the fee table as of 2026-11-28")
ap.add_argument("--model-iv", default="research/c28_model.json", help="frozen implied-vol version of the sizing model from c28_regime_study.py --save-model (section 9)")
ap.add_argument("--model", default="research/c18_model.json", help="frozen loss-probability model and sizing settings from c18_sizing.py --save-model (section 8)")
a = ap.parse_args()
if a.cap is None: a.cap = 0.25 * a.bankroll
MODEL = json.load(open(a.model)) if os.path.exists(a.model) else None
MODEL_IV = json.load(open(a.model_iv)) if os.path.exists(a.model_iv) else None
def load_dvol(asset):
    """Hourly DVOL closes from the Deribit trades DB (c21_deribit_backfill.py): (time each close became known, value)."""
    p_ = os.path.join(a.data_dir, f"deribit_{PRE[asset]}.duckdb")
    if not os.path.exists(p_): return None
    d = duckdb.connect(p_, read_only=True); x = d.execute("SELECT ts + 3600 AS t, close FROM dvol WHERE close IS NOT NULL ORDER BY 1").df(); d.close()
    return (x.t.values.astype("int64"), x.close.values.astype(float)) if len(x) else None
def dvol_at(DV, ts):
    """Last hourly DVOL close known at ts; nan if there is none within 6 hours."""
    if DV is None: return np.nan
    i = int(np.searchsorted(DV[0], int(ts), side="right")) - 1
    return float(DV[1][i]) if i >= 0 and int(ts) - int(DV[0][i]) <= 6 * 3600 else np.nan

CELLS = [
    dict(code="carry",  fam="above", side="yes", limit=0.975, hours=(12, 24), pct={"ethereum": (5, 8), "bitcoin": (4, 8)}, dirs=None),
    dict(code="sellDn", fam="hit",   side="no",  limit=0.975, hours=(2, 6),   pct=(4, 7), dirs="↓"),
    dict(code="sellUp", fam="hit",   side="no",  limit=0.975, hours=(3, 9),   pct=(3, 7), dirs="↑"),
    dict(code="buyT",   fam="hit",   side="yes", limit=0.13,  hours=(12, 18), pct=(3, 5), dirs=None),
]
# Late-window candidate (section 11), frozen 2026-12-11 after c29_entry_time.py: touch ladder, either direction, in the last 3 hours, on levels
# 3 to 6 typical moves away for the time left (any % distance), No at 0.99 or less, with v1's 24h-move condition for that direction.
LATE = dict(hours=3, z=(3, 6), limit=0.99, frozen="2026-12-11")
# Downside-Yes candidate (section 12), frozen 2026-12-13 after c36_direction_regimes.py: touch ladder, BUY YES on a level 3-5% below the price with
# 12-18 hours left (06:00-12:00 New York), Yes at 0.25 or less, one trade per asset per event-day, stake 1% of the capital. Two versions side by
# side: every week, and only when the price is down 3% or more over the past 7 days at the snapshot.
DNY = dict(hours=(12, 18), pct=(3, 5), limit=0.25, stake=0.01, fall=-3.0, frozen="2026-12-13")
# Close-ladder candidate (section 16), frozen 2026-12-23 after c60_above_second_dimension.py: "above" ladder, last hour before the noon-ET close, either side
# (Yes on a strike below the price, No on a strike above it), level at least 2 typical moves away in BOTH measures of a move - the usual 30-day volatility
# and the last 4 hours' minutes - at 0.975 or less. The first level to qualify per asset, side and event-day (nearest first), held to the close.
# coef = c60's loss model fitted on 2020-24 candles (const, ln z30, ln z4, z30, z4, weekend, ln(minutes left / 60)); used only to print how many losses to expect.
ABV = dict(hours=1, k=2.0, limit=0.975, frozen="2026-12-23", coef=[-0.931416, -0.062131, -0.688364, -0.256166, -0.531314, -0.235843, 0.265315])
SHORT = {"ethereum": "ETH", "bitcoin": "BTC"}; PRE = {"ethereum": "eth", "bitcoin": "btc"}
KEYS = ["event_date", "direction", "strike"]
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
def load_k(asset):
    """1m closes for the asset from every kline table on disk, plus daily closes (00:00 ET) and their 30-day average."""
    parts = []
    for n in (f"census_{PRE[asset]}.duckdb", f"{PRE[asset]}_hit.duckdb", f"{PRE[asset]}_above.duckdb"):
        p_ = os.path.join(a.data_dir, n)
        if os.path.exists(p_):
            try:
                d = duckdb.connect(p_, read_only=True); parts.append(d.execute("SELECT open_ts, close FROM klines").df()); d.close()
            except Exception: pass
    if not parts: return None
    kk = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts").set_index("open_ts").close
    f0 = datetime.fromtimestamp(kk.index[0], NY).date() + timedelta(days=1); f1 = datetime.fromtimestamp(kk.index[-1], NY).date()
    dl = [f0 + timedelta(days=i) for i in range((f1 - f0).days + 1)]
    def mid_px(m):                                      # Binance offline at midnight: its last price before the outage, as the live trader's midnight_price() (2026-12-27; no such night since the logger started)
        i = int(np.searchsorted(kk.index.values, m, side="right")) - 1; return kk.values[i] if i >= 0 and m - kk.index.values[i] <= 60000 else np.nan
    dc = pd.Series({d: mid_px(int(datetime(d.year, d.month, d.day, tzinfo=NY).timestamp())) for d in dl}).ffill()
    rv = np.log(dc).diff().rolling(30).std() * np.sqrt(365) * 100          # 30-day realized vol, annualized %, as known at the start of each day
    return kk, dc, dc.rolling(30).mean(), rv
def load_range(asset, t_min):
    """{minute: the New York day's range so far in %, (high so far - low so far) / the day's first price} from the 1m candles since t_min."""
    parts = []
    for n in (f"{PRE[asset]}_hit.duckdb", f"{PRE[asset]}_above.duckdb"):
        p_ = os.path.join(a.data_dir, n)
        if os.path.exists(p_):
            d = duckdb.connect(p_, read_only=True); parts.append(d.execute(f"SELECT open_ts, high, low, close FROM klines WHERE open_ts >= {int(t_min) - 2 * 86400}").df()); d.close()
    if not parts: return {}
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts")
    day = pd.to_datetime(k.open_ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date; g = k.groupby(day.values)
    rng = (g.high.cummax() - g.low.cummin()) / g.close.transform("first") * 100
    return dict(zip(k.open_ts.values, rng.values))
def predict_loss(code, asset, z, r24, above, sigd, rngz, model=None):
    """Loss probability from the frozen model (c18, or the one passed in). Inputs as described in the model file."""
    m = (model or MODEL)["rules"][code]; v = {"const": 1.0, "log z": np.log(z), "24h fall": min(r24, 0) / sigd, "24h rise": max(r24, 0) / sigd, "above 30d avg": 1.0 if above else 0.0,
                                   "bitcoin": 1.0 if asset == "bitcoin" else 0.0, "range so far": rngz}
    return 1 / (1 + np.exp(-sum(c_ * v[f_] for f_, c_ in zip(m["features"], m["coef"]))))
def tag(K, code, ts, event_date, spot):
    """Conditions known at entry, and whether filter v1 (fixed 2026-11-26) keeps the trade:
       carry: 24h move >= -2% AND price above its 30-day average;  sellDn: 24h move >= -2%;
       sellUp: 24h move between -4% and +2%;  buyT: |24h move| > 4% and the event day is not a Saturday."""
    dow = DOW[datetime.fromisoformat(event_date).weekday()]
    if K is None: return dict(r24=None, trend=None, dow=dow, keep=False, rv=None)
    kk, dc, ma, rvs = K
    prev = kk.get((int(ts) - 86400) // 60 * 60, np.nan); r24 = (spot / prev - 1) * 100 if prev == prev else np.nan
    de = datetime.fromtimestamp(int(ts), NY).date(); c_, m_ = dc.get(de, np.nan), ma.get(de, np.nan)
    above = None if (c_ != c_ or m_ != m_) else bool(c_ >= m_)
    if r24 != r24: keep = False
    elif code == "carry": keep = r24 >= -2 and above is True
    elif code == "sellDn": keep = r24 >= -2
    elif code == "sellUp": keep = -4 <= r24 <= 2
    else: keep = abs(r24) > 4 and dow != "Sat"
    rv_ = rvs.get(de, np.nan)
    return dict(r24=None if r24 != r24 else round(r24, 2), trend=None if above is None else ("above" if above else "below"), dow=dow, keep=bool(keep), rv=None if rv_ != rv_ else round(float(rv_), 1))
def wend(ed):
    d = datetime.fromisoformat(ed); return int((datetime(d.year, d.month, d.day, tzinfo=NY) + timedelta(days=1)).timestamp())

# Filters as rules on a single snapshot (used in section 7, where each filter is run as its own strategy).
H3 = {"carry": 24, "sellDn": 6, "sellUp": 9, "buyT": 18}; Z3 = {"carry": 2.5, "sellDn": 3.5, "sellUp": 2.5}
def zscore(code, pct, rv): return pct / (rv / np.sqrt(365) * np.sqrt(H3[code] / 24)) if rv is not None and rv == rv and rv > 0 else np.nan
# v1 + distance in typical moves (section 13), frozen 2026-12-13 after c37_bull_regime.py and c38_vol_scaled_distance.py, and run by the live trader
# from the same day (trader/live_rules.json "min_moves"): v1 unchanged, and for the two touch-selling rules the level must also be at least MOVES["k"]
# typical moves away for the time LEFT at the snapshot (one typical move = rv / sqrt(365), scaled by sqrt(hours left / 24)). It only tightens v1.
MOVES = dict(k=2.25, frozen="2026-12-13")          # set to 2.25 on the day it was frozen, after 2.0 / 2.25 / 2.5 were compared; no forward day had been seen
if a.moves_k is not None: MOVES["k"] = a.moves_k
# Sunday (New York) minimum, live from event-day 2026-12-27 after c70 and c71: 2.9 typical moves instead of 2.25. Earlier Sundays keep 2.25, because that is what
# the live trader ran then; sections 13, 14 and 15 and the 'v1, live rule' row all follow it. Same figures as trader/live_rules.json "min_moves_by_day".
SUNDAY = dict(k=2.9, start=a.day_moves_from or "2026-12-27")
def need13(ed): return max(MOVES["k"], SUNDAY["k"]) if ed >= SUNDAY["start"] and datetime.fromisoformat(ed).weekday() == 6 else MOVES["k"]
# Friday/Saturday candidate (section 17), frozen 2026-12-27 after c69-c71: the live 'hit' rule on New York Fridays and Saturdays with 1.75 typical moves instead of
# 2.25 and levels from 1.5% away instead of 3% (up) and 4% (down). Everything else is as live: hours, 24h condition, 7% at most, No at 0.975 or less. PAPER only.
# Since 2020 the nearest allowed level was hit on 2.9% of these evenings, against 0.6% for the live rule (c71).
QUIET = dict(days=(4, 5), k=1.75, pct=(1.5, 7), limit=0.975, frozen="2026-12-27")
# Add-on candidate (section 14), frozen 2026-12-17 after c52_double_down.py: after a section-13 trade, ONE further purchase of the same level at the
# first later snapshot where it STILL passes the whole rule (v1's band, window and 24h condition, at least MOVES["k"] typical moves away) and No can be
# bought at least ADDON["d"] below the price paid first. The limit of the add-on is that lower price; it has its own cap (the same $ as a trade).
ADDON = dict(d=0.02, frozen="2026-12-17")
# Second-trade candidate (section 15), frozen 2026-12-17 after c53_exit_and_reenter.py: on a rule, asset and day where section 13 has traded and its cap is
# used up, ONE more level - the first other level to pass the whole rule afterwards - is bought with a cap of its own (the same $ as a trade). Both are held.
SECOND = dict(frozen="2026-12-17")
def moves_left(pct, hours, rv): return pct / (rv / math.sqrt(365) * math.sqrt(hours / 24)) if rv is not None and rv == rv and rv > 0 and hours > 0 else np.nan
def passes(strategy, code, asset, pct, tg, hours=None, ed=None):
    if strategy == "none": return True
    if not tg["keep"]: return False                      # v1 is the base of v2, v3 and v1m
    if strategy == "v1m" and code in ("sellDn", "sellUp"):
        z = moves_left(pct, hours, tg["rv"]); return bool(z == z and z >= (MOVES["k"] if ed is None else need13(ed)))
    if strategy in ("v1", "v1m") or code == "buyT": return True
    if strategy == "v2":
        if code == "carry": return pct >= 6 and tg["dow"] not in ("Mon", "Tue")
        if code == "sellDn": return pct >= 5 and tg["dow"] != "Sun"
        return tg["dow"] != "Mon" and pct >= (4 if asset == "ethereum" else 3)
    z = zscore(code, pct, tg["rv"])                      # v3
    if z != z or z < Z3[code]: return False
    return not ((code == "sellDn" and tg["dow"] == "Sun") or (code == "sellUp" and tg["dow"] == "Mon"))
def walk(r, side, limit, rem):
    """Walk the logged book inside the price limit, spending at most `rem` dollars. -> (cost, shares)"""
    if side == "yes": lev = [(p, p * z) for p, z in sorted(json.loads(r.asks_json)) if 0 < p <= limit + EPS]
    else: lev = [(1 - p, (1 - p) * z) for p, z in sorted(json.loads(r.bids_json), reverse=True) if 1 - p <= limit + EPS and p < 1]
    cost = shares = 0.0
    for px, usd in lev:
        if rem <= EPS: break
        take = min(usd, rem); cost += take; shares += take / px; rem -= take
    return cost, shares

con = sqlite3.connect(a.db)
trades, makers, days_logged, strat, sized_cand, sized_cand_iv, late_rows, dny_rows, addon_rows, second_rows, abv_rows, quiet_rows = [], [], set(), [], [], [], [], [], [], [], [], []
stale_n = {}
for asset in ("ethereum", "bitcoin"):
    K = load_k(asset); RNG = None; DV = load_dvol(asset) if MODEL_IV else None
    for fam in ("above", "hit"):
        path = os.path.join(a.data_dir, f"{PRE[asset]}_{fam}.duckdb")
        if not os.path.exists(path): print(f"missing {path} — skipping {asset} {fam}"); continue
        b = pd.read_sql("SELECT ts, event_date, direction, strike, resolve_ts, spot, best_bid, best_ask, bids_json, asks_json FROM books "
                        "WHERE family=? AND asset=? AND spot IS NOT NULL", con, params=(fam, asset))
        if b.empty: continue
        b["direction"] = b.direction.fillna("")
        days_logged |= set(b.event_date.unique())
        if fam == "above":
            b["hours"] = (b.resolve_ts - b.ts) / 3600; b["pct"] = (b.spot - b.strike) / b.strike * 100
        else:
            b["hours"] = (b.event_date.map(wend) - b.ts) / 3600
            b["pct"] = np.where(b.direction == "↑", (b.strike - b.spot) / b.spot * 100, (b.spot - b.strike) / b.spot * 100)
        dd = duckdb.connect(path, read_only=True)
        dcol = "direction" if fam == "hit" else "''"
        out = {(str(ed)[:10], d_, float(k)): int(o) for ed, d_, k, o in
               dd.execute(f"SELECT event_date, {dcol}, strike, outcome FROM markets WHERE outcome IS NOT NULL").fetchall()}
        if fam == "hit":
            # A touched barrier's book can stay up for minutes before Polymarket resolves it; if the price has bounced back the barrier
            # looks in range again while the bet is already lost. Never use a snapshot taken after the touch, judged from Binance
            # candles that had FINISHED by that snapshot (guard added 2026-12-07; it removed no trade from the review to that date).
            kl_ = dd.execute("SELECT open_ts, high, low FROM klines ORDER BY open_ts").df(); kts_, khi_, klo_ = kl_.open_ts.values, kl_.high.values, kl_.low.values
            touch_at = {}
            for ed_, d_, k_, ws_, we_ in dd.execute("SELECT event_date, direction, strike, window_start, window_end FROM markets").fetchall():
                i0_, i1_ = np.searchsorted(kts_, int(ws_)), np.searchsorted(kts_, int(we_))
                if i1_ <= i0_: continue
                h_ = (khi_[i0_:i1_] >= float(k_)) if d_ == "↑" else (klo_[i0_:i1_] <= float(k_))
                if h_.any(): touch_at[(str(ed_)[:10], d_, float(k_))] = int(kts_[i0_:i1_][np.argmax(h_)]) + 60
            tk_ = pd.Series([touch_at.get((e_, d_, float(k_)), np.inf) for e_, d_, k_ in zip(b.event_date, b.direction, b.strike)], index=b.index)
            stale_ = b.ts >= tk_; stale_n[SHORT[asset]] = (int(stale_.sum()), int(b[stale_].groupby(KEYS).ngroups)); b = b[~stale_].copy()
        f = dd.execute(f"""SELECT CAST(m.event_date AS VARCHAR) AS event_date, {('m.direction' if fam == 'hit' else "''")} AS direction, m.strike,
                                  f.ts, f.price, f.size, f.side, (f.token = m.yes_token) AS is_yes
                           FROM fills f JOIN markets m USING (condition_id) WHERE f.ts >= {int(b.ts.min())}""").df(); dd.close()
        f["event_date"] = f.event_date.str[:10]
        f["p_yes"] = np.where(f.is_yes, f.price, 1 - f.price); f["buy_yes"] = np.where(f.is_yes, f.side == "BUY", f.side == "SELL")
        for c in CELLS:
            if c["fam"] != fam: continue
            plo, phi = c["pct"][asset] if isinstance(c["pct"], dict) else c["pct"]
            q = b[b.pct.between(plo, phi) & b.hours.between(*c["hours"])]
            if c["dirs"]: q = q[q.direction == c["dirs"]]
            if q.empty: continue
            name = f"{SHORT[asset]} {c['code']}"
            px_now = q.best_ask if c["side"] == "yes" else 1 - q.best_bid
            first = q[px_now <= c["limit"] + EPS].sort_values(["ts", "pct"]).groupby(KEYS).head(1)          # levels that qualify in the same snapshot: nearest first (pinned 2026-12-13; it was left to the sort before, which is not the same on every machine)
            spent = {}
            for r in first.itertuples():
                if c["side"] == "yes": lev = [(p, p * z) for p, z in sorted(json.loads(r.asks_json)) if 0 < p <= c["limit"] + EPS]
                else: lev = [(1 - p, (1 - p) * z) for p, z in sorted(json.loads(r.bids_json), reverse=True) if 1 - p <= c["limit"] + EPS and p < 1]
                rem = a.cap - spent.get(r.event_date, 0.0); cost = shares = 0.0
                for px, usd in lev:
                    if rem <= EPS: break
                    take = min(usd, rem); cost += take; shares += take / px; rem -= take
                if cost <= 0: continue
                spent[r.event_date] = spent.get(r.event_date, 0.0) + cost
                o = out.get((r.event_date, r.direction, float(r.strike)))
                win = None if o is None else (o if c["side"] == "yes" else 1 - o)
                trades.append(dict(cell=name, event=r.event_date, market=f"{r.direction}{r.strike:g}", entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                   pct=round(r.pct, 2), hrs=round(r.hours, 1), vwap=round(cost / shares, 4), usd=cost, win=win,
                                   pnl=None if win is None else shares * win - cost, **tag(K, c["code"], r.ts, r.event_date, r.spot)))
            # --- section 7: each filter run as its own strategy. A filter-aware trader waits for the first snapshot that is inside the
            # price limit AND passes the filter (the 24h move, the distance and z all change through the window), and the daily cap is
            # spent only on trades that filter takes. Ties at the same snapshot go to the nearest level first.
            qq = q[px_now <= c["limit"] + EPS].sort_values(["ts", "pct"])
            tags = [tag(K, c["code"], ts_, ed_, sp_) for ts_, ed_, sp_ in zip(qq.ts, qq.event_date, qq.spot)]
            first_ts = qq.groupby(KEYS).ts.min().to_dict()
            for sname in ("none", "v1", "v2", "v3", "v1m"):
                ok = np.array([passes(sname, c["code"], asset, p_, tg_, h_, e_) for p_, tg_, h_, e_ in zip(qq.pct, tags, qq.hours, qq.event_date)], dtype=bool)
                if not ok.any(): continue
                sel_ = qq[ok]; tsel = [tg_ for tg_, o_ in zip(tags, ok) if o_]
                seen, spent7 = set(), {}; base14 = {}; first15 = {}; done15 = set()
                for r, tg_ in zip(sel_.itertuples(), tsel):
                    k_ = (r.event_date, r.direction, r.strike)
                    if k_ in seen:
                        if sname == "v1m" and c["code"] in ("sellDn", "sellUp") and base14.get(k_) and r.ts > base14[k_][0] and r.best_bid is not None and 1 - r.best_bid <= base14[k_][1] - ADDON["d"] + EPS:     # section 14
                            lim14 = base14[k_][1] - ADDON["d"]; cost, shares = walk(r, c["side"], lim14, a.cap)
                            if cost > 0:
                                o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else 1 - o; vw = cost / shares; fee = shares * a.fee_rate * vw * (1 - vw)
                                addon_rows.append(dict(cell=name, asset=asset, code=c["code"], event=r.event_date, market=f"{r.direction}{r.strike:g}", base_entry=base14[k_][2], base_px=round(base14[k_][1], 4), entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                                       mins_after=round((r.ts - base14[k_][0]) / 60), hrs=round(r.hours, 2), pct=round(r.pct, 2), mv=round(moves_left(r.pct, r.hours, tg_["rv"]), 2), vwap=round(vw, 4), usd=cost, fee=fee, win=win, pnl=None if win is None else shares * win - cost, r24=tg_["r24"]))
                                base14[k_] = None                    # one add-on per trade
                        continue
                    seen.add(k_)
                    cost, shares = walk(r, c["side"], c["limit"], a.cap - spent7.get(r.event_date, 0.0))
                    if cost <= 0:
                        if sname == "v1m" and c["code"] in ("sellDn", "sellUp") and r.event_date in first15 and r.event_date not in done15 and r.ts > first15[r.event_date][0]:     # section 15
                            cost, shares = walk(r, c["side"], c["limit"], a.cap)
                            if cost > 0:
                                done15.add(r.event_date); o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else 1 - o; vw = cost / shares; fee = shares * a.fee_rate * vw * (1 - vw)
                                second_rows.append(dict(cell=name, asset=asset, code=c["code"], event=r.event_date, first_market=first15[r.event_date][1], first_entry=first15[r.event_date][2], market=f"{r.direction}{r.strike:g}", entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                                        mins_after=round((r.ts - first15[r.event_date][0]) / 60), hrs=round(r.hours, 2), pct=round(r.pct, 2), mv=round(moves_left(r.pct, r.hours, tg_["rv"]), 2), vwap=round(vw, 4), usd=cost, fee=fee, win=win, pnl=None if win is None else shares * win - cost, r24=tg_["r24"]))
                        continue
                    if sname == "v1m" and r.event_date not in first15: first15[r.event_date] = (r.ts, f"{r.direction}{r.strike:g}", datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"))
                    spent7[r.event_date] = spent7.get(r.event_date, 0.0) + cost
                    o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else (o if c["side"] == "yes" else 1 - o)
                    vw = cost / shares; fee = shares * a.fee_rate * vw * (1 - vw)
                    if sname == "v1m": base14[k_] = (r.ts, vw, datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"))
                    strat.append(dict(strategy=sname, cell=name, asset=asset, code=c["code"], side=c["side"], hrs=round(r.hours, 2), rv=tg_["rv"], event=r.event_date, market=f"{r.direction}{r.strike:g}", entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                      waited_min=round((r.ts - first_ts[k_]) / 60), pct=round(r.pct, 2), z=round(zscore(c["code"], r.pct, tg_["rv"]), 2), vwap=round(vw, 4), usd=cost, fee=fee, win=win,
                                      pnl=None if win is None else shares * win - cost, r24=tg_["r24"], trend=tg_["trend"], dow=tg_["dow"]))
            # --- section 8: candidates for the sized strategy. Any snapshot in the rule's band and window where filter v1 passes and the best
            # price leaves a positive cautious edge (price < 1 - safety x predicted loss). The fixed 0.975 limit is not used: the model sets the limit.
            if MODEL and c["code"] in MODEL["rules"] and K is not None:
                if RNG is None: RNG = load_range(asset, b.ts.min())
                qa = q.assign(px=px_now.values); qa = qa[qa.px.notna() & (qa.px < 0.9995) & (qa.px > 0.5)].sort_values(["ts", "pct"])          # same pin for the sized books
                for r in qa.itertuples():
                    tg_ = tag(K, c["code"], r.ts, r.event_date, r.spot)
                    if not tg_["keep"] or tg_["rv"] is None or r.hours <= 0: continue
                    iv_ = dvol_at(DV, r.ts) if MODEL_IV and c["code"] in MODEL_IV["rules"] else np.nan      # section 9: same inputs, typical move from the options
                    if iv_ == iv_ and iv_ > 0:
                        sg = iv_ / np.sqrt(365); z2 = r.pct / (sg * np.sqrt(r.hours / 24)); rng2 = 0.0 if c["code"] == "carry" else RNG.get((int(r.ts) // 60) * 60 - 60, np.nan) / sg
                        if z2 > 0 and rng2 == rng2:
                            p2 = predict_loss(c["code"], asset, z2, tg_["r24"], tg_["trend"] == "above", sg, rng2, MODEL_IV); L2 = MODEL_IV["safety"] * p2
                            if r.px < 1 - L2:
                                sized_cand_iv.append(dict(ts=int(r.ts), cell=name, asset=asset, code=c["code"], side=c["side"], event=r.event_date, direction=r.direction, strike=r.strike, pct=r.pct, hrs=r.hours, px=r.px,
                                                          p_hat=p2, L=L2, z_left=z2, rngz=rng2, bids_json=r.bids_json, asks_json=r.asks_json, o=out.get((r.event_date, r.direction, float(r.strike))), tg=dict(tg_, iv=round(iv_, 1))))
                    sigd = tg_["rv"] / np.sqrt(365); z_ = r.pct / (sigd * np.sqrt(r.hours / 24))
                    rngz = 0.0 if c["code"] == "carry" else RNG.get((int(r.ts) // 60) * 60 - 60, np.nan) / sigd
                    if z_ <= 0 or rngz != rngz: continue
                    p_ = predict_loss(c["code"], asset, z_, tg_["r24"], tg_["trend"] == "above", sigd, rngz); L = MODEL["safety"] * p_
                    if r.px >= 1 - L: continue
                    sized_cand.append(dict(ts=int(r.ts), cell=name, asset=asset, code=c["code"], side=c["side"], event=r.event_date, direction=r.direction, strike=r.strike, pct=r.pct, hrs=r.hours, px=r.px,
                                           p_hat=p_, L=L, z_left=z_, rngz=rngz, bids_json=r.bids_json, asks_json=r.asks_json, o=out.get((r.event_date, r.direction, float(r.strike))), tg=tg_))
            # maker ceiling
            w = q.groupby(KEYS).agg(t0=("ts", "min"), t1=("ts", "max")).reset_index()
            g = f.merge(w, on=KEYS); g = g[(g.ts >= g.t0) & (g.ts <= g.t1 + 120)]
            if c["side"] == "yes": g = g[~g.buy_yes & (g.p_yes <= c["limit"] + EPS)].assign(px=lambda x: x.p_yes)
            else: g = g[g.buy_yes & (g.p_yes >= 1 - c["limit"] - EPS)].assign(px=lambda x: 1 - x.p_yes)
            if len(g):
                o = np.array([out.get((ed, d_, float(k)), np.nan) for ed, d_, k in zip(g.event_date, g.direction, g.strike)])
                g = g.assign(win=o if c["side"] == "yes" else 1 - o).dropna(subset=["win"])
                g["usd"] = g["size"] * g.px; g["pnl"] = g["size"] * (g.win - g.px)
                makers.append(g.assign(cell=name)[["cell", "event_date", "usd", "pnl", "px"]])
        if fam == "above" and K is not None:
            # --- section 16: the close-ladder candidate. Recent volatility uses only candles that had finished by the snapshot (240 of them, at least 200 present).
            aq = b[(b.hours > 0) & (b.hours <= ABV["hours"]) & b.best_bid.notna() & b.best_ask.notna()].copy(); aq["below"] = aq.strike < aq.spot; aq["d"] = np.log(aq.strike / aq.spot).abs()
            aq = aq[(np.where(aq.below, aq.best_ask, 1 - aq.best_bid) <= ABV["limit"] + EPS) & (np.where(aq.below, aq.best_ask, 1 - aq.best_bid) > 0.5)].sort_values(["ts", "d"]); done_a = set(); s4_ = {}
            for r in aq.itertuples():
                if (r.below, r.event_date) in done_a: continue
                tg_ = tag(K, "carry", r.ts, r.event_date, r.spot)
                if tg_["rv"] is None or tg_["rv"] <= 0: continue
                m_ = (int(r.ts) // 60) * 60 - 60                                      # open time of the last finished candle
                if m_ not in s4_:
                    v_ = K[0].reindex(range(m_ - 240 * 60, m_ + 60, 60)).ffill(limit=3); l_ = np.diff(np.log(v_.values)); l_ = l_[~np.isnan(l_)]; s4_[m_] = math.sqrt((l_ ** 2).mean() * 1440) if len(l_) >= 200 else np.nan
                q_ = math.sqrt(r.hours / 24); z30 = r.d / (tg_["rv"] / 100 / math.sqrt(365) * q_); z4 = r.d / (s4_[m_] * q_) if s4_[m_] > 0 else np.nan
                if not (z30 >= ABV["k"] and z4 >= ABV["k"]): continue
                side_ = "yes" if r.below else "no"; cost, shares = walk(r, side_, ABV["limit"], a.cap)
                if cost < a.min_trade or shares < 5: continue
                done_a.add((r.below, r.event_date)); o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else (o if r.below else 1 - o); vw = cost / shares; c_ = ABV["coef"]
                pl_ = 1 / (1 + math.exp(-(c_[0] + c_[1] * math.log(z30) + c_[2] * math.log(z4) + c_[3] * z30 + c_[4] * z4 + c_[5] * (tg_["dow"] in ("Sat", "Sun")) + c_[6] * math.log(r.hours))))
                abv_rows.append(dict(strategy="above2", cell=f"{SHORT[asset]} {'below' if r.below else 'above'}", asset=asset, code="abvYes" if r.below else "abvNo", side=side_, event=r.event_date, dow=tg_["dow"], market=f"{r.strike:g}", entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                     mins_left=round(r.hours * 60, 1), pct=round(r.d * 100, 2), mv30=round(z30, 2), mv4=round(z4, 2), vwap=round(vw, 4), usd=cost, fee=shares * a.fee_rate * vw * (1 - vw), exp_loss=round(pl_, 4), win=win, pnl=None if win is None else shares * win - cost))
        if fam == "hit" and K is not None:
            # --- section 17: the Friday/Saturday candidate. The cap is per rule, asset and event-day, first qualifying snapshot, nearest level first, as in section 13.
            qd = b[b.event_date.map(lambda e_: datetime.fromisoformat(e_).weekday()).isin(QUIET["days"]) & b.pct.between(*QUIET["pct"]) & b.best_bid.notna()]
            for c in (c_ for c_ in CELLS if c_["code"] in ("sellDn", "sellUp")):
                qx = qd[(qd.direction == c["dirs"]) & qd.hours.between(*c["hours"])]; qx = qx[(1 - qx.best_bid) <= QUIET["limit"] + EPS].sort_values(["ts", "pct"]); seen_q, spent_q = set(), {}
                for r in qx.itertuples():
                    k_ = (r.event_date, r.direction, r.strike)
                    if k_ in seen_q or a.cap - spent_q.get(r.event_date, 0.0) <= EPS: continue
                    tg_ = tag(K, c["code"], r.ts, r.event_date, r.spot); mv_ = moves_left(r.pct, r.hours, tg_["rv"])
                    if not tg_["keep"] or not (mv_ == mv_ and mv_ >= QUIET["k"]): continue
                    seen_q.add(k_); cost, shares = walk(r, c["side"], QUIET["limit"], a.cap - spent_q.get(r.event_date, 0.0))
                    if cost <= 0: continue
                    spent_q[r.event_date] = spent_q.get(r.event_date, 0.0) + cost; o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else 1 - o; vw = cost / shares
                    quiet_rows.append(dict(strategy="quiet", cell=f"{SHORT[asset]} {c['code']}", asset=asset, code=c["code"], side=c["side"], event=r.event_date, dow=tg_["dow"], market=f"{r.direction}{r.strike:g}", entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"),
                                           hrs=round(r.hours, 2), pct=round(r.pct, 2), mv=round(mv_, 2), r24=tg_["r24"], rv=tg_["rv"], vwap=round(vw, 4), usd=cost, fee=shares * a.fee_rate * vw * (1 - vw), win=win, pnl=None if win is None else shares * win - cost))
            # --- section 11: the late-window candidate. First snapshot per level that meets every condition; the cap is per direction, per asset, per event-day.
            lq = b[(b.hours > 0) & (b.hours <= LATE["hours"]) & (b.pct > 0) & b.best_bid.notna()]
            lq = lq[(1 - lq.best_bid) <= LATE["limit"] + EPS].sort_values(["ts", "pct"])
            seen_l, spent_l = set(), {}
            for r in lq.itertuples():
                k_ = (r.event_date, r.direction, r.strike)
                if k_ in seen_l: continue
                tg_ = tag(K, "sellUp" if r.direction == "↑" else "sellDn", r.ts, r.event_date, r.spot)
                if not tg_["keep"] or tg_["rv"] is None or tg_["rv"] <= 0: continue
                z_ = r.pct / (tg_["rv"] / np.sqrt(365) * np.sqrt(r.hours / 24))
                if not (LATE["z"][0] <= z_ <= LATE["z"][1]): continue
                seen_l.add(k_); code_ = "lateUp" if r.direction == "↑" else "lateDn"; ck_ = (code_, r.event_date)
                cost, shares = walk(r, "no", LATE["limit"], a.cap - spent_l.get(ck_, 0.0))
                if cost <= 0: continue
                spent_l[ck_] = spent_l.get(ck_, 0.0) + cost
                o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else 1 - o; vw = cost / shares
                late_rows.append(dict(strategy="late", cell=f"{SHORT[asset]} {code_}", asset=asset, code=code_, side="no", hrs=round(r.hours, 2), rv=tg_["rv"], event=r.event_date, market=f"{r.direction}{r.strike:g}",
                                 entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"), waited_min=0, pct=round(r.pct, 2), z=round(z_, 2), vwap=round(vw, 4), usd=cost, fee=shares * a.fee_rate * vw * (1 - vw), win=win,
                                 pnl=None if win is None else shares * win - cost, r24=tg_["r24"], trend=tg_["trend"], dow=tg_["dow"]))
            # --- section 12: the downside-Yes candidate. The first snapshot in the window with a qualifying level (the nearest one first); one trade per event-day per version.
            dq = b[(b.direction == "↓") & (b.hours >= DNY["hours"][0]) & (b.hours <= DNY["hours"][1]) & (b.pct >= DNY["pct"][0]) & (b.pct <= DNY["pct"][1]) & b.best_ask.notna()]
            dq = dq[dq.best_ask <= DNY["limit"] + EPS].sort_values(["ts", "pct"]); done_d = set()
            for r in dq.itertuples():
                if (("all", r.event_date) in done_d) and (("fall", r.event_date) in done_d): continue
                p7 = K[0].get((int(r.ts) - 7 * 86400) // 60 * 60, np.nan); r7 = (r.spot / p7 - 1) * 100 if p7 == p7 else np.nan
                for ver in ("all", "fall"):
                    if (ver, r.event_date) in done_d or (ver == "fall" and not (r7 <= DNY["fall"])): continue
                    cost, shares = walk(r, "yes", DNY["limit"], DNY["stake"] * a.bankroll)
                    if cost <= 0 or shares < 5: continue
                    done_d.add((ver, r.event_date)); tg_ = tag(K, "buyT", r.ts, r.event_date, r.spot)
                    o = out.get((r.event_date, r.direction, float(r.strike))); win = None if o is None else o; vw = cost / shares
                    dny_rows.append(dict(strategy=ver, cell=f"{SHORT[asset]} dnYes", asset=asset, code="dnYes", side="yes", hrs=round(r.hours, 2), event=r.event_date, market=f"{r.direction}{r.strike:g}",
                                    entry=datetime.fromtimestamp(r.ts, NY).strftime("%m-%d %H:%M"), pct=round(r.pct, 2), vwap=round(vw, 4), usd=cost, fee=shares * a.fee_rate * vw * (1 - vw), win=win,
                                    pnl=None if win is None else shares * win - cost, r24=tg_["r24"], r7=None if r7 != r7 else round(r7, 2), dow=tg_["dow"]))

t = pd.DataFrame(trades)
if t.empty: raise SystemExit("no shadow trades found")
days = sorted(days_logged); order = [f"{s} {c['code']}" for c in CELLS for s in ("ETH", "BTC")]
order = [o for o in order if o in set(t.cell)]
# filter v2 candidate (2026-11-27): v1 plus a minimum distance and skipped event-days. v1 stays the fixed baseline.
def keep_v2(r):
    code, eth = r.cell.split()[1], r.cell.startswith("ETH")
    if not r.keep: return False
    if code == "carry": return r.pct >= 6 and r.dow not in ("Mon", "Tue")
    if code == "sellDn": return r.pct >= 5 and r.dow != "Sun"
    if code == "sellUp": return r.dow != "Mon" and r.pct >= (4 if eth else 3)
    return True
t["keep2"] = t.apply(keep_v2, axis=1)
# filter v3 candidate (2026-11-28): v1's conditions with distance measured in typical moves. z = distance % / expected move over the
# rule's standard horizon (carry 24h, sellDn 6h, sellUp 9h, buyT 18h), from the 30-day realized vol known at the start of the entry day.
# carry z >= 2.5; sellDn z >= 3.5 and not Sunday; sellUp z >= 2.5 and not Monday; buyT unchanged. Same thresholds on both assets (c16).
t["z"] = [round(p_ / (rv_ / np.sqrt(365) * np.sqrt(H3[c_.split()[1]] / 24)), 2) if rv_ is not None and rv_ == rv_ and rv_ > 0 else np.nan for p_, rv_, c_ in zip(t.pct, t.rv, t.cell)]
def keep_v3(r):
    code = r.cell.split()[1]
    if not r.keep: return False
    if code == "buyT": return True
    if r.z != r.z or r.z < Z3[code]: return False
    return not ((code == "sellDn" and r.dow == "Sun") or (code == "sellUp" and r.dow == "Mon"))
t["keep3"] = t.apply(keep_v3, axis=1)
res = t.dropna(subset=["pnl"])
print(f"##### shadow review: {len(days)} event-days logged ({days[0]} .. {days[-1]}), capital ${a.bankroll:,.0f}, cap ${a.cap:,.0f} per cell per day, taker paper\n")
print("touch-ladder snapshots left out because the barrier had already been touched (book still up): " + (", ".join(f"{a_} {n_:,} on {m_} barriers" for a_, (n_, m_) in stale_n.items()) or "none"))

print("=== 1. per cell ===")
rows = []
for cell in order:
    x = res[res.cell == cell]; pend = t[(t.cell == cell) & t.pnl.isna()]
    d = x.groupby("event").pnl.sum()
    rows.append(dict(cell=cell, trades=len(x), wins=int((x.win == 1).sum()), losses=int((x.win == 0).sum()), pending=len(pend), days_traded=x.event.nunique(),
                     deployed=round(x.usd.sum()), pnl=round(x.pnl.sum()), roi=f"{x.pnl.sum()/max(x.usd.sum(),1):+.1%}", avg_px=round(np.average(x.vwap, weights=x.usd), 4) if len(x) else None,
                     best_day=round(d.max()) if len(d) else 0, worst_day=round(d.min()) if len(d) else 0))
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. P&L by event-day ($; blank = no trade) ===")
piv = res.pivot_table(index="event", columns="cell", values="pnl", aggfunc="sum").reindex(index=[d for d in days if d in set(res.event)], columns=order)
dep = res.groupby("event").usd.sum()
piv["TOTAL"] = piv.sum(axis=1); piv["cum"] = piv.TOTAL.cumsum(); piv["deployed"] = dep
print(piv.round(0).to_string(na_rep=""))

print("\n=== 3. combined ===")
tot = piv.TOTAL
print(f"trades {len(res)} (wins {int((res.win == 1).sum())}, losses {int((res.win == 0).sum())}), pending {int(t.pnl.isna().sum())}; "
      f"deployed ${res.usd.sum():,.0f}; P&L ${res.pnl.sum():+,.0f} = {res.pnl.sum()/res.usd.sum():+.2%} on capital deployed")
print(f"days traded {len(tot)}: up {int((tot > 0).sum())}, down {int((tot < 0).sum())}; best ${tot.max():+,.0f}, worst ${tot.min():+,.0f}; "
      f"largest capital out on one day ${dep.max():,.0f} (avg ${dep.mean():,.0f}) -> P&L / peak daily capital {res.pnl.sum()/dep.max():+.1%} over the period")
grp = {"sell-the-downside (carry + sellDn)": [o for o in order if o.endswith("carry") or o.endswith("sellDn")],
       "sell-the-upside (sellUp)": [o for o in order if o.endswith("sellUp")], "buy touch (buyT)": [o for o in order if o.endswith("buyT")]}
for k, cols in grp.items():
    x = res[res.cell.isin(cols)]
    if x.empty: continue
    d = x.groupby("event").pnl.sum(); ld = x[x.win == 0].groupby("event").cell.nunique()
    print(f"  {k:36s} P&L ${x.pnl.sum():+8,.0f} on ${x.usd.sum():>9,.0f} ({x.pnl.sum()/x.usd.sum():+.1%}); losing days {int((d < 0).sum())}/{len(d)}; "
          f"days on which 2+ of its cells lost: {int((ld >= 2).sum())}")

if makers:
    m = pd.concat(makers)
    print("\n=== 4. maker ceiling (every taker print that hit a resting order inside the cell's window) ===")
    mm = m.groupby("cell").agg(prints=("usd", "size"), usd=("usd", "sum"), pnl=("pnl", "sum")).reindex(order).dropna()
    mm["usd_per_day"] = (mm.usd / len(days)).round(0); mm["roi"] = (mm.pnl / mm.usd).map("{:+.1%}".format)
    mm["worst_day"] = m.groupby(["cell", "event_date"]).pnl.sum().groupby("cell").min().reindex(mm.index).round(0)
    print(mm.round(0).to_string())
    print(f"all cells: ${m.usd.sum():,.0f} of flow, maker P&L ${m.pnl.sum():+,.0f} ({m.pnl.sum()/m.usd.sum():+.1%}); a real maker captures a fraction of this")

print("\n=== 5. filter v1 (fixed 2026-11-26): carry needs 24h move >= -2% and price above its 30-day average; sellDn needs 24h move >= -2%; "
      "sellUp needs 24h move between -4% and +2%; buyT needs |24h move| > 4% and not a Saturday ===")
rows = []
for cell in order:
    x = res[res.cell == cell]; kx, sx = x[x.keep], x[~x.keep]
    rows.append(dict(cell=cell, kept=len(kx), k_wins=int((kx.win == 1).sum()), k_losses=int((kx.win == 0).sum()), k_deployed=round(kx.usd.sum()), k_pnl=round(kx.pnl.sum()),
                     k_roi=f"{kx.pnl.sum()/kx.usd.sum():+.1%}" if kx.usd.sum() > 0 else "", skipped=len(sx), s_wins=int((sx.win == 1).sum()), s_losses=int((sx.win == 0).sum()),
                     s_pnl=round(sx.pnl.sum()), s_roi=f"{sx.pnl.sum()/sx.usd.sum():+.1%}" if sx.usd.sum() > 0 else ""))
print(pd.DataFrame(rows).to_string(index=False))
kept = res[res.keep]
if len(kept):
    pk = kept.pivot_table(index="event", columns="cell", values="pnl", aggfunc="sum").reindex(index=[d for d in days if d in set(res.event)], columns=[o for o in order if o in set(kept.cell)])
    pk["TOTAL"] = pk.sum(axis=1); pk["cum"] = pk.TOTAL.cumsum(); pk["deployed"] = kept.groupby("event").usd.sum()
    print("\nkept trades, P&L by event-day:"); print(pk.round(0).to_string(na_rep=""))
    tk = pk.TOTAL
    print(f"\nfiltered book: {len(kept)} of {len(res)} trades kept; deployed ${kept.usd.sum():,.0f}; P&L ${kept.pnl.sum():+,.0f} = {kept.pnl.sum()/kept.usd.sum():+.2%} "
          f"(unfiltered ${res.pnl.sum():+,.0f} = {res.pnl.sum()/res.usd.sum():+.2%}); days up {int((tk > 0).sum())}, down {int((tk < 0).sum())}, no trade {int((tk == 0).sum())}; "
          f"worst day ${tk.min():+,.0f}; trades skipped would have made ${res[~res.keep].pnl.sum():+,.0f}")
else:
    print("\nfilter v1 kept no trades in this period")
los = res[(res.win == 0) & ~res.cell.str.endswith("buyT")]
if len(los):
    print("\nevery losing trade of the three selling rules, with its entry conditions and whether filter v1 kept it:")
    print(los.assign(usd=los.usd.round(0), pnl=los.pnl.round(0))[["cell", "event", "dow", "market", "entry", "pct", "vwap", "usd", "pnl", "r24", "trend", "keep"]].to_string(index=False))

print("\n=== 6. filter v2 candidate (2026-11-27) next to v1: carry adds strike >= 6% away, no Mon/Tue; sellDn adds level >= 5% away, no Sun; "
      "sellUp adds no Mon and (ETH) level >= 4% away; buyT unchanged ===")
print("       filter v3 candidate (2026-11-28) = v1 plus distance in typical moves: carry z >= 2.5; sellDn z >= 3.5, no Sun; sellUp z >= 2.5, no Mon; buyT unchanged")
rows = []
for cell in order + ["SELLING BOOK", "ALL"]:
    x = res if cell == "ALL" else res[~res.cell.str.endswith("buyT")] if cell == "SELLING BOOK" else res[res.cell == cell]
    r = dict(cell=cell)
    for lab, m in (("all", np.ones(len(x), bool)), ("v1", x.keep.values), ("v2", x.keep2.values), ("v3", x.keep3.values)):
        y = x[m]; d = y.groupby("event").pnl.sum()
        r.update({f"{lab}_n": len(y), f"{lab}_loss": int((y.win == 0).sum()), f"{lab}_usd": round(y.usd.sum()), f"{lab}_pnl": round(y.pnl.sum()),
                  f"{lab}_roi": f"{y.pnl.sum()/y.usd.sum():+.1%}" if y.usd.sum() > 0 else "", f"{lab}_worst": round(d.min()) if len(d) else 0})
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
los2 = res[(res.win == 0) & res.keep2 & ~res.cell.str.endswith("buyT")]
print(f"losing trades kept by v2: {len(los2)}" + ("" if los2.empty else "\n" + los2.assign(pnl=los2.pnl.round(0))[["cell", "event", "dow", "market", "entry", "pct", "vwap", "pnl", "r24", "trend"]].to_string(index=False)))
los3 = res[(res.win == 0) & res.keep3 & ~res.cell.str.endswith("buyT")]
print(f"losing trades kept by v3: {len(los3)}" + ("" if los3.empty else "\n" + los3.assign(pnl=los3.pnl.round(0))[["cell", "event", "dow", "market", "entry", "pct", "z", "rv", "vwap", "pnl", "r24", "trend"]].to_string(index=False)))
sel = res[~res.cell.str.endswith("buyT")]
if len(sel): print("selling trades by z (v1-kept only): " + "; ".join(f"{c_}: median z {x_.z.median():.1f}, {int((x_.z >= Z3[c_.split()[1]]).sum())}/{len(x_)} at or above the v3 floor" for c_, x_ in sel[sel.keep].groupby("cell")))

print(f"\n=== 7. EACH FILTER AS ITS OWN STRATEGY (use this for comparing filters) ===")
print("Sections 5 and 6 pick each market's first in-limit snapshot with no filter, then tick it kept or skipped. That understates a filter: it never waits for a later")
print("snapshot that would pass, and the daily cap is spent on trades the filter would not take. Here each filter enters at the first snapshot that passes it and")
print(f"has the whole ${a.cap:,.0f} cap per cell per day to itself. 'fees' = taker fee at rate {a.fee_rate} (shares x rate x price x (1 - price)); 'net' = pnl - fees.")
S7 = pd.DataFrame(strat)
if len(S7):
    S7.to_pickle(os.path.join(a.data_dir, "c11_trades.pkl"))      # every paper trade of every strategy, for c17_expected_value.py
    R7 = S7.dropna(subset=["pnl"]); rows = []
    for cell in order + ["SELLING BOOK", "ALL"]:
        x = R7 if cell == "ALL" else R7[~R7.cell.str.endswith("buyT")] if cell == "SELLING BOOK" else R7[R7.cell == cell]
        r = dict(cell=cell)
        for lab in ("none", "v1", "v2", "v3"):
            y = x[x.strategy == lab]; d = y.groupby("event").pnl.sum()
            r.update({f"{lab}_n": len(y), f"{lab}_loss": int((y.win == 0).sum()), f"{lab}_usd": round(y.usd.sum()), f"{lab}_pnl": round(y.pnl.sum()), f"{lab}_fees": round(y.fee.sum()),
                      f"{lab}_net": round(y.pnl.sum() - y.fee.sum()), f"{lab}_roi": f"{(y.pnl.sum() - y.fee.sum())/y.usd.sum():+.1%}" if y.usd.sum() > 0 else "", f"{lab}_worst": round(d.min()) if len(d) else 0})
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    sb = R7[~R7.cell.str.endswith("buyT")]
    for lab in ("v1", "v2", "v3"):
        y = sb[sb.strategy == lab]; late = y[y.waited_min > 0]
        print(f"{lab} selling trades: {len(y)}; entered later than the unfiltered first snapshot: {len(late)} (median wait {late.waited_min.median() if len(late) else 0:.0f} min); losses: {int((y.win == 0).sum())}")
    lo7 = sb[(sb.win == 0) & (sb.strategy != "none")]
    print(f"losing selling trades taken by a filter: {len(lo7)}" + ("" if lo7.empty else "\n" + lo7.assign(pnl=lo7.pnl.round(0), usd=lo7.usd.round(0))[["strategy", "cell", "event", "dow", "market", "entry", "waited_min", "pct", "z", "vwap", "usd", "pnl", "r24", "trend"]].to_string(index=False)))
    d7 = R7.assign(net=R7.pnl - R7.fee).pivot_table(index="event", columns="strategy", values="net", aggfunc="sum").reindex(columns=["none", "v1", "v2", "v3"])
    ds = sb.assign(net=sb.pnl - sb.fee).pivot_table(index="event", columns="strategy", values="net", aggfunc="sum").reindex(columns=["none", "v1", "v2", "v3"])
    print("\nnet P&L by event-day — selling rules only | all rules:"); print(pd.concat({"selling": ds, "all": d7}, axis=1).round(0).to_string(na_rep=""))

# ---------- 8. the sized strategy ----------
def sized_section(MODEL, sized_cand, sname, head, others=()):
    BANK, KF, TCAP, DCAP, SAFE = a.bankroll, MODEL["kelly"], MODEL["trade_cap"] * a.bankroll / MODEL["bankroll"], a.bankroll * MODEL["day_cap"], MODEL["safety"]
    print(head)
    print(f"Enter at the first snapshot where filter v1 passes and the price leaves a cautious edge: price < 1 - {SAFE} x predicted loss rate. Stake = {KF} x Kelly share x ${BANK:,.0f},")
    print(f"at most ${TCAP:,.0f} per trade, buying only book levels that still leave a cautious edge. One budget of ${DCAP:,.0f} per event-day across every rule and both assets, spent in time order.")
    sized, seen, spent8 = [], set(), {}
    for cnd in sorted(sized_cand, key=lambda x_: x_["ts"]):
        k_ = (cnd["asset"], cnd["code"], cnd["event"], cnd["direction"], cnd["strike"])
        if k_ in seen: continue
        left = DCAP - spent8.get(cnd["event"], 0.0)
        if left <= 1: continue                                    # the day's budget is used up; a later market may not enter either
        seen.add(k_)
        be = 1 - cnd["px"]; target = min(KF * BANK * (be - cnd["L"]) / be, TCAP, left)
        r_ = argparse.Namespace(bids_json=cnd["bids_json"], asks_json=cnd["asks_json"])
        cost, shares = walk(r_, cnd["side"], 1 - cnd["L"] - EPS, target)
        if cost < a.min_trade: continue
        spent8[cnd["event"]] = spent8.get(cnd["event"], 0.0) + cost
        o = cnd["o"]; win = None if o is None else (o if cnd["side"] == "yes" else 1 - o); vw = cost / shares; tg_ = cnd["tg"]
        sized.append(dict(strategy=sname, cell=cnd["cell"], asset=cnd["asset"], code=cnd["code"], side=cnd["side"], hrs=round(cnd["hrs"], 2), rv=tg_["rv"], event=cnd["event"],
                          market=f"{cnd['direction']}{cnd['strike']:g}", entry=datetime.fromtimestamp(cnd["ts"], NY).strftime("%m-%d %H:%M"), waited_min=0, pct=round(cnd["pct"], 2),
                          z=round(zscore(cnd["code"], cnd["pct"], tg_["rv"]), 2), vwap=round(vw, 4), usd=cost, fee=shares * a.fee_rate * vw * (1 - vw), win=win, pnl=None if win is None else shares * win - cost,
                          r24=tg_["r24"], trend=tg_["trend"], dow=tg_["dow"], z_left=round(cnd["z_left"], 2), p_hat=cnd["p_hat"], cautious=cnd["L"], target=target))
    S8 = pd.DataFrame(sized)
    if S8.empty: print("no sized trades: no snapshot offered a cautious edge")
    else:
        R8 = S8.dropna(subset=["pnl"]); rows = []
        for cell in [o_ for o_ in order if o_ in set(S8.cell)] + ["ALL SIZED"]:
            x = R8 if cell == "ALL SIZED" else R8[R8.cell == cell]
            if x.empty: continue
            d = (x.pnl - x.fee).groupby(x.event).sum()
            rows.append(dict(cell=cell, trades=len(x), losses=int((x.win == 0).sum()), staked=round(x.usd.sum()), avg_price=round(np.average(x.vwap, weights=x.usd), 4), price_affords=f"{(1 - np.average(x.vwap, weights=x.usd)):.2%}",
                             predicted_loss=f"{np.average(x.p_hat, weights=x.usd):.2%}", cautious=f"{np.average(x.cautious, weights=x.usd):.2%}", pnl=round(x.pnl.sum()), fees=round(x.fee.sum()),
                             net=round(x.pnl.sum() - x.fee.sum()), roi=f"{(x.pnl.sum() - x.fee.sum())/x.usd.sum():+.1%}", worst_day=round(d.min()), days=x.event.nunique()))
        print(pd.DataFrame(rows).to_string(index=False))
        d8 = (R8.pnl - R8.fee).groupby(R8.event).sum(); u8 = S8.groupby("event").usd.sum()
        print(f"days traded {S8.event.nunique()} of {len(days)}; staked per traded day ${u8.mean():,.0f} (max ${u8.max():,.0f} against the ${DCAP:,.0f} budget); expected losses from the model {R8.p_hat.sum():.2f} of {len(R8)} trades, actual {int((R8.win == 0).sum())}")
        if len(S7):
            sb7 = S7.dropna(subset=["pnl"]); sb7 = sb7[~sb7.cell.str.endswith("buyT")]
            cmp_ = [dict(book=("no filter" if l_ == "none" else l_) + ", flat up to the cap", trades=len(y_), losses=int((y_.win == 0).sum()), staked=round(y_.usd.sum()), net=round(y_.pnl.sum() - y_.fee.sum()),
                         roi=f"{(y_.pnl.sum() - y_.fee.sum())/y_.usd.sum():+.1%}" if y_.usd.sum() > 0 else "") for l_ in ("none", "v1", "v2", "v3") for y_ in [sb7[sb7.strategy == l_]]]
            for l_, y_ in others:
                y_ = y_.dropna(subset=["pnl"]) if len(y_) else y_
                if len(y_): cmp_.append(dict(book=l_, trades=len(y_), losses=int((y_.win == 0).sum()), staked=round(y_.usd.sum()), net=round(y_.pnl.sum() - y_.fee.sum()), roi=f"{(y_.pnl.sum() - y_.fee.sum())/y_.usd.sum():+.1%}"))
            cmp_.append(dict(book="sized (this section)", trades=len(R8), losses=int((R8.win == 0).sum()), staked=round(R8.usd.sum()), net=round(R8.pnl.sum() - R8.fee.sum()), roi=f"{(R8.pnl.sum() - R8.fee.sum())/R8.usd.sum():+.1%}"))
            print("\nselling rules side by side (paper, taker, after fees):"); print(pd.DataFrame(cmp_).to_string(index=False))
        print("\nnet P&L and stake by event-day:"); print(pd.DataFrame({"net": d8.round(0), "staked": u8.round(0), "trades": S8.groupby("event").size()}).to_string(na_rep=""))
        show8 = S8.assign(usd=S8.usd.round(0), target=S8.target.round(0), net=(S8.pnl - S8.fee).round(0), p_hat=(S8.p_hat * 100).round(2), cautious=(S8.cautious * 100).round(2), afford=((1 - S8.vwap) * 100).round(2))
        print("\nevery sized trade (predicted loss %, cautious loss %, what the price affords %):")
        print(show8[["cell", "event", "dow", "market", "entry", "hrs", "pct", "z_left", "r24", "p_hat", "cautious", "afford", "vwap", "target", "usd", "win", "net"]].to_string(index=False))
    return S8
S8 = S9 = pd.DataFrame()
if MODEL:
    S8 = sized_section(MODEL, sized_cand, "sized", f"\n=== 8. SIZED STRATEGY (model frozen on {MODEL['fitted_on']}; days after that are out of sample) ===")
else:
    print(f"\n(section 8 skipped: no model file at {a.model} — run c18_sizing.py --save-model {a.model})")
if MODEL_IV:
    S9 = sized_section(MODEL_IV, sized_cand_iv, "sized_iv", f"\n=== 9. SIZED STRATEGY, TYPICAL MOVE FROM THE OPTIONS (candidate frozen 2026-12-08, fitted on {MODEL_IV['fitted_on']}; event-days after 2026-12-08 are out of sample) ===\n"
                       "Same rules as section 8 with one change: a 'typical move' is Deribit's 30-day implied volatility (DVOL, last hourly close known at the snapshot) instead of the past 30 days of realized moves.",
                       others=[("sized, section 8", S8)])
    if len(S9):
        fwd = S9.dropna(subset=["pnl"]); fwd = fwd[fwd.event > "2026-12-08"]; f8 = S8.dropna(subset=["pnl"]) if len(S8) else S8; f8 = f8[f8.event > "2026-12-08"] if len(f8) else f8
        line = lambda x_: f"{len(x_)} trades, {int((x_.win == 0).sum())} losses, ${x_.usd.sum():,.0f} staked, net ${(x_.pnl.sum() - x_.fee.sum()):,.0f}" if len(x_) else "no resolved trades yet"
        print(f"\nforward only (event-days after 2026-12-08): section 9: {line(fwd)}   |   section 8 on the same days: {line(f8)}")
else:
    print(f"\n(section 9 skipped: no model file at {a.model_iv} — run c28_regime_study.py --save-model {a.model_iv})")
# ---------- 11. the late-window candidate ----------
S11 = pd.DataFrame(late_rows)
print(f"\n=== 11. LATE-WINDOW CANDIDATE (frozen {LATE['frozen']}; event-days after that are out of sample) ===")
print(f"Touch ladder, either direction: last {LATE['hours']} hours, levels {LATE['z'][0]} to {LATE['z'][1]} typical moves away for the time left (any % distance), No at {LATE['limit']} or less,")
print(f"v1's 24h-move condition for the direction, never a touched level. Taker, first qualifying snapshot per level, up to ${a.cap:,.0f} per direction per asset per event-day.")
if S11.empty: print("no late-window trades")
else:
    S11.to_pickle(os.path.join(a.data_dir, "c11_late.pkl"))
    R11 = S11.dropna(subset=["pnl"]).copy(); R11["net"] = R11.pnl - R11.fee; rows = []
    for cell in sorted(R11.cell.unique()) + ["ALL LATE"]:
        x = R11 if cell == "ALL LATE" else R11[R11.cell == cell]; d = x.groupby("event").net.sum()
        rows.append(dict(cell=cell, trades=len(x), losses=int((x.win == 0).sum()), staked=round(x.usd.sum()), avg_price=round(np.average(x.vwap, weights=x.usd), 4), median_pct_away=round(x.pct.median(), 2), median_hrs=round(x.hrs.median(), 2),
                         net=round(x.net.sum(), 2), roi=f"{x.net.sum() / x.usd.sum():+.1%}", worst_day=round(d.min(), 2), days=x.event.nunique()))
    print(pd.DataFrame(rows).to_string(index=False))
    fw = R11[R11.event > LATE["frozen"]]
    print(f"forward only (event-days after {LATE['frozen']}): " + (f"{len(fw)} trades, {int((fw.win == 0).sum())} losses, ${fw.usd.sum():,.0f} staked, net ${fw.net.sum():,.2f}" if len(fw) else "no resolved trades yet"))
    print("\nnet and stake by event-day:"); print(R11.groupby("event").agg(net=("net", "sum"), staked=("usd", "sum"), trades=("net", "size")).round(2).to_string())
    lo_ = R11[R11.win == 0]
    if len(lo_): print("\nlosing late-window trades:"); print(lo_[["cell", "event", "market", "entry", "hrs", "pct", "z", "vwap", "usd", "net", "r24"]].round(2).to_string(index=False))
    if a.trades: print("\nevery late-window trade:"); print(S11[["cell", "event", "dow", "market", "entry", "hrs", "pct", "z", "r24", "vwap", "usd", "win"]].round(3).to_string(index=False))

# ---------- 13. v1 + distance in typical moves ----------
print(f"\n=== 13. V1 + AT LEAST {MOVES['k']:g} TYPICAL MOVES AWAY (frozen {MOVES['frozen']}, and the live trader's rule from that day; event-days after it are out of sample) ===")
print(f"v1 as it stands, and for sell downside and sell upside the level must also be at least {MOVES['k']:g} typical moves away for the time left at the snapshot. One typical move = the past")
print(f"From event-day {SUNDAY['start']} New York Sundays need {SUNDAY['k']:g} instead of {MOVES['k']:g} (c70, c71); earlier Sundays stay at {MOVES['k']:g}, as the live trader ran them.")
print("30 days' daily move (rv / sqrt(365)) x sqrt(hours left / 24). v1's own bands still apply, so a trade can only move further away or later in the window, never closer. Carry is as in v1.")
if len(S7) and (S7.strategy == "v1m").any():
    T13 = S7[S7.strategy.isin(["v1", "v1m"]) & S7.code.isin(["sellDn", "sellUp"])].copy(); T13["mv"] = [moves_left(p_, h_, r_) for p_, h_, r_ in zip(T13.pct, T13.hrs, T13.rv)]
    R13 = T13.dropna(subset=["pnl"]).copy(); R13["net"] = R13.pnl - R13.fee; rows = []
    for lab, m in (("whole period", np.ones(len(R13), bool)), (f"forward only (after {MOVES['frozen']})", (R13.event > MOVES["frozen"]).values)):
        for st, nm in (("v1", "v1"), ("v1m", f"v1 + {MOVES['k']:g} moves")):
            for cell in ("sellDn", "sellUp", "both"):
                x = R13[m & (R13.strategy == st).values & ((R13.code == cell).values if cell != "both" else True)]
                if x.empty: rows.append(dict(period=lab, book=nm, rule=cell, trades=0)); continue
                d = x.groupby("event").net.sum()
                rows.append(dict(period=lab, book=nm, rule=cell, trades=len(x), losses=int((x.win == 0).sum()), staked=round(x.usd.sum()), avg_price=round(np.average(x.vwap, weights=x.usd), 4), median_pct_away=round(x.pct.median(), 2),
                                 median_moves=round(x.mv.median(), 2), median_hrs_left=round(x.hrs.median(), 1), net=round(x.net.sum(), 2), roi=f"{x.net.sum() / x.usd.sum():+.1%}", days=x.event.nunique(), worst_day=round(d.min(), 2)))
    print(pd.DataFrame(rows).to_string(index=False))
    k1 = R13[R13.strategy == "v1"]; km = R13[R13.strategy == "v1m"]; sm = set(zip(km.cell, km.event)); s1 = set(zip(k1.cell, k1.event))
    gone = k1[[k_ not in sm for k_ in zip(k1.cell, k1.event)]]; moved = km.merge(k1[["cell", "event", "market", "entry"]], on=["cell", "event"], suffixes=("", "_v1")); moved = moved[(moved.market != moved.market_v1) | (moved.entry != moved.entry_v1)]
    print(f"against v1: {len(gone)} rule-days v1 trades that this skips ({int((gone.win == 0).sum())} losses, net ${gone.net.sum():+,.2f}); {len(moved)} rule-days where it takes a different level or a later minute; {len(km) - len(moved)} the same level and minute as v1; {len(km)} trades in all")
    lo13 = km[km.win == 0]
    if len(lo13): print("\nlosing trades of v1 + moves:"); print(lo13[["cell", "event", "market", "entry", "hrs", "pct", "mv", "rv", "vwap", "usd", "net", "r24"]].round(2).to_string(index=False))
    if len(gone): print("\nv1 trades it skips (never far enough inside the window and price limit):"); print(gone[["cell", "event", "market", "entry", "hrs", "pct", "mv", "rv", "vwap", "usd", "win", "net"]].round(2).to_string(index=False))
    if a.trades: print("\nevery v1 + moves trade:"); print(T13[T13.strategy == "v1m"][["cell", "event", "dow", "market", "entry", "hrs", "pct", "mv", "rv", "r24", "vwap", "usd", "win"]].round(3).to_string(index=False))
else: print("no trades")

# ---------- 14. the add-on candidate ----------
print(f"\n=== 14. ADD-ON CANDIDATE (frozen {ADDON['frozen']}; event-days after that are out of sample) ===")
print(f"After a section-13 trade: ONE more purchase of the same level, up to ${a.cap:g}, at the first later snapshot where the level still passes the whole rule (still at least")
print(f"{MOVES['k']:g} typical moves away for the time left) and No is on offer at least {ADDON['d'] * 100:g}c below the price first paid. An add-on wins or loses with its base trade, so a losing")
print("base trade with an add-on costs twice: read the 'lost' column and the worst day, not the total.")
S14 = pd.DataFrame(addon_rows)
if len(S14):
    R14 = S14.dropna(subset=["pnl"]).copy(); R14["net"] = R14.pnl - R14.fee; rows = []; B14 = S7[(S7.strategy == "v1m") & S7.code.isin(["sellDn", "sellUp"])].dropna(subset=["pnl"]).copy(); B14["net"] = B14.pnl - B14.fee
    for lab, m, mb in (("whole period", np.ones(len(R14), bool), np.ones(len(B14), bool)), (f"forward only (after {ADDON['frozen']})", (R14.event > ADDON["frozen"]).values, (B14.event > ADDON["frozen"]).values)):
        x = R14[m]; bb = B14[mb]; both = pd.concat([bb.groupby("event").net.sum(), x.groupby("event").net.sum()], axis=1).fillna(0).sum(axis=1)
        rows.append(dict(period=lab, base_trades=len(bb), base_lost=int((bb.win == 0).sum()), base_net=round(bb.net.sum(), 2), addons=len(x), addons_lost=int((x.win == 0).sum()) if len(x) else 0, addon_staked=round(x.usd.sum()) if len(x) else 0,
                         addon_avg_price=round(np.average(x.vwap, weights=x.usd), 4) if len(x) else None, addon_net=round(x.net.sum(), 2) if len(x) else 0.0, addon_roi=f"{x.net.sum() / x.usd.sum():+.1%}" if len(x) else "",
                         base_worst_day=round(bb.groupby("event").net.sum().min(), 2) if len(bb) else None, with_addons_worst_day=round(both.min(), 2) if len(both) else None))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nevery add-on:"); print(S14[["cell", "event", "market", "base_entry", "base_px", "entry", "mins_after", "hrs", "pct", "mv", "vwap", "usd", "win", "pnl"]].round(3).to_string(index=False))
    S14.to_pickle(os.path.join(a.data_dir, "c11_addon.pkl"))
else: print("no add-ons yet")

# ---------- 15. the second-trade candidate ----------
print(f"\n=== 15. SECOND-TRADE CANDIDATE (frozen {SECOND['frozen']}; event-days after that are out of sample) ===")
print(f"On a rule, asset and day where section 13 has traded and used its ${a.cap:g} cap: ONE more level, the first other level to pass the whole rule afterwards, bought with a")
print(f"${a.cap:g} cap of its own. Both are held to the end. Two positions on one asset in one direction can lose together: read the 'lost' column and the worst day.")
S15 = pd.DataFrame(second_rows)
if len(S15):
    R15 = S15.dropna(subset=["pnl"]).copy(); R15["net"] = R15.pnl - R15.fee; rows = []; B15 = S7[(S7.strategy == "v1m") & S7.code.isin(["sellDn", "sellUp"])].dropna(subset=["pnl"]).copy(); B15["net"] = B15.pnl - B15.fee
    for lab, m, mb in (("whole period", np.ones(len(R15), bool), np.ones(len(B15), bool)), (f"forward only (after {SECOND['frozen']})", (R15.event > SECOND["frozen"]).values, (B15.event > SECOND["frozen"]).values)):
        x = R15[m]; bb = B15[mb]; both = pd.concat([bb.groupby("event").net.sum(), x.groupby("event").net.sum()], axis=1).fillna(0).sum(axis=1)
        rows.append(dict(period=lab, base_trades=len(bb), base_lost=int((bb.win == 0).sum()), base_net=round(bb.net.sum(), 2), seconds=len(x), seconds_lost=int((x.win == 0).sum()) if len(x) else 0, second_staked=round(x.usd.sum()) if len(x) else 0,
                         second_avg_price=round(np.average(x.vwap, weights=x.usd), 4) if len(x) else None, second_median_moves=round(x.mv.median(), 2) if len(x) else None, second_net=round(x.net.sum(), 2) if len(x) else 0.0, second_roi=f"{x.net.sum() / x.usd.sum():+.1%}" if len(x) else "",
                         base_worst_day=round(bb.groupby("event").net.sum().min(), 2) if len(bb) else None, with_seconds_worst_day=round(both.min(), 2) if len(both) else None))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nevery second trade:"); print(S15[["cell", "event", "first_market", "first_entry", "market", "entry", "mins_after", "hrs", "pct", "mv", "vwap", "usd", "win", "pnl"]].round(3).to_string(index=False))
    S15.to_pickle(os.path.join(a.data_dir, "c11_second.pkl"))
else: print("no second trades yet")

# ---------- 16. the close-ladder candidate ----------
S16 = pd.DataFrame(abv_rows)
print(f"\n=== 16. CLOSE-LADDER CANDIDATE (frozen {ABV['frozen']}; event-days after that are out of sample) ===")
print(f"'Above' ladder, last hour before the noon close: Yes on a strike below the price or No on one above it, {ABV['k']:g}+ typical moves away on BOTH the 30-day and the last-4-hours measure, {ABV['limit']} or less.")
print(f"One level per asset, side and event-day, up to ${a.cap:g}. 'expected_lost' and 'expected_net' come from 2020-24 candles: c60 expected about +0.9% on stake, so read the result against them, not against zero losses.")
if S16.empty: print("no close-ladder candidate trades yet")
else:
    S16.to_pickle(os.path.join(a.data_dir, "c11_above2.pkl")); R16 = S16.dropna(subset=["pnl"]).copy(); R16["net"] = R16.pnl - R16.fee; R16["exp_net"] = R16.usd * ((1 - R16.exp_loss) / R16.vwap - 1) - R16.fee; rows = []
    for lab, x in (("whole period", R16), (f"forward only (after {ABV['frozen']})", R16[R16.event > ABV["frozen"]]), ("ETH", R16[R16.asset == "ethereum"]), ("BTC", R16[R16.asset == "bitcoin"]), ("Yes, strike below", R16[R16.code == "abvYes"]), ("No, strike above", R16[R16.code == "abvNo"])):
        if x.empty: rows.append(dict(book=lab, trades=0)); continue
        rows.append(dict(book=lab, trades=len(x), lost=int((x.win == 0).sum()), expected_lost=round(x.exp_loss.sum(), 1), avg_price=round(np.average(x.vwap, weights=x.usd), 4), staked=round(x.usd.sum()), median_stake=round(x.usd.median()), net=round(x.net.sum(), 2), roi=f"{x.net.sum() / x.usd.sum():+.1%}",
                         expected_net=round(x.exp_net.sum(), 2), days=x.event.nunique(), worst_day=round(x.groupby("event").net.sum().min(), 2)))
    print(pd.DataFrame(rows).to_string(index=False)); print("\nevery trade:"); print(S16[["cell", "event", "dow", "market", "entry", "mins_left", "pct", "mv30", "mv4", "vwap", "usd", "exp_loss", "win", "pnl"]].round(3).to_string(index=False))

# ---------- 17. the Friday/Saturday candidate ----------
S17 = pd.DataFrame(quiet_rows)
print(f"\n=== 17. FRIDAY/SATURDAY CANDIDATE (frozen {QUIET['frozen']}; event-days after that are out of sample) ===")
print(f"PAPER only. The live 'hit' rule on New York Fridays and Saturdays, but {QUIET['k']:g} typical moves instead of {MOVES['k']:g} and levels from {QUIET['pct'][0]:g}% away instead of 3% up / 4% down. Up to ${a.cap:g} per rule, asset and day.")
print("c71 expected only a small gain over the live rule: since 2020 the nearest allowed level was hit on 2.9% of these evenings, against 0.6% for the live rule. Judge it against the live rule's row, not on its own.")
if S17.empty: print("no Friday/Saturday candidate trades yet")
else:
    S17.to_pickle(os.path.join(a.data_dir, "c11_quiet.pkl")); R17 = S17.dropna(subset=["pnl"]).copy(); R17["net"] = R17.pnl - R17.fee; rows = []
    L17 = S7[(S7.strategy == "v1m") & S7.code.isin(["sellDn", "sellUp"]) & S7.dow.isin(["Fri", "Sat"])].dropna(subset=["pnl"]).copy(); L17["net"] = L17.pnl - L17.fee
    for lab, lo_ in (("whole period", ""), (f"forward only (after {QUIET['frozen']})", QUIET["frozen"])):
        for nm, y in ((f"{QUIET['k']:g} moves, {QUIET['pct'][0]:g}%+", R17), (f"live rule ({MOVES['k']:g} moves)", L17)):
            x = y[y.event > lo_]
            if x.empty: rows.append(dict(period=lab, book=nm, trades=0)); continue
            rows.append(dict(period=lab, book=nm, trades=len(x), lost=int((x.win == 0).sum()), avg_price=round(np.average(x.vwap, weights=x.usd), 4), staked=round(x.usd.sum()), net=round(x.net.sum(), 2), roi=f"{x.net.sum() / x.usd.sum():+.1%}", days=x.event.nunique(), worst_day=round(x.groupby("event").net.sum().min(), 2)))
    print(pd.DataFrame(rows).to_string(index=False)); print("\nevery trade:"); print(S17[["cell", "event", "dow", "market", "entry", "hrs", "pct", "mv", "r24", "vwap", "usd", "win", "pnl"]].round(3).to_string(index=False))

# ---------- 12. the downside-Yes candidate ----------
S12 = pd.DataFrame(dny_rows)
print(f"\n=== 12. DOWNSIDE-YES CANDIDATE (frozen {DNY['frozen']}; event-days after that are out of sample) ===")
print(f"Touch ladder: BUY YES on a level {DNY['pct'][0]}-{DNY['pct'][1]}% below the price with {DNY['hours'][0]}-{DNY['hours'][1]} hours left (06:00-12:00 New York), Yes at {DNY['limit']} or less, never a touched level.")
print(f"Taker, the first qualifying snapshot (nearest level first), one trade per asset per event-day, ${DNY['stake'] * a.bankroll:,.0f} a trade (1% of capital). 'every week' takes any day;")
print(f"'falling week' only enters while the price is down {abs(DNY['fall']):g}% or more over the past 7 days. Most trades LOSE: the result rests on a few wins, so read the count of wins, not the total.")
if S12.empty: print("no downside-Yes trades")
else:
    S12.to_pickle(os.path.join(a.data_dir, "c11_dny.pkl"))
    R12 = S12.dropna(subset=["pnl"]).copy(); R12["net"] = R12.pnl - R12.fee; rows = []; NM = {"all": "every week", "fall": "falling week"}
    for ver in ("all", "fall"):
        for lab, x in ((NM[ver] + ", whole period", R12[R12.strategy == ver]), (NM[ver] + f", forward only (after {DNY['frozen']})", R12[(R12.strategy == ver) & (R12.event > DNY["frozen"])])):
            if x.empty: rows.append(dict(book=lab, trades=0)); continue
            d = x.groupby("event").net.sum()
            rows.append(dict(book=lab, trades=len(x), wins=int((x.win == 1).sum()), hit_pct=round((x.win == 1).mean() * 100, 1), avg_price=round(x.vwap.mean(), 4), staked=round(x.usd.sum()), net=round(x.net.sum(), 2),
                             roi=f"{x.net.sum() / x.usd.sum():+.1%}", winning_days=int(x[x.win == 1].event.nunique()), days=x.event.nunique(), worst_day=round(d.min(), 2), best_day=round(d.max(), 2), longest_losing_run=int(max((len(list(g_)) for k_, g_ in __import__("itertools").groupby(x.sort_values("event").win) if k_ == 0), default=0))))
    print(pd.DataFrame(rows).to_string(index=False))
    w_ = R12[(R12.win == 1) & (R12.strategy == "all")]
    if len(w_): print("\nwinning trades (every-week version; '7d' = the 7-day move at entry, so -3 or lower is also a falling-week trade):"); print(w_[["cell", "event", "market", "entry", "hrs", "pct", "vwap", "usd", "net", "r24", "r7"]].round(2).to_string(index=False))
    if a.trades: print("\nevery downside-Yes trade:"); print(S12[["strategy", "cell", "event", "dow", "market", "entry", "hrs", "pct", "r24", "r7", "vwap", "usd", "win"]].round(3).to_string(index=False))
    pend12 = S12[S12.pnl.isna() & (S12.strategy == "all")]
    if len(pend12): print("\npending: " + "; ".join(f"{r_.cell} {r_.market} ({r_.event}) at {r_.vwap:.3f}" for r_ in pend12.itertuples()))

if len(S7) and (len(S8) or len(S9)):
    pd.concat([S7] + [x_[[c_ for c_ in S7.columns if c_ in x_.columns]] for x_ in (S8, S9) if len(x_)], ignore_index=True).to_pickle(os.path.join(a.data_dir, "c11_trades.pkl"))

# ---------- 10. return on capital ----------
if len(S7):
    B = pd.concat([S7] + [x_[[c_ for c_ in S7.columns if c_ in x_.columns]] for x_ in (S8, S9, S11) if len(x_)], ignore_index=True).dropna(subset=["pnl"])
    B = B[~B.cell.str.endswith("buyT")].copy(); B["net"] = B.pnl - B.fee
    # the live book's rule (trader/core.py): v1 with no sell-upside on Fed decision days. Each rule has its own daily cap, so dropping those trades changes no other trade.
    fed_p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trader", "fed_days.json")
    FED = set(json.load(open(fed_p))["days"]) if os.path.exists(fed_p) else set()
    rules_p = os.path.join(os.path.dirname(fed_p), "live_rules.json"); LIVE_RULES = set(json.load(open(rules_p))["rules"]) if os.path.exists(rules_p) else {"carry", "sellDn", "sellUp"}
    LIVE_MOVES = json.load(open(rules_p)).get("min_moves") if os.path.exists(rules_p) else None
    if LIVE_MOVES is not None and abs(float(LIVE_MOVES) - MOVES["k"]) > 1e-9: print(f"NOTE: the live trader's min_moves ({LIVE_MOVES}) is not section 13's {MOVES['k']:g}; the 'v1, live rule' row below uses section 13's trades and is NOT what live runs.")
    DAY_ = json.load(open(rules_p)) if os.path.exists(rules_p) else {}
    if DAY_.get("min_moves_by_day") != {"Sun": SUNDAY["k"]} or DAY_.get("min_moves_by_day_from") != SUNDAY["start"]: print("NOTE: the live trader's weekday minimums (trader/live_rules.json) are not section 13's Sunday minimum; the 'v1, live rule' row is NOT what live runs.")
    vf = B[(B.strategy == ("v1m" if LIVE_MOVES is not None else "v1")) & B.code.isin(LIVE_RULES) & ~((B.code == "sellUp") & B.event.isin(FED))].assign(strategy="v1_fed"); B = pd.concat([B, vf], ignore_index=True)
    NAMES = {"none": "no filter", "v1": "v1", "v1m": f"v1 + {MOVES['k']:g} moves", "v1_fed": "v1, live rule", "v2": "v2", "v3": "v3", "sized": "sized", "sized_iv": "sized, options", "late": "late window"}
    print(f"\n=== 10. RETURN ON CAPITAL (selling rules; capital ${a.bankroll:,.0f}, fixed — profits are not re-staked) ===")
    print("'on staked' = net / everything staked (edge per $ per trade). 'on capital' = net / the capital, over the whole period, not annualised. Every trade settles within a day, so the capital in use")
    print("on a day is about that event-day's stake ('largest day'); a book whose largest day is above 100% of capital could not have been run in full on this capital.")
    print("'v1, live rule' = what the live trader runs: v1 with no sell-upside on Fed decision days (trader/fed_days.json, since 2026-12-12) and only the rules listed in")
    print("trader/live_rules.json (" + ", ".join(sorted(LIVE_RULES)) + "; carry off since 2026-12-13)" + (f", with touch levels at least {LIVE_MOVES:g} typical moves away (since 2026-12-13; {SUNDAY['k']:g} on Sundays since {SUNDAY['start']})" if LIVE_MOVES is not None else "") + ". v1 itself stays as frozen, carry included.")
    alld = sorted(B.event.unique()); rows, run = [], {}
    for s_, nm in NAMES.items():
        x = B[B.strategy == s_]
        if x.empty: continue
        d = x.groupby("event").agg(net=("net", "sum"), usd=("usd", "sum"))
        rows.append({"book": nm, "trades": len(x), "losses": int((x.win == 0).sum()), "staked $": round(x.usd.sum()), "net $": round(x.net.sum(), 2), "on staked": f"{x.net.sum() / x.usd.sum():+.1%}",
                     "on capital": f"{x.net.sum() / a.bankroll:+.1%}", "largest day $": round(d.usd.max()), "largest day % capital": f"{d.usd.max() / a.bankroll:.0%}",
                     "worst day $": round(d.net.min(), 2), "worst day % capital": f"{d.net.min() / a.bankroll:+.1%}"})
        run[nm] = (d.net.reindex(alld).fillna(0).cumsum() / a.bankroll * 100).round(2)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nrunning return on capital, % (cumulative net / capital, by event-day):"); print(pd.DataFrame(run).to_string())

pend = t[t.pnl.isna()]
if len(pend): print("\npending (not yet resolved in the fills DBs):"); print(pend[["cell", "event", "market", "entry", "vwap", "usd"]].round(4).to_string(index=False))
if a.trades:
    print("\n=== every trade ==="); print(t.assign(usd=t.usd.round(0), pnl=t.pnl.round(2)).sort_values(["event", "cell"]).to_string(index=False))
