#!/usr/bin/env python3
"""c84_wallet_path_two_bots.py — where could $100 go with both live traders on it? (asked 2026-12-31)
    python research/scripts/c84_wallet_path_two_bots.py > research/data/c84_wallet_path_two_bots.txt
Futures are built by drawing whole weeks from history: the 'hit' trades from c79 (18 August on, real purchases, 2.9 moves on Sundays) and the 4-hour price rule from c83 ('look, 60-105 s
after', 1 June on). The two are drawn separately, because their loose and tight spells have not lined up (c81). Each path is then traded in time order on one wallet:
  hit     a quarter of (free cash + its open trades), $5 to $50, 95% of it filled (c74); after a loss it is restarted the next day. Whether a trade loses is drawn from the seven-year
          loss model (c70, all years), not from the last months' record of one loss in 83, which was luck as well as skill.
  4-hour  $10; three trades in four of the backtest's are caught (the bot found 9 of 11-13 since 23 December). Wins and losses as they happened.
Cash comes back once a day, when winnings are claimed at 13:30 Hong Kong. No deposits, withdrawals or manual trades. Second 'hit' trades are left out (a few a month)."""
import contextlib, io, runpy, sys
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
with contextlib.redirect_stdout(io.StringIO()): a = runpy.run_path("research/scripts/c79_hit_price_history.py"); b = runpy.run_path("research/scripts/c83_price_rule_as_traded.py")
H = a["q"].copy(); H["t"] = 24 - H.hrs; H["w"] = pd.to_datetime(H.d); hg = pd.Series(a["gap"], a["o"]); hd = pd.date_range("2026-08-18", "2026-12-29"); U = b["V"]["look, 60-105 s after"].copy(); U["w"] = pd.to_datetime(U.day); U["t"] = U.window.str[:2].astype(int) + 4 - U.left / 60; U["end"] = U.window.str[:2].astype(int) + 4; ug = b["h"]["gap"]; ud = pd.date_range("2026-06-01", "2026-12-29"); per = lambda d: f"{d.month:02d}-{'a' if d.day <= 15 else 'b'}"
def table(days, X, f): g = dict(tuple(X.groupby("w"))); return {d: [f(r) for r in g[d].itertuples()] if d in g else [] for d in days}
HT = table(hd, H, lambda r: ("h", r.t, 24.05, r.no, float(r.pa))); UT = table(ud, U, lambda r: ("u", r.t, r.end + .05, r.price, float(r.win == 0)))
def weeks(days, gap=None, tight=None):
    out = [d for d in days if d.weekday() == 0 and d + pd.Timedelta(days=6) <= days[-1]]
    if tight is None: return out
    m = pd.Series({d: np.mean([np.log(gap[per(d + pd.Timedelta(days=i))]) for i in range(7)]) for d in out}).sort_values(); n = len(m) // 2; return list(m.index[:n]) if tight else list(m.index[n:])
CLAIM = 24.5                                                                    # 13:30 Hong Kong = 00:30 New York, in hours of the New York day
def path(rng, hw, uw, n, start=100.0, bots="hu", ud_size=10.0):
    free = start; op = []; W = []; made = {"h": 0.0, "u": 0.0}; lost = {"h": 0, "u": 0}; miss = tot = 0
    for k in range(n // 7 + 1):
        h0, u0 = hw[rng.integers(len(hw))], uw[rng.integers(len(uw))]
        for i in range(7):
            D = len(W) * 24.0; ev = sorted((HT[h0 + pd.Timedelta(days=i)] if "h" in bots else []) + ([x for x in UT[u0 + pd.Timedelta(days=i)] if rng.random() < .75] if "u" in bots else []), key=lambda x: x[1]); halt = False
            free += sum(o[1] for o in op if o[0] + .0 <= D + .5); op = [o for o in op if o[0] > D + .5]                             # the 00:30 New York claim: everything settled by then
            for kind, t, te, px, r in ev:
                own = sum(o[2] for o in op if o[3] == "h" and o[0] > D + t); tot += 1
                if kind == "h":
                    if halt: miss += 1; continue
                    s = min(50, .995 * (free + own) / 4)
                    if s < 5 or s * 1.002 > free: miss += 1; continue
                    s *= .95; L = rng.random() < r
                else:
                    s = ud_size
                    if s * 1.002 > free: miss += 1; continue
                    L = r > .5
                fee = s * .01 * (1 - px); pay = 0.0 if L else s / px; free -= s + fee; op.append((D + te, pay, s, kind)); made[kind] += pay - s - fee; lost[kind] += L; halt |= L and kind == "h"
            W.append(free + sum(o[1] for o in op))
            if len(W) >= n: return np.array(W), made, lost, miss, tot
def run(lab, hw, uw, n=365, N=2500, **k):
    rng = np.random.default_rng(7); R = [path(rng, hw, uw, n, **k) for _ in range(N)]; P = np.array([r[0] for r in R]); low = (P / np.maximum.accumulate(np.c_[np.full(N, k.get("start", 100.)), P], 1)[:, 1:] - 1).min(1); o = {"case": lab}
    for d, q in ((30, "1 month"), (91, "3 months"), (182, "6 months"), (365, "1 year")):
        if d <= n: v = P[:, d - 1]; o[q] = f"{np.median(v):.0f} [{np.quantile(v, .1):.0f}-{np.quantile(v, .9):.0f}]"; o[f"below start, {q}"] = f"{(v < k.get('start', 100.)).mean() * 100:.0f}%"
    m = lambda i, z: np.mean([r[i][z] for r in R]) / n * 30; o.update({"hit $/month": round(m(1, "h"), 1), "4-hour $/month": round(m(1, "u"), 1), "hit losses/month": round(m(2, "h"), 2), "4-hour losses/month": round(m(2, "u"), 1), "missed %": round(np.mean([r[3] / max(r[4], 1) for r in R]) * 100), "typical worst dip": f"{np.median(low) * 100:.0f}%", "ever under half": f"{(P.min(1) < k.get('start', 100.) / 2).mean() * 100:.0f}%"}); return o, P
AH, AU = weeks(hd), weeks(ud); print(f"##### c84 $100 with both traders. 'hit' weeks {len(AH)}, 4-hour weeks {len(AU)}; {len(H)} 'hit' trades (model expects {H.pa.sum():.1f} losses, {(H.win == 0).sum()} happened), {len(U)} 4-hour trades. Median [10%-90%]"); T = []; PP = {}
for lab, x, y, k in (("BOTH, mix of history", AH, AU, {}), ("both, prices stay TIGHT", weeks(hd, hg, True), weeks(ud, ug, True), {}), ("both, prices LOOSE", weeks(hd, hg, False), weeks(ud, ug, False), {}), ("hit bot alone", AH, AU, dict(bots="h")), ("4-hour bot alone", AH, AU, dict(bots="u")), ("both, starting with $200", AH, AU, dict(start=200.)), ("both, starting with $50", AH, AU, dict(start=50.))): o, PP[lab] = run(lab, x, y, **k); T.append(o)
print(pd.DataFrame(T).set_index("case").T.to_string()); P = PP["BOTH, mix of history"]; print("\nmonth by month, median: " + ", ".join(f"{m}: both {np.median(P[:, min(d, 364)]):.0f}, tight {np.median(PP['both, prices stay TIGHT'][:, min(d, 364)]):.0f}, loose {np.median(PP['both, prices LOOSE'][:, min(d, 364)]):.0f}, low {np.quantile(P[:, min(d, 364)], .1):.0f}, high {np.quantile(P[:, min(d, 364)], .9):.0f}" for m, d in enumerate([0] + [round(30.4 * i) - 1 for i in range(1, 13)]) if m))
