#!/usr/bin/env python3
"""c85_idle_cash.py — how much of the wallet is at work with both live traders, and what would raise it? (asked 2026-12-31)
    for p in 1 2 3; do python research/scripts/c85_idle_cash.py --part $p; done > research/data/c85_idle_cash.txt
c84's simulation (same histories, same assumptions) with two additions: the share of the wallet in open or unclaimed trades, hour by hour, and a 4-hour trade size that can grow with the
wallet (a % of free cash + everything open, $5 to a cap, never more than really traded at the rule's price in that minute of the history)."""
import sys
PART = sys.argv[sys.argv.index('--part') + 1]
import numpy as np, pandas as pd
src = open("research/scripts/c84_wallet_path_two_bots.py").read(); src = src[src.index("import contextlib"):src.index("CLAIM = 24.5")]; exec(src)
UT = table(ud, U, lambda r: ("u", r.t, r.end + .05, r.price, float(r.win == 0), float(r.stake)))
def path(rng, hw, uw, n, start=100.0, pct=None, ucap=50.0, fixed=10.0, claim="daily", hcap=50.0, grow=True):
    free = start; op = []; W = []; busy = []; risk = []; made = [0.0, 0.0]; miss = tot = 0
    for k in range(n // 7 + 1):
        h0, u0 = hw[rng.integers(len(hw))], uw[rng.integers(len(uw))]
        for i in range(7):
            D = len(W) * 24.0; ev = sorted(HT[h0 + pd.Timedelta(days=i)] + [x for x in UT[u0 + pd.Timedelta(days=i)] if rng.random() < .75], key=lambda x: x[1]); halt = False; b = np.zeros(24); q = np.zeros(24); total = free + sum(o[2] for o in op)
            free += sum(o[1] for o in op if o[0] <= D + .5); op = [o for o in op if o[0] > D + .5]
            for e in ev:
                kind, t, te, px, r = e[:5]
                if claim == "fast": free += sum(o[1] for o in op if o[0] + .25 <= D + t); op = [o for o in op if o[0] + .25 > D + t]
                own = sum(o[2] for o in op if o[3] == "h" and o[0] > D + t); tot += 1
                if kind == "h":
                    s = min(hcap, .995 * (free + own) / 4)
                    if halt or s < 5 or s * 1.002 > free: miss += 1; continue
                    s *= .95; L = rng.random() < r
                else:
                    s = fixed if pct is None else max(5.0, min(ucap, pct * (free + sum(o[2] for o in op))))
                    if s * 1.002 > free: miss += 1; continue
                    if pct is not None: s = min(s, max(e[5], 5.0))
                    L = r > .5
                fee = s * .01 * (1 - px); pay = 0.0 if L else s / px; free -= s + fee; op.append((D + te, pay, s, kind)); made[kind == "u"] += pay - s - fee; halt |= L and kind == "h"; end = 24.5 if claim == "daily" else te + .25
                for z in range(int(t), 24) if PART == '1' else (): b[z] += s * max(0, min(end, z + 1) - max(t, z)); q[z] += s * max(0, min(te, z + 1) - max(t, z))
            w = free + sum(o[1] for o in op); W.append(w); busy.append(b / max(total, 1)); risk.append(q / max(total, 1))
            if len(W) >= n: return np.array(W), made, np.array(busy), np.array(risk), miss, tot
def run(lab, hw, uw, n=365, N=300, **k):
    rng = np.random.default_rng(7); R = [path(rng, hw, uw, n, **k) for _ in range(N)]; P = np.array([r[0] for r in R]); s0 = k.get("start", 100.); low = (P / np.maximum.accumulate(np.c_[np.full(N, s0), P], 1)[:, 1:] - 1).min(1); o = {"case": lab}
    for d, q in ((30, "1 month"), (91, "3 months"), (182, "6 months"), (365, "1 year")):
        if d <= n: v = P[:, d - 1]; o[q] = f"{np.median(v):.0f} [{np.quantile(v, .1):.0f}-{np.quantile(v, .9):.0f}]"
    o["typical worst dip"] = f"{np.median(low) * 100:.0f}%"; o["bad worst dip (1 in 10)"] = f"{np.quantile(low, .1) * 100:.0f}%"; o["ever under half"] = f"{(P.min(1) < s0 / 2).mean() * 100:.0f}%"; o["below start at 1 month"] = f"{(P[:, 29] < s0).mean() * 100:.0f}%"; o["missed %"] = round(np.mean([r[4] / max(r[5], 1) for r in R]) * 100, 1); return o, R
AH, AU, TH, TU = weeks(hd), weeks(ud), weeks(hd, hg, True), weeks(ud, ug, True)
if PART == '1':
    print("##### c85 PART 1: share of the wallet in trades, average over the day, first 30 days"); rows = []; hrs = {}
    for lab, k in (("$100, now", {}), ("$100, now, prices tight", dict(tight=1)), ("$300, now", dict(start=300.)), ("$800, now", dict(start=800.)), ("$100, claimed within 15 min", dict(claim="fast")), ("$100, 4-hour at 15% of wallet", dict(pct=.15)), ("$300, 4-hour at 15%", dict(pct=.15, start=300.)), ("$800, 4-hour at 15%, cap $100", dict(pct=.15, start=800., ucap=100.))):
        t = k.pop("tight", 0); o, R = run(lab, TH if t else AH, TU if t else AU, n=30, N=200, **k); B = np.concatenate([r[2] for r in R]); Q = np.concatenate([r[3] for r in R]); hrs[lab] = Q.mean(0); rows.append({"case": lab, "in open trades %": round(Q.mean() * 100, 1), "in open or unclaimed %": round(B.mean() * 100, 1), "busiest hour (New York), % in open trades": f"{int(Q.mean(0).argmax()):02d}:00 {Q.mean(0).max() * 100:.0f}%", "hours with nothing open %": round((Q < 1e-9).mean() * 100), "days over half used at some point %": round((Q.max(1) > .5).mean() * 100)})
    print(pd.DataFrame(rows).to_string(index=False)); print("   $100 now, % in open trades by New York hour: " + " ".join(f"{h:02d}:{v * 100:.0f}" for h, v in enumerate(hrs["$100, now"])))
if PART == '2':
    print("\n##### PART 2: a 4-hour size that grows with the wallet, from $100, a year. Median [10%-90%]"); T = []
    for lab, k in (("now: $10 fixed", {}), ("$15 fixed", dict(fixed=15.)), ("$20 fixed", dict(fixed=20.)), ("10% of wallet, max $50", dict(pct=.10)), ("15%, max $50", dict(pct=.15)), ("20%, max $50", dict(pct=.20)), ("25%, max $50", dict(pct=.25)), ("35%, max $50", dict(pct=.35))): T.append(run(lab, AH, AU, **k)[0])
    print(pd.DataFrame(T).to_string(index=False));
if PART == '3':
    T = []
    for lab, k in (("now: $10 fixed", {}), ("10%, max $50", dict(pct=.10)), ("15%, max $50", dict(pct=.15)), ("25%, max $50", dict(pct=.25))): T.append(run(lab, TH, TU, **k)[0])
    print("\n--- if prices stay tight ---"); print(pd.DataFrame(T).to_string(index=False)); z = U[U.w >= "2026-06-01"]; w = (z.win == 0).mean(); g = lambda f: np.mean(np.log1p(np.where(z.win == 1, f * (1 / z.price - 1), -f))); F = np.arange(.01, .9, .01); print(f"\n   4-hour trades: loss rate {w * 100:.1f}%, average price {z.price.mean():.3f}; size that maximised growth in the history (Kelly) {F[np.argmax([g(f) for f in F])] * 100:.0f}% of the wallet; if losses were half as common again {F[np.argmax([np.mean(np.log1p(np.where(z.win == 1, f * (1 / z.price - 1), -f)) * np.where(z.win == 0, 1.5, (1 - 1.5 * w) / (1 - w))) for f in F])] * 100:.0f}%, twice as common {F[np.argmax([np.mean(np.log1p(np.where(z.win == 1, f * (1 / z.price - 1), -f)) * np.where(z.win == 0, 2, (1 - 2 * w) / (1 - w))) for f in F])] * 100:.0f}%"); both = z.groupby(["day", "window"]).win.agg(["size", lambda s: (s == 0).sum()]); both.columns = ["n", "l"]; print(f"   windows with a BTC and an ETH trade: {(both.n == 2).sum()} of {len(both)}; both lost in {(both.l == 2).sum()}, against {(both.n == 2).sum() * w * w:.1f} if they were independent"); print("   dollars really traded at the rule's price in that minute: " + ", ".join(f"{q}+ in {(z.stake >= q - .01).mean() * 100:.0f}%" for q in (10, 20, 30, 50)))
