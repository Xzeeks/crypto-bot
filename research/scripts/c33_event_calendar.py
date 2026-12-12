#!/usr/bin/env python3
"""c33_event_calendar.py — are the selling rules riskier on Fed-decision and US inflation-release days?

    python research/scripts/c33_event_calendar.py [--data-dir research/data] > research/data/c33_event_calendar.txt

Uses c12_<a>_R.pkl (every day since 2020: each rule's possible levels at its standard entry time, whether filter v1 keeps the
day, whether the level lost). ETH and BTC pooled. Event days, New York dates:
  FOMC  the day the decision is published (2:00pm ET; the two unscheduled 2020 cuts included)
  CPI   the day the Consumer Price Index is released (8:30am ET)
How each rule meets an event:
  sell upside / sell downside (entered 3pm-10pm ET for that day's touch ladder): the event has ALREADY happened when the trade
      is entered, so the question is whether the evening after it is rougher than other evenings.   "event day" = the trade's day.
  carry (entered from noon the day before, settles at noon): held THROUGH a CPI release on its own day, and through a Fed
      decision published the afternoon before.                                                      "event day" = see carry_flag.
Sources: FOMC 2021-2026 federalreserve.gov meeting calendars; CPI 2026 bls.gov release schedule (both checked 2026-12-12).
FOMC 2020 and CPI 2020-2025 are typed from memory and were not re-checked against the official pages.
"""
import argparse, os
from datetime import date, timedelta
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="research/data"); a = ap.parse_args()
def D(y, *md): return [date(y, m, d) for m, d in md]
FOMC = (D(2020, (1, 29), (3, 3), (3, 15), (4, 29), (6, 10), (7, 29), (9, 16), (11, 5), (12, 16)) + D(2021, (1, 27), (3, 17), (4, 28), (6, 16), (7, 28), (9, 22), (11, 3), (12, 15))
        + D(2022, (1, 26), (3, 16), (5, 4), (6, 15), (7, 27), (9, 21), (11, 2), (12, 14)) + D(2023, (2, 1), (3, 22), (5, 3), (6, 14), (7, 26), (9, 20), (11, 1), (12, 13))
        + D(2024, (1, 31), (3, 20), (5, 1), (6, 12), (7, 31), (9, 18), (11, 7), (12, 18)) + D(2025, (1, 29), (3, 19), (5, 7), (6, 18), (7, 30), (9, 17), (10, 29), (12, 10))
        + D(2026, (1, 28), (3, 18), (4, 29), (6, 17), (7, 29), (9, 16), (10, 28), (12, 9)))
CPI = (D(2020, (1, 14), (2, 13), (3, 11), (4, 10), (5, 12), (6, 10), (7, 14), (8, 12), (9, 11), (10, 13), (11, 12), (12, 10)) + D(2021, (1, 13), (2, 10), (3, 10), (4, 13), (5, 12), (6, 10), (7, 13), (8, 11), (9, 14), (10, 13), (11, 10), (12, 10))
       + D(2022, (1, 12), (2, 10), (3, 10), (4, 12), (5, 11), (6, 10), (7, 13), (8, 10), (9, 13), (10, 13), (11, 10), (12, 13)) + D(2023, (1, 12), (2, 14), (3, 14), (4, 12), (5, 10), (6, 13), (7, 12), (8, 10), (9, 13), (10, 12), (11, 14), (12, 12))
       + D(2024, (1, 11), (2, 13), (3, 12), (4, 10), (5, 15), (6, 12), (7, 11), (8, 14), (9, 11), (10, 10), (11, 13), (12, 11)) + D(2025, (1, 15), (2, 12), (3, 12), (4, 10), (5, 13), (6, 11), (7, 15), (8, 12), (9, 11), (10, 24), (12, 18))
       + D(2026, (1, 13), (2, 13), (3, 11), (4, 10), (5, 12), (6, 10), (7, 14), (8, 12), (9, 11), (10, 14), (11, 10), (12, 10)))
FOMC, CPI = set(FOMC), set(CPI)
R = []
for asset, pre in (("ethereum", "eth"), ("bitcoin", "btc")):
    r = pd.read_pickle(os.path.join(a.data_dir, f"c12_{pre}_R.pkl")); r = r[r.cell.isin(["carry", "sellDn", "sellUp"])].copy(); r["asset"] = asset; R.append(r)
R = pd.concat(R, ignore_index=True); R["ev"] = R.ev.astype(int); R["keep"] = R.keep.astype(bool)
touch = R.cell != "carry"
R["fomc"] = np.where(touch, R.D.isin(FOMC), R.D.map(lambda d: d - timedelta(days=1)).isin(FOMC))        # carry: the decision came out the afternoon before it settles
R["cpi"] = R.D.isin(CPI)
R["after"] = R.D.map(lambda d: d - timedelta(days=1)).isin(FOMC | CPI) & touch                          # touch rules on the day after an event
R["event"] = R.fomc | R.cpi
days = sorted(R.D.unique())
print(f"##### event-calendar study: {len(days):,} days ({days[0]} .. {days[-1]}); Fed-decision days in range {sum(d in FOMC for d in days)}, CPI days {sum(d in CPI for d in days)}; ETH and BTC pooled")
print("loss % = share of possible trades (every level in the rule's band) that lost. 'days with a loss' counts a day once however many levels lost.")
print("p = chance of a gap this large in days-with-a-loss if event days were no different (Fisher exact, two-sided). Small samples: read p above ~0.05 as 'no evidence'.")
def table(x, label):
    rows = []
    for rule in ("sellUp", "sellDn", "carry"):
        y = x[x.cell == rule]
        for flag, name in (("fomc", "Fed decision"), ("cpi", "CPI release"), ("event", "either"), ("after", "day after either")):
            if flag == "after" and rule == "carry": continue
            e, n = y[y[flag]], y[~y[flag]]
            if flag == "after": n = y[~y.after & ~y.event]
            de, dn = e.groupby("D").ev.max(), n.groupby("D").ev.max()
            p = fisher_exact([[int(de.sum()), int(len(de) - de.sum())], [int(dn.sum()), int(len(dn) - dn.sum())]])[1] if len(de) and len(dn) else np.nan
            rows.append({"rule": rule, "event": name, "event days": len(de), "with a loss": int(de.sum()), "loss % on them": round(e.ev.mean() * 100, 2), "other days": len(dn), "with a loss ": int(dn.sum()),
                         "loss % on others": round(n.ev.mean() * 100, 2), "ratio": round(e.ev.mean() / n.ev.mean(), 2) if n.ev.mean() > 0 else np.nan, "days-with-loss %: event": round(de.mean() * 100, 1), "others": round(dn.mean() * 100, 1), "p": round(p, 3)})
    print(f"\n================ {label} ================"); print(pd.DataFrame(rows).to_string(index=False))
table(R[R.keep], "TRADES FILTER v1 KEEPS (what the live book would take)")
table(R, "EVERY POSSIBLE TRADE (no filter)")
k = R.groupby(["cell", "D"]).agg(keep=("keep", "max"), event=("event", "max")).reset_index()
print("\nshare of days filter v1 keeps:  " + ", ".join(f"{c}: event days {g[g.event].keep.mean():.0%}, other days {g[~g.event].keep.mean():.0%}" for c, g in k.groupby("cell")))
x = R[R.keep & (R.cell != "carry")]; ev_days = x[x.event].D.nunique(); all_days = x.D.nunique()
tot, evl = x.groupby("D").ev.max().sum(), x[x.event].groupby("D").ev.max().sum()
print(f"\nstanding the touch rules down on event days would skip {ev_days} of {all_days} trading days ({ev_days/all_days:.1%}) and avoid {int(evl)} of {int(tot)} days with a loss ({evl/tot:.1%})")
y = R[R.keep & (R.cell != "carry") & (R.year >= 2023)]; ev2 = y[y.event].groupby("D").ev.max(); ot2 = y[~y.event].groupby("D").ev.max()
print(f"since 2023 only: event days with a loss {int(ev2.sum())} of {len(ev2)} ({ev2.mean():.1%}); other days {int(ot2.sum())} of {len(ot2)} ({ot2.mean():.1%})")
