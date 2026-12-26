#!/usr/bin/env python3
"""c65_updown_other_markets.py — the frozen 4-hour up-or-down rule (c62), unchanged, on Solana and XRP 4-hour windows and on the DAILY up-or-down
markets (noon to noon New York) of BTC, ETH, SOL and XRP (asked 2026-12-26).

    python research/scripts/c65_updown_other_markets.py > research/data/c65_updown_other_markets.txt

Rule: 30-120 min left, leading side 1.5+ typical moves ahead on the 30-day and the 240-minute measure, 0.975 or less, $50 a window, first minute that
qualifies, filled at real taker buys printed 15-75 s later. Trades: updown_more.duckdb (c59) and updown.duckdb. Expected losses: candle history.
"""
import os, sys
import duckdb, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
D = "research/data"; P = lambda n: os.path.join(D, n); K = {}
def grid(files):
    parts = []
    for f in files:
        if os.path.exists(P(f)): d = duckdb.connect(P(f), read_only=True); parts.append(d.execute("SELECT open_ts, high, low, close FROM klines").df()); d.close()
    k = pd.concat(parts).drop_duplicates("open_ts").sort_values("open_ts"); t0 = int(k.open_ts.iloc[0]); n = (int(k.open_ts.iloc[-1]) - t0) // 60 + 1; i = (k.open_ts.values.astype("int64") - t0) // 60
    c = np.full(n, np.nan); ty = np.full(n, np.nan); c[i] = k.close.values; ty[i] = (k.high.values + k.low.values + k.close.values) / 3; c, ty = (pd.Series(v).ffill(limit=2).values for v in (c, ty)); r2 = pd.Series(np.diff(np.log(c), prepend=np.nan) ** 2)
    return dict(t0=t0, n=n, c=c, ty=ty, s30=np.sqrt(r2.rolling(43200, min_periods=20000).mean().values), s4=np.sqrt(r2.rolling(240, min_periods=200).mean().values))
for a in ("btc", "eth"): K[a] = grid([f"census_{a}.duckdb", f"{a}_hit.duckdb", f"{a}_above.duckdb"])
for a in ("sol", "xrp"): K[a] = grid([f"{a}_hit.duckdb", f"{a}_hit_monthly.duckdb"])
# history: how often a 1.5+ lead with L minutes left was lost
def hist(a, W, Ls, y0=0):
    k = K[a]; st = np.arange((-(k["t0"] // 60)) % 60, k["n"] - W - 1, 60); st = st[st > 0]; ny = pd.to_datetime(k["t0"] + 60 * st, unit="s", utc=True).tz_convert("America/New_York"); m = (ny.hour % 4 == 0) if W == 240 else (ny.hour == 12); st, ny = st[m], ny[m]; o = []
    for L in Ls:
        j = st + W - L - 1; op, en = k["ty"][st - 1], k["ty"][st + W - 1]; mv = np.log(k["c"][j] / op); z = np.minimum(np.abs(mv) / (k["s30"][j] * np.sqrt(L)), np.abs(mv) / (k["s4"][j] * np.sqrt(L))); g = np.isfinite(z) & np.isfinite(en) & (z >= 1.5) & (np.asarray(ny.year) >= y0); lose = np.where(mv > 0, en < op, en >= op)[g]; o.append(f"{lose.mean() * 100:.1f}% ({g.sum()})")
    return o
print("##### c65 PART 1: candles. % of windows in which a side 1.5+ typical moves ahead still LOST (number of cases)")
print("SOL and XRP minute candles go back only as far as our pulls, so read their rows with BTC and ETH beside them."); rows = []
for W, nm in ((240, "4-hour"), (1440, "daily, noon to noon")):
    for a in ("btc", "eth", "sol", "xrp"):
        for y0, l in ((0, "all"), (2025, "2025-26")):
            if a in ("sol", "xrp") and y0: continue
            h = hist(a, W, (120, 90, 60, 30), y0); rows.append({"windows": nm, "coin": a.upper(), "years": l if a in ("btc", "eth") else f"since {pd.Timestamp(K[a]['t0'], unit='s').date()}", "120 min left": h[0], "90": h[1], "60": h[2], "30": h[3]})
print(pd.DataFrame(rows).to_string(index=False))
# trades
def trades(db, wins, assets, cap=50.0, k=1.5, slip=0.0, lim=0.975):
    d = duckdb.connect(P(db), read_only=True); M = d.execute("SELECT * FROM markets WHERE outcome IS NOT NULL ORDER BY t0").df(); M = M[M.win_min.isin(wins) & M.asset.isin(assets)]; F = d.execute("SELECT f.condition_id, f.ts, f.price, f.size, f.label FROM fills f JOIN markets m USING (condition_id) WHERE f.side='BUY' AND f.ts > m.t1 - 7500 ORDER BY 1, 2").df(); d.close(); FG = {c: (g.ts.values, g.price.values, g["size"].values, (g.label == "Up").values) for c, g in F.groupby("condition_id")}; T = []; stat = []
    for m in M.itertuples():
        kk = K[m.asset]; i0 = (int(m.t0) - kk["t0"]) // 60 - 1; q = 0; done = False
        if i0 < 0 or (int(m.t1) - kk["t0"]) // 60 > kk["n"]: continue
        en = kk["ty"][(int(m.t1) - kk["t0"]) // 60 - 1]; agree = np.nan if not (kk["ty"][i0] > 0 and en > 0) else int((en >= kk["ty"][i0]) == bool(m.outcome)); f = FG.get(m.condition_id); offered = 0.0
        for L in range(120, 29, -1):
            t = int(m.t1) - L * 60; j = (t - kk["t0"]) // 60 - 1; mv = np.log(kk["c"][j] / kk["ty"][i0]); z30, z4 = abs(mv) / (kk["s30"][j] * np.sqrt(L)), abs(mv) / (kk["s4"][j] * np.sqrt(L))
            if not (min(z30, z4) >= k): continue
            q += 1
            if f is None or done: continue
            x0, x1 = np.searchsorted(f[0], t + 15), np.searchsorted(f[0], t + 75); w = f[3][x0:x1] == (mv > 0); st = sh = 0.0
            for p, z in zip(f[1][x0:x1][w] + slip, f[2][x0:x1][w]):
                if p <= lim + 1e-9 and st < cap: u = min(p * z, cap - st); st += u; sh += u / p
            if st >= 5: done = True; ny = pd.Timestamp(int(m.t0), unit="s", tz="UTC").tz_convert("America/New_York"); p = st / sh; win = int(m.outcome == (mv > 0)); T.append(dict(coin=m.asset.upper(), day=ny.strftime("%Y-%m-%d"), window=ny.strftime("%H:00"), side="Up" if mv > 0 else "Down", left=L, mv30=round(z30, 2), mv4=round(z4, 2), price=round(p, 4), stake=round(st, 2), win=win, net=sh * win - st - sh * .01 * p * (1 - p)))
        stat.append((m.asset.upper(), m.t0, q > 0, m.volume, agree))
    return pd.DataFrame(T), pd.DataFrame(stat, columns=["coin", "t0", "led", "volume", "agree"])
def show(nm, T, S):
    print(f"\n=== {nm} ==="); r = []
    for c in list(S.coin.unique()) + ["ALL"]:
        s = S if c == "ALL" else S[S.coin == c]; x = T if c == "ALL" or T.empty else T[T.coin == c]
        o = {"coin": c, "windows": len(s), "first": str(pd.Timestamp(int(s.t0.min()), unit="s").date()), "last": str(pd.Timestamp(int(s.t0.max()), unit="s").date()), "median $ traded": round(s.volume.median()), "our settlement matches %": round(s.agree.mean() * 100, 1), "windows with a big enough lead": int(s.led.sum()), "trades": len(x)}
        if len(x): o.update({"lost": int((x.win == 0).sum()), "avg price": round(x.price.mean(), 3), "avg stake": round(x.stake.mean()), "net $": round(x.net.sum(), 1), "net/$ %": round(x.net.sum() / x.stake.sum() * 100, 1)})
        r.append(o)
    print(pd.DataFrame(r).to_string(index=False))
print("\n##### PART 2: real trades, up to $50 a window"); A = {}
for nm, db, w, a in (("4-hour, Solana and XRP", "updown_more.duckdb", [240], ["sol", "xrp"]), ("4-hour, BTC and ETH (the live rule, for comparison)", "updown.duckdb", [240], ["btc", "eth"]), ("daily, noon to noon New York", "updown_more.duckdb", [1440], ["btc", "eth", "sol", "xrp"])): T, S = trades(db, w, a); A[nm] = T; show(nm, T, S)
for nm in ("4-hour, Solana and XRP", "daily, noon to noon New York"):
    print(f"\nevery trade, {nm}:"); print(A[nm].to_string(index=False) if len(A[nm]) else "none")
print("\n4-hour SOL/XRP, sensitivity:"); print(pd.DataFrame([dict(lead=k, price_worse=s, trades=len(x), lost=int((x.win == 0).sum()) if len(x) else 0, avg_price=round(x.price.mean(), 3) if len(x) else None, avg_stake=round(x.stake.mean()) if len(x) else None, net=round(x.net.sum(), 1) if len(x) else 0) for k, s in ((1.25, 0), (1.5, 0), (1.5, .01), (2, 0)) for x in [trades("updown_more.duckdb", [240], ["sol", "xrp"], k=k, slip=s)[0]]]).to_string(index=False))
x, y = A["4-hour, Solana and XRP"], A["4-hour, BTC and ETH (the live rule, for comparison)"]; print(f"\noverlap: {len(set(zip(x.day, x.window, x.side)) & set(zip(y.day, y.window, y.side)))} of the {len(set(zip(x.day, x.window)))} SOL/XRP windows traded were also traded, same side, on BTC or ETH" if len(x) else "")
