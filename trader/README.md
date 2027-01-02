# Live trader (filter v1, $500 bankroll, $50 cap)

> **Current deployment (17 Dec 2026): automatic size.** `deploy/crypto-trader.service` runs `--auto-size --slots 4 --share 1.0 --cap-max 50`:
> in LIVE mode each trade is a quarter of the wallet (free cash the order sidecar reads + this trader's open trades), at most $50, at least $5
> (so the wallet must hold $20 or more). It is recalculated every minute. The trader stops after ANY losing trade; resume with
> `ssh nba-droplet "touch /root/crypto-bot/RESUME_CRYPTO"`. `--bankroll`, `--compound` and `--halt-loss` are ignored in this mode; dry mode still uses `--cap`.
>
> **Second trades (21 Dec 2026):** the service also runs `--second-trades`: after the day's trade on a rule and asset, one more level of that rule and asset
> may be ordered (the first other level to pass the whole live rule on a later snapshot; nearer or further than the first). Same size, paid from free cash,
> so it can leave a later first trade unfunded (reported as MISSED). `--last-look` (18 Dec) re-checks price and book before every order.
>
> Earlier: **$13 starter book (13 Dec 2026).** `deploy/crypto-trader.service` runs `--bankroll 13 --cap 6 --halt-loss 5`:
> two trades of about $6 at a time (the first two v1 signals; later ones are skipped with an alert), and no new trades once the
> live book is down $5 or more overall. The $500 / $50 / -$150 figures below describe the design size; to return to it, change
> those three numbers in the service file and restart.

> **Distance in typical moves (13 Dec 2026).** `trader/live_rules.json` sets `"min_moves": 2.25`: sell downside and sell upside only take a level
> that is at least 2.25 typical moves away for the time left (one typical move = the past 30 days' daily move x sqrt(hours left / 24)). v1's own
> bands still apply, so a trade only ever moves further away or later in the evening. If Binance was offline at midnight New York, that
> night's last price before the outage is used (27 Dec 2026); an event day with missing minutes still takes no new touch trade. If the 30-day figure
> cannot be worked out at all, the touch rules take no trade. The shadow review tracks the same rule as section 13 and its "v1, live rule" row; `replay_check.py`
> and `sim_check.py` compare the trader with it. Remove the `min_moves` line, commit and redeploy to go back to v1's bands alone.
>
> **Sundays need 2.9 (27 Dec 2026).** `"min_moves_by_day": {"Sun": 2.9}` with `"min_moves_by_day_from": "2026-12-27"`: on a New York Sunday the touch
> rules, first and second trades and the last look alike, need 2.9 typical moves instead of 2.25 (`c70_sunday_and_quiet_evenings.py`, `c71_evening_level_sweep.py`).
> A day's figure can only be stricter than `min_moves`. Section 13 of the shadow review follows it from the same event-day. Remove the two lines, commit and
> redeploy to go back. The looser Friday/Saturday version (1.75 moves) is on paper only: section 17 of the shadow review.
>
> **Carry is off (13 Dec 2026).** `trader/live_rules.json` lists the rules the trader runs: sell downside and sell upside only. Carry has no v1
> trade in the shadow record and a thin seven-year margin (`research/scripts/c37_bull_regime.py`). To turn it back on, add `"carry"` to `rules`
> in that file, commit, and redeploy. The shadow review keeps tracking v1 with carry; its "v1, live rule" row follows this file.

Built 2026-12-11. Nothing here places an order until the two go-live steps at the bottom are done by hand.

## Pieces

| File | What it is |
|---|---|
| `trader/core.py` | The rules: bands, windows, filter v1, touched-level guard, book walk, cap per rule per asset per day. No network, no database. |
| `trader/live_trader.py` | The service. Reads the logger's newest snapshot each minute, asks `core.py` what to buy, writes a ledger, settles from Binance candles, sends Lark alerts. DRY by default. |
| `trader/queue_schema.py` | The order-queue tables, copied unchanged from the NBA bot. |
| `trader/replay_check.py` | Proof the rules match the shadow review: every logged tick through `core.py`, compared trade for trade with `c11` section 7. |
| `trader/sim_check.py` | Runs `live_trader.py` itself over logged history with a simulated clock and a stand-in for the order sidecar. |
| `deploy/crypto-trader.service` | The trader on the droplet (dry until switched). |
| `deploy/crypto-clob-executor.service` | A second copy of the NBA bot's TypeScript order sidecar, serving only the crypto queue. Not enabled until go-live. |

## How an order is placed (live mode)

1. A level passes the rules on a fresh snapshot (under 90 seconds old).
2. The trader writes one row to `clob_orders` in `data/trader.sqlite`: buy the No token (Yes for carry), limit price = the worst book
   level the rule would take (never above 0.975), size cut so that even a full fill at that price costs no more than planned.
3. The sidecar signs and posts it (GTC). After 8 seconds the trader asks for whatever has not filled to be cancelled.
4. The ledger (`positions`) records the real fill and fee. An unfilled order costs nothing and the level is not retried that day.
5. Settlement is from Binance candles (touch rule; noon close for carry). Polymarket's own resolution is what pays.

## Limits, all enforced in `live_trader.py`

- $50 per rule, per asset, per event-day (`--cap`); six buckets, so $300 a day at most.
- Never more at stake than $500 less realised losses (`--bankroll`). Profits are not re-staked.
  Since 14 Dec 2026 the deployed service adds `--compound` (bankroll 18): realised profits are added to the bankroll, so more trades fit at once as the book grows. Trade size (`--cap`) and the halt are unchanged; at most 4 trades can be open at once (2 rules x 2 assets).
- No new trades once realised P&L is at or below -$150 (`--halt-loss`), until someone looks.
- Orders under 5 shares are skipped (Polymarket's minimum).
- No trade on a snapshot older than 90 seconds, on missing Binance candles, or without the sidecar's heartbeat.
- Sell-upside takes no trades on Fed decision days (`trader/fed_days.json`; add each new year's dates when the Fed publishes them).
  This is the live book's one difference from the shadow review's v1; the review shows it as "v1, live rule" in section 10.
- `touch /root/crypto-bot/KILL_CRYPTO` stops new orders in both the trader and the sidecar. `rm` it to resume.

## Things the code cannot do for you

- **The wallet is shared with the NBA bot.** Polymarket does not know about the $500: only this ledger does.
- **Winnings are shares until claimed.** Claim resolved positions on polymarket.com every few days or the cash runs down.
- **The NBA bot's reconcile only looks at tokens the NBA bot traded,** so crypto positions should not raise its orphan alert. Watch the first days.
- **Fees:** dry mode assumes 0.01; live fees come from the fills. Compare them after the first live trades.

## Checks to run on the Mac after any change to the rules

    .venv/bin/python trader/replay_check.py research/data/books.sqlite          # after a check-in (needs a current c11_trades.pkl)
    .venv/bin/python trader/sim_check.py research/data/books.sqlite --start 2026-12-02 --days 8 --live-from 2026-12-05

## Deploy in DRY mode (safe: no order can be placed)

    ssh nba-droplet "cd /root/crypto-bot && git pull -q && cp deploy/crypto-trader.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable -q --now crypto-trader && sleep 10 && systemctl is-active crypto-trader && journalctl -u crypto-trader -n 6 --no-pager"

Lark alerts (optional, do once): put the same JSON the trend-signals bot uses at `/root/.config/crypto_trader/lark.json` on the droplet, then

    ssh nba-droplet "cd /root/crypto-bot && .venv/bin/python trader/live_trader.py --db data/trader.sqlite --test-alert"

Status at any time:

    ssh nba-droplet "cd /root/crypto-bot && .venv/bin/python trader/live_trader.py --db data/trader.sqlite --status"

## Go-live checklist (each step is yours to do)

1. The dry trader has run for some days and its dry trades match the shadow review at check-in.
2. The wallet holds the cash you mean to use, and resolved NBA positions are claimed.
3. Start the crypto order sidecar and confirm it is healthy:

       ssh nba-droplet "cp /root/crypto-bot/deploy/crypto-clob-executor.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable -q --now crypto-clob-executor && sleep 10 && systemctl is-active crypto-clob-executor && journalctl -u crypto-clob-executor -n 8 --no-pager"

4. Switch the trader to live:

       ssh nba-droplet "echo live > /root/crypto-bot/data/trader_mode"

5. Watch the first order end to end (Lark alert, `--status`, and the position on polymarket.com).

Back to dry: `ssh nba-droplet "rm /root/crypto-bot/data/trader_mode"`. Stop everything now: `ssh nba-droplet "touch /root/crypto-bot/KILL_CRYPTO"`.

## 4-hour Up or Down trader (added 2026-12-26; PRICE RULE from 2026-12-31)
`trader/updown_trader.py`, service `crypto-updown-trader`. `--rule price` runs c78's rule P (buy the leader at 1 - 2 x its estimated risk or less; seven months of history in c81 and c83);
`--rule lead` runs the first rule, c62. To go back: put `--rule lead` in `deploy/crypto-updown-trader.service` and redeploy. With its own mode file, stake and halt; `live_trader.py` is not involved.
- live: `echo live > /root/crypto-bot/data/trader_mode_updown`; dry: remove that file; the price rule stops $60 below its high point, all coins together (`--stop-drop`; $40 until SOL and XRP were added, c82, c89), the first rule after any loss; resume: `touch /root/crypto-bot/RESUME_UPDOWN`; `KILL_CRYPTO` stops both traders.
- coins: `--coins` in the service file. SOL and XRP since January 2027 (c89), from `books_updown_more.sqlite`; to take them out again: `--coins btc,eth --stop-drop 40`. Checks: `trader/updown_alts_check.py`.
- $ a trade: `--size` in `deploy/crypto-updown-trader.service` (10 to start).
- positions: table `ud_positions` in `data/trader.sqlite`; offline checks: `trader/updown_sim_check.py --price` (price rule) and without `--price` (first rule).
- it shares the wallet: its open trades lower the free cash that `live_trader.py` sizes from.
