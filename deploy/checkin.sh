#!/bin/bash
# checkin.sh - the shadow check-in in one quiet command: refresh trades and candles, audit, review, expected value, options check.
#   bash deploy/checkin.sh
# Prints one progress line; everything the scripts print goes to research/data/checkin.log (pull steps) or their usual output files.
# Books are not pulled here - the 6-hourly pull_all.sh timer keeps them current (run it by hand first if pull_all.status is old).
cd "$(dirname "$0")/.." || exit 1
P=.venv/bin/python; D=research/data; S=research/scripts; LOG=$D/checkin.log
echo "===== $(date '+%Y-%m-%d %H:%M:%S') checkin start" > "$LOG"
LABELS=(); CMDS=(); OUTS=()
add() { LABELS+=("$1"); OUTS+=("$2"); CMDS+=("$3"); }
add "ETH close-ladder trades"  "" "$P $S/c1_eth_above_pull.py --asset ethereum --days 30 --out $D/eth_above.duckdb"
add "BTC close-ladder trades"  "" "$P $S/c1_eth_above_pull.py --asset bitcoin --days 30 --out $D/btc_above.duckdb"
add "ETH touch-ladder trades"  "" "$P $S/c7_hit_pull.py --asset ethereum --days 30 --out $D/eth_hit.duckdb"
add "BTC touch-ladder trades"  "" "$P $S/c7_hit_pull.py --asset bitcoin --days 30 --out $D/btc_hit.duckdb"
add "BTC option trades"        "" "$P $S/c21_deribit_backfill.py --asset BTC"
add "ETH option trades"        "" "$P $S/c21_deribit_backfill.py --asset ETH"
add "ETH audit"                "$D/c10_eth.txt" "$P $S/c10_logger_audit.py $D/books.sqlite --asset ethereum --hit $D/eth_hit.duckdb --above $D/eth_above.duckdb"
add "BTC audit"                "$D/c10_btc.txt" "$P $S/c10_logger_audit.py $D/books.sqlite --asset bitcoin --hit $D/btc_hit.duckdb --above $D/btc_above.duckdb"
add "shadow review"            "$D/c11_review.txt" "$P $S/c11_shadow_review.py $D/books.sqlite"
add "expected value"           "$D/c17_ev.txt" "$P $S/c17_expected_value.py"
add "options check"            "$D/c23_options_shadow.txt" "$P $S/c23_options_shadow.py $D/books.sqlite"
add "copy tracker (paper)"     "$D/c46_copy_tracker.txt" "$P $S/c46_copy_tracker.py"
for PAIR in SOLUSDT:sol XRPUSDT:xrp BTCUSDT:btc ETHUSDT:eth; do add "${PAIR%%:*} hourly prices" "" "$P $S/c48_hourly_klines.py --symbol ${PAIR%%:*} --out $D/${PAIR##*:}_hourly.duckdb"; done
add "monthly ladders (paper)"  "$D/c49_period_paper.txt" "$P $S/c49_period_paper.py"
add "4-hour up/down trades"   "" "$P $S/c59_updown_pull.py --days 12 --windows 240"
add "4-hour up/down (paper)"   "$D/c62_updown_paper.txt" "$P $S/c62_updown_paper.py"
add "4-hour, two more ideas (paper)" "$D/c78_updown_two_paper.txt" "$P $S/c78_updown_two_paper.py"
add "SOL minute prices"       "" "$P $S/c7_hit_pull.py --asset solana --days 5 --skip-fills --out $D/sol_hit.duckdb"
add "XRP minute prices"       "" "$P $S/c7_hit_pull.py --asset xrp --days 5 --skip-fills --out $D/xrp_hit.duckdb"
add "SOL/XRP 4-hour trades"   "" "$P $S/c59_updown_pull.py --days 12 --windows 240 --assets sol,xrp --out updown_more.duckdb"
add "daily up/down trades"    "" "$P $S/c59_updown_pull.py --days 12 --windows 1440 --assets btc,eth,sol,xrp --out updown_more.duckdb"
add "other up/down (paper)"   "$D/c66_updown_more_paper.txt" "$P $S/c66_updown_more_paper.py"
add "price rule, other markets (paper)" "$D/c87_price_rule_sol_xrp.txt" "$P $S/c87_price_rule_sol_xrp.py"
add "live against its rule"    "$D/c54_live_vs_shadow.txt" "$P $S/c54_live_vs_shadow.py"
N=${#CMDS[@]}; T0=$(date +%s)
for ((i = 0; i < N; i++)); do
  printf "\r\033[K[%3d%%] step %d of %d: %s" $(( i * 100 / N )) $(( i + 1 )) "$N" "${LABELS[$i]}"
  echo "----- $(date '+%H:%M:%S') ${LABELS[$i]}" >> "$LOG"
  if [ -n "${OUTS[$i]}" ]; then ${CMDS[$i]} > "${OUTS[$i]}" 2>> "$LOG"; else ${CMDS[$i]} >> "$LOG" 2>&1; fi
  if [ $? -ne 0 ]; then printf "\r\033[KSTOPPED at step %d of %d (%s). Last lines of %s:\n" $(( i + 1 )) "$N" "${LABELS[$i]}" "$LOG"; tail -5 "$LOG"; exit 1; fi
done
printf "\r\033[K[100%%] ALL DONE in %d min - outputs in %s\n" $(( ($(date +%s) - T0 + 30) / 60 )) "$D"
