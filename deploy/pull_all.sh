#!/usr/bin/env bash
# pull_all.sh — keep the Mac's copy of everything the droplet logs up to date, and say so if a logger has stopped.
#
#   bash deploy/pull_all.sh            (run from anywhere inside the repo; HOST=nba-droplet by default)
#
# Runs, in order: pull_books.sh (daily ladders) + check_sync.sh, pull_deribit.sh (option quotes), pull_period.sh (weekly and
# monthly ladders). Each brings only the rows newer than the Mac's copy and each checks the copy against the droplet.
# Then it checks freshness: if the newest row of a database was already more than 15 minutes old when its pull began, that
# logger has stopped. Problems (a pull failed, a copy does not match, a logger is stale) are written to
# research/data/pull_all.status and shown as a macOS notification.
# Safe to run by hand or on a timer (deploy/mac/com.cryptobot.pullall.plist): a lock stops two runs overlapping.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p research/data
LOG=research/data/pull_all.log; STATUS=research/data/pull_all.status; LOCK=research/data/.pull_all.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  AGE=$(( $(date +%s) - $(stat -f %m "$LOCK" 2>/dev/null || stat -c %Y "$LOCK" 2>/dev/null || echo 0) ))
  if [ "$AGE" -lt 10800 ]; then echo "another pull is running (lock is $((AGE / 60)) min old) - not starting"; exit 0; fi
  echo "removing a stale lock ($((AGE / 60)) min old)"; rmdir "$LOCK" 2>/dev/null || true; mkdir "$LOCK" || exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
[ -f "$LOG" ] && [ "$(wc -c < "$LOG")" -gt 2000000 ] && mv "$LOG" "$LOG.1"
PROBLEMS=()
say() { echo "$@" | tee -a "$LOG"; }
say "===== $(date '+%Y-%m-%d %H:%M:%S') pull_all start"

run() {  # run <label> <script>
  local label="$1" script="$2"
  say "--- $label"
  if bash "$script" >> "$LOG" 2>&1; then say "    ok"; else say "    FAILED (see $LOG)"; PROBLEMS+=("$label failed"); fi
}
fresh() {  # fresh <label> <db> <table> <pull start, unix seconds>
  local label="$1" db="$2" table="$3" start="$4" last
  [ -f "$db" ] || { PROBLEMS+=("$label: no local copy"); return; }
  last=$(sqlite3 "$db" "SELECT COALESCE(MAX(ts), 0) FROM $table" 2>/dev/null || echo 0)
  if [ "$last" -le 0 ]; then say "    $label: could not read the local copy"; PROBLEMS+=("$label: local copy unreadable"); return; fi
  local behind=$(( start - last ))
  if [ "$behind" -gt 900 ]; then say "    $label: newest row was $((behind / 60)) min old when the pull began - LOGGER STALE"; PROBLEMS+=("$label logger stale ($((behind / 60)) min)")
  else say "    $label: fresh (newest row $(date -r "$last" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$last"))"; fi
}

T=$(date +%s); run "daily ladder books" deploy/pull_books.sh; run "daily books match the droplet" deploy/check_sync.sh; fresh "daily books" research/data/books.sqlite books "$T"
T=$(date +%s); run "deribit quotes" deploy/pull_deribit.sh; fresh "deribit quotes" research/data/deribit.sqlite options "$T"
T=$(date +%s); run "weekly/monthly books" deploy/pull_period.sh; fresh "weekly/monthly books" research/data/books_period.sqlite books "$T"
T=$(date +%s); run "Solana/XRP daily books" deploy/pull_alts.sh; fresh "Solana/XRP daily books" research/data/books_alts.sqlite books "$T"
T=$(date +%s); run "4-hour up/down books" deploy/pull_updown.sh; fresh "4-hour up/down books" research/data/books_updown.sqlite books "$T"
run "other up/down books" deploy/pull_updown_more.sh          # no freshness check: it only logs the last 150 minutes of a window

SIZES=$(ls -lh research/data/books.sqlite research/data/deribit.sqlite research/data/books_period.sqlite research/data/books_alts.sqlite research/data/books_updown.sqlite research/data/books_updown_more.sqlite 2>/dev/null | awk '{printf "%s %s  ", $5, $9}')
if [ "${#PROBLEMS[@]}" -eq 0 ]; then
  MSG="OK $(date '+%Y-%m-%d %H:%M') - all copies current and matching"
else
  MSG="PROBLEM $(date '+%Y-%m-%d %H:%M') - $(IFS='; '; echo "${PROBLEMS[*]}")"
  osascript -e "display notification \"${MSG//\"/}\" with title \"crypto-bot data pull\" sound name \"Basso\"" >/dev/null 2>&1 || true
fi
say "$MSG"; say "    $SIZES"
{ echo "$MSG"; echo "$SIZES"; } > "$STATUS"
[ "${#PROBLEMS[@]}" -eq 0 ]
