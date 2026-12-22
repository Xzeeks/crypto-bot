#!/usr/bin/env bash
# pull_alts.sh — bring the droplet's logged Solana/XRP daily touch-ladder books to the Mac, incrementally (same pattern as pull_books.sh).
#
#   bash deploy/pull_alts.sh        (run from anywhere inside the repo; HOST=nba-droplet by default)
#
# First run (no local research/data/books_alts.sqlite): full consistent snapshot (.backup), gzipped.
# Later runs: only rows newer than the local copy (10-minute overlap), plus the whole small markets table. The droplet logger keeps running.
# Ends with a row-for-row check of the local copy against the droplet up to the last tick the Mac holds.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-nba-droplet}"
REMOTE=/root/crypto-bot/data/books_alts.sqlite
LOCAL=research/data/books_alts.sqlite
mkdir -p research/data

if [ ! -f "$LOCAL" ]; then
  echo "no local copy: pulling a full snapshot"
  ssh "$HOST" "rm -f /tmp/alts_snap.sqlite /tmp/alts_snap.sqlite.gz && sqlite3 $REMOTE \".timeout 30000\" \".backup /tmp/alts_snap.sqlite\" && gzip -9 -f /tmp/alts_snap.sqlite && ls -lh /tmp/alts_snap.sqlite.gz"
  rsync --partial --progress "$HOST:/tmp/alts_snap.sqlite.gz" research/data/
  gunzip -f research/data/alts_snap.sqlite.gz
  mv research/data/alts_snap.sqlite "$LOCAL"
  ssh "$HOST" "rm -f /tmp/alts_snap.sqlite.gz"
else
  T=$(sqlite3 "$LOCAL" "SELECT COALESCE(MAX(ts),0) - 600 FROM books")
  echo "local copy ends at $(date -r $((T + 600)) '+%Y-%m-%d %H:%M' 2>/dev/null || echo $((T + 600))): pulling newer rows"
  ssh "$HOST" "rm -f /tmp/alts_inc.sqlite /tmp/alts_inc.sqlite.gz && sqlite3 $REMOTE" <<SQL
.timeout 30000
ATTACH '/tmp/alts_inc.sqlite' AS inc;
CREATE TABLE inc.books AS SELECT * FROM books WHERE ts > $T;
CREATE TABLE inc.spot AS SELECT * FROM spot WHERE ts > $T;
CREATE TABLE inc.markets AS SELECT * FROM markets;
SQL
  ssh "$HOST" "gzip -9 -f /tmp/alts_inc.sqlite && ls -lh /tmp/alts_inc.sqlite.gz"
  rsync --partial --progress "$HOST:/tmp/alts_inc.sqlite.gz" research/data/
  gunzip -f research/data/alts_inc.sqlite.gz
  sqlite3 "$LOCAL" <<SQL
ATTACH 'research/data/alts_inc.sqlite' AS inc;
BEGIN;
INSERT OR REPLACE INTO books SELECT * FROM inc.books;
INSERT OR REPLACE INTO spot SELECT * FROM inc.spot;
INSERT OR REPLACE INTO markets SELECT * FROM inc.markets;
COMMIT;
SQL
  rm -f research/data/alts_inc.sqlite
  ssh "$HOST" "rm -f /tmp/alts_inc.sqlite.gz"
fi
sqlite3 "$LOCAL" "SELECT family, asset, COUNT(*), COUNT(DISTINCT ts), datetime(MIN(ts),'unixepoch'), datetime(MAX(ts),'unixepoch') FROM books GROUP BY 1,2"
# parity with the droplet up to the last tick held locally
T=$(sqlite3 "$LOCAL" "SELECT MAX(ts) FROM books")
Q="SELECT family, asset, COUNT(*), SUM(ts), SUM(LENGTH(bids_json) + LENGTH(asks_json)) FROM books WHERE ts <= $T GROUP BY 1,2 ORDER BY 1,2;"
L=$(sqlite3 "$LOCAL" "$Q"); R=$(ssh "$HOST" "sqlite3 $REMOTE \"$Q\"")
if [ "$L" = "$R" ]; then echo "OK: the Mac's copy matches the droplet row for row up to $(date -r "$T" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$T")"
else echo "MISMATCH — local:"; echo "$L"; echo "droplet:"; echo "$R"; exit 1; fi
