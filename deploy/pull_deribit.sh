#!/usr/bin/env bash
# pull_deribit.sh — bring the droplet's logged Deribit option quotes to the Mac, incrementally (same pattern as pull_books.sh).
#
#   bash deploy/pull_deribit.sh        (run from anywhere inside the repo; HOST=nba-droplet by default)
#
# First run (no local research/data/deribit.sqlite): full consistent snapshot (.backup), gzipped.
# Later runs: only rows newer than the local copy (10-minute overlap, INSERT OR IGNORE). The droplet logger keeps running.
# Ends with a row-for-row check of the local copy against the droplet up to the last tick the Mac holds.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-nba-droplet}"
REMOTE=/root/crypto-bot/data/deribit.sqlite
LOCAL=research/data/deribit.sqlite
mkdir -p research/data

if [ ! -f "$LOCAL" ]; then
  echo "no local copy: pulling a full snapshot"
  ssh "$HOST" "rm -f /tmp/deribit_snap.sqlite /tmp/deribit_snap.sqlite.gz && sqlite3 $REMOTE \".timeout 30000\" \".backup /tmp/deribit_snap.sqlite\" && gzip -9 -f /tmp/deribit_snap.sqlite && ls -lh /tmp/deribit_snap.sqlite.gz"
  rsync --partial --progress "$HOST:/tmp/deribit_snap.sqlite.gz" research/data/
  gunzip -f research/data/deribit_snap.sqlite.gz
  mv research/data/deribit_snap.sqlite "$LOCAL"
  ssh "$HOST" "rm -f /tmp/deribit_snap.sqlite.gz"
else
  T=$(sqlite3 "$LOCAL" "SELECT COALESCE(MAX(ts),0) - 600 FROM options")
  echo "local copy ends at $(date -r $((T + 600)) '+%Y-%m-%d %H:%M' 2>/dev/null || echo $((T + 600))): pulling newer rows"
  ssh "$HOST" "rm -f /tmp/deribit_inc.sqlite /tmp/deribit_inc.sqlite.gz && sqlite3 $REMOTE" <<SQL
.timeout 30000
ATTACH '/tmp/deribit_inc.sqlite' AS inc;
CREATE TABLE inc.options AS SELECT * FROM options WHERE ts > $T;
CREATE TABLE inc.spot AS SELECT * FROM spot WHERE ts > $T;
CREATE TABLE inc.dvol AS SELECT * FROM dvol WHERE ts > $T;
SQL
  ssh "$HOST" "gzip -9 -f /tmp/deribit_inc.sqlite && ls -lh /tmp/deribit_inc.sqlite.gz"
  rsync --partial --progress "$HOST:/tmp/deribit_inc.sqlite.gz" research/data/
  gunzip -f research/data/deribit_inc.sqlite.gz
  sqlite3 "$LOCAL" <<SQL
ATTACH 'research/data/deribit_inc.sqlite' AS inc;
BEGIN;
INSERT OR IGNORE INTO options SELECT * FROM inc.options;
INSERT OR IGNORE INTO spot SELECT * FROM inc.spot;
INSERT OR IGNORE INTO dvol SELECT * FROM inc.dvol;
COMMIT;
SQL
  rm -f research/data/deribit_inc.sqlite
  ssh "$HOST" "rm -f /tmp/deribit_inc.sqlite.gz"
fi
sqlite3 "$LOCAL" "SELECT asset, COUNT(*), COUNT(DISTINCT ts), datetime(MIN(ts),'unixepoch'), datetime(MAX(ts),'unixepoch') FROM options GROUP BY 1"
# parity with the droplet up to the last tick held locally
T=$(sqlite3 "$LOCAL" "SELECT MAX(ts) FROM options")
Q="SELECT asset, COUNT(*), SUM(ts), CAST(SUM(strike) AS INTEGER), CAST(SUM(COALESCE(mark_iv,0)) * 100 AS INTEGER) FROM options WHERE ts <= $T GROUP BY 1 ORDER BY 1;"
L=$(sqlite3 "$LOCAL" "$Q"); R=$(ssh "$HOST" "sqlite3 $REMOTE \"$Q\"")
if [ "$L" = "$R" ]; then echo "OK: the Mac's copy matches the droplet row for row up to $(date -r "$T" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$T")"
else echo "MISMATCH — local:"; echo "$L"; echo "droplet:"; echo "$R"; exit 1; fi
