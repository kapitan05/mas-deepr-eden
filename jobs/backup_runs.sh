#!/bin/bash
# LOCAL (Mac): pull irreplaceable Eden outputs off the flaky Lustre home
# (outage 2026-12-20; admins: can recur until the January migration).
# Compressed snapshots (local disk is small): <DEST>/runs-<time>.tar.gz,
# keeps the newest KEEP; a snapshot is kept only if the archive is complete.
#   jobs/backup_runs.sh                   # once
#   EVERY_S=7200 jobs/backup_runs.sh      # loop (e.g. while generation runs)
set -u
DEST=${DEST:-$HOME/eden-backups/mas-deepr-eden}
PATHS=${PATHS:-runs/gen runs/data}       # generated traces + SFT exports + eval sets
EVERY_S=${EVERY_S:-0}
KEEP=${KEEP:-2}
mkdir -p "$DEST"
while true; do
  f=$DEST/runs-$(date +%Y%m%d-%H%M).tar.gz
  # gzip -1 on the login node: light CPU, ~seconds for <1 GB of jsonl.
  if ssh -o BatchMode=yes -o ConnectTimeout=30 eden \
      "cd ~/mas-deepr-eden && tar cf - --exclude='*.lock' $PATHS | gzip -1" > "$f.part" \
      && gzip -t "$f.part"; then
    mv "$f.part" "$f"
    ls -1t "$DEST"/runs-*.tar.gz | tail -n +$((KEEP + 1)) | xargs rm -f
    echo "$(date +%F' '%T) backup ok $f ($(du -h "$f" | cut -f1))"
  else
    rm -f "$f.part"; echo "$(date +%F' '%T) backup FAILED"
    [ "$EVERY_S" -gt 0 ] || exit 1
  fi
  [ "$EVERY_S" -gt 0 ] || exit 0
  sleep "$EVERY_S"
done
