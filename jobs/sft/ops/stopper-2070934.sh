#!/bin/bash
# Runs as a step of gen job 2070934 on its node. When the FILTERED export starts,
# SIGSTOP the batch script: the export (its child) still finishes, but the script
# cannot exit, so the allocation (2 GPUs, until 02:51) stays usable for training.
# Undo any time: kill -CONT $M (the script then finishes and exits normally).
M=${1:?main script pid}
PAT="export_llamafactory --records /tmp/mrazantsau-2070934/out/filtered.jsonl"
echo "$(date +%T) watching main $M for: $PAT"
while kill -0 "$M" 2>/dev/null; do
  if ps -o args= --ppid "$M" | grep -qF "$PAT"; then
    kill -STOP "$M"
    echo "$(date +%T) filtered export started -> main script $M STOPPED"
    ps -o pid,stat,etime,args --ppid "$M" | cut -c1-160
    grep State /proc/"$M"/status
    exit 0
  fi
  sleep 1
done
echo "$(date +%T) main script exited before the filtered export (filter failed?)"
