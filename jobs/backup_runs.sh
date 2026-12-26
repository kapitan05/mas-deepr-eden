#!/bin/bash
# LOCAL (Mac): pull irreplaceable Eden outputs off the flaky Lustre home
# (outage 2026-12-20; admins: can recur until the January migration).
# Compressed snapshots (local disk is small): <DEST>/runs-<time>.tar.gz,
# keeps the newest KEEP; a snapshot is kept only if the archive is complete.
#   jobs/backup_runs.sh                   # once
#   EVERY_S=7200 jobs/backup_runs.sh      # loop (e.g. while generation runs)
#   JOB=<slurm id> EVERY_S=1800 jobs/backup_runs.sh
#       pull a RUNNING job's node-local outputs (/tmp/$USER-<id>/out) straight
#       from the compute node via `srun --jobid --overlap` (no Lustre at all;
#       direct ssh to compute nodes is refused).
set -u
DEST=${DEST:-$HOME/eden-backups/mas-deepr-eden}
PATHS=${PATHS:-runs/gen runs/data runs/sft logs}  # traces, SFT data, training/eval outputs, job logs
EVERY_S=${EVERY_S:-0}
KEEP=${KEEP:-2}
mkdir -p "$DEST"
while true; do
  if [ -n "${JOB:-}" ]; then
    ssh -o BatchMode=yes eden "squeue -h -t R -j $JOB" 2>/dev/null | grep -q . \
      || { echo "$(date +%F' '%T) job $JOB not running: stop"; exit 0; }
    f=$DEST/job$JOB-$(date +%Y%m%d-%H%M).tar.gz
    CMD="srun --jobid $JOB --overlap -n1 bash -c 'tar cf - -C /tmp/\$USER-$JOB out | gzip -1'"
  else
    f=$DEST/runs-$(date +%Y%m%d-%H%M).tar.gz
    # gzip -1 on the login node: light CPU, ~seconds for <1 GB of jsonl.
    # weights/checkpoints stay on Eden + HF model repos (8 GB each)
    CMD="cd ~/mas-deepr-eden && tar cf - --exclude='*.lock' --exclude='*.safetensors' --exclude='*.pt' --exclude='runs/sft/*/resume' $PATHS | gzip -1"
  fi
  if ssh -o BatchMode=yes -o ConnectTimeout=30 eden "$CMD" > "$f.part" && gzip -t "$f.part"; then
    mv "$f.part" "$f"
    ls -1t "$DEST"/"$(basename "$f" | cut -d- -f1)"-*.tar.gz | tail -n +$((KEEP + 1)) | xargs rm -f
    echo "$(date +%F' '%T) backup ok $f ($(du -h "$f" | cut -f1))"
  else
    rm -f "$f.part"; echo "$(date +%F' '%T) backup FAILED"
    [ "$EVERY_S" -gt 0 ] || exit 1
  fi
  [ "$EVERY_S" -gt 0 ] || exit 0
  sleep "$EVERY_S"
done
