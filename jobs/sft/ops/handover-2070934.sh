#!/bin/bash
# Runs on the login node (nohup), so the handover happens without a session:
# gen job 2070934's filtered export -> 4B training in the same allocation.
#  1. wait for the stopper (gen script SIGSTOPped at its filtered export)
#  2. wait for that export to finish
#  3. copy the filter outputs node -> home (the mirror loop is gone)
#  4. data_ready: filter output complete on home (rc 0 or 10 = needs export;
#     10 expected: the near-duplicate exclusion is new -> training re-exports)
#  5. stop the filter's judge, check both GPUs are free
#  6. start training (runs/ops/train-in-2070934.sh)
#  7. data reports: filter report now; contamination check on the final
#     training set once training's export is done; then artifacts backup
# Anything unexpected before step 6: stop and log; nothing is launched.
set -uo pipefail
J=2070934; R=$HOME/mas-deepr-eden; NL=/tmp/mrazantsau-$J; OUT=$NL/out
PY=$NL/venv/bin/python
EXCL="$R/runs/data/eval/indomain.jsonl $R/runs/data/eval/train_exclude_neardup.jsonl"
log() { echo "$(date '+%F %T') $*"; }
on_node() {  # on_node CMD [timeout_s] [mem]: a step in the allocation (CPU only)
  timeout "${2:-120}" srun --jobid=$J --overlap -n1 -c1 --mem="${3:-2G}" bash -c "$1"
}
die() { log "STOP: $*"; exit 1; }

log "waiting for the stopper"
gone=0
until grep -q STOPPED "$R/logs/stopper-$J.out" 2>/dev/null; do
  grep -q "exited before" "$R/logs/stopper-$J.out" 2>/dev/null && die "gen script exited before its export"
  # job gone = squeue answers (rc 0) without it, 3 times in a row
  if st=$(squeue -h -j $J -o %T 2>/dev/null) && [ -z "$st" ]; then gone=$((gone + 1)); else gone=0; fi
  [ $gone -ge 3 ] && die "job $J gone"
  sleep 30
done
T0=$(date +%s); log "stopper fired"

log "waiting for the filtered export"
# [e]: the pattern must not match this pgrep's own shell; srun failures retry
while :; do
  r=$(on_node "pgrep -u $USER -f '[e]xport_llamafactory --records $OUT/filtered.jsonl' >/dev/null; echo rc=\$?")
  [ "$r" = rc=1 ] && break
  sleep 30
done
S=$R/runs/data/sft/dataset_stats.json
[ -f "$S" ] && [ "$(stat -c %Y "$S")" -ge $((T0 - 60)) ] || die "no fresh $S (export failed?)"
log "export done: $(python3 -c "import json;d=json.load(open('$S'));print({k: v.get('export', {}).get('kept') for k, v in d.items() if isinstance(v, dict) and 'export' in v})")"

log "copying filter outputs to home"
on_node "set -e; cd $OUT; rsync -a filtered.jsonl filtered.stats.json filtered.verdicts.jsonl filtered.cache.jsonl $R/runs/gen/v2/; rsync -a telemetry/ $R/runs/gen/v2/telemetry/; rsync -a $NL/logs/ $R/logs/" 1200 \
  || die "copy failed"

on_node "python3 $R/src/mas_deepr_eden/sft/data_ready.py --prompts $R/runs/data/prompts_v2.jsonl --gen-dir $R/runs/gen/v2 --filtered $R/runs/gen/v2/filtered.jsonl --data-dir $R/runs/data/sft --exclude $EXCL" 600 4G \
  > "$R/logs/handover-data-ready.json"; RC=$?
log "data_ready rc=$RC $(cat "$R/logs/handover-data-ready.json")"
case $RC in 0|10) ;; *) die "filter output on home not usable (rc $RC)";; esac

log "stopping the judge"
on_node "pkill -TERM -u $USER -f '[v]llm serve'; for i in \$(seq 24); do pgrep -u $USER -f '[v]llm serve' >/dev/null || break; sleep 5; done; pkill -KILL -u $USER -f '[v]llm serve'; true" 200
for i in $(seq 12); do
  USED=$(timeout 60 srun --jobid=$J --overlap -n1 -c1 --mem=1G --gres=gpu:rtx6000:2 \
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')
  log "GPU memory used (MiB): $USED"
  ok=1; for u in $USED; do [ "$u" -lt 2000 ] || ok=0; done
  [ "$ok" = 1 ] && [ -n "$USED" ] && break; sleep 10
done
[ "$ok" = 1 ] || die "GPUs still busy"

log "starting training"
nohup srun --jobid=$J --overlap -n1 --gres=gpu:rtx6000:2 -c 30 --mem=180G -J train \
  bash "$R/runs/ops/train-in-$J.sh" > "$R/logs/sft-train-20709342.out" 2>&1 < /dev/null &
log "training step launched (log logs/sft-train-20709342.out)"

log "filter report"
on_node "PYTHONPATH=$R/src $PY -m mas_deepr_eden.sft.data_report filter --verdicts $R/runs/gen/v2/filtered.verdicts.jsonl --stats $R/runs/gen/v2/filtered.stats.json --prompts $R/runs/data/prompts_v2.jsonl --records-dir $R/runs/gen/v2 --out-dir $R/runs/gen/v2/report" 2400 12G \
  && log "filter report -> runs/gen/v2/report" || log "filter report FAILED"

log "waiting for training's re-export (near-duplicate exclusion)"
for i in $(seq 120); do
  grep -q train_exclude_neardup "$S" 2>/dev/null && break; sleep 30
done
if grep -q train_exclude_neardup "$S" 2>/dev/null; then
  on_node "PYTHONPATH=$R/src $PY -m mas_deepr_eden.sft.data_report leakage --prompts $R/runs/data/prompts_v2.jsonl --train-records $R/runs/data/sft/mas_deepr_sft.records.jsonl --eval indomain=$R/runs/data/eval/indomain.jsonl --eval frames100=$R/runs/data/eval/frames.jsonl --eval research_qa100=$R/runs/data/eval/research_qa.jsonl --eval frames_full=$R/runs/data/benchmarks/frames_full.jsonl --eval research_qa_full=$R/runs/data/benchmarks/research_qa_full.jsonl --out-dir $R/runs/data/sft/report" 1200 8G \
    && log "contamination check -> runs/data/sft/report" || log "contamination check FAILED"
else
  log "no re-export within 60 min: contamination check skipped"
fi
on_node "PY=$PY SRC=$R bash $R/jobs/sft/backup_artifacts.sh" 1800 4G > "$R/logs/backup-artifacts-$J-2.out" 2>&1
log "artifacts backup rc=$? ($(grep -c 'backup ok' "$R/logs/backup-artifacts-$J-2.out") ok)"
log "handover done"
