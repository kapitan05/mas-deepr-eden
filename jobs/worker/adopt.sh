#!/bin/bash
# Turn PENDING jobs into board workers without resubmitting them (keeps their
# queue age). Works for any job whose script sources jobs/sft/_common.sh first
# (train_sft.sbatch, eval_all.sbatch, generate.sbatch, ...): _common.sh sources
# runs/overrides/<job>.env at job start, and the file written here execs the
# worker bootstrap (jobs/worker/worker.sbatch) instead of the old script.
# The worker starts with a CLEAN env: only the variables a normal worker job
# has (Slurm/GPU/session ones), so the old job's settings (RUN=qwen3-4b,
# CODE_REV, the paths _common.sh exported) can't leak into board tasks.
# Shape follows the job's resources (2 GPUs -> W2, 1 GPU -> W1), as for any worker.
#   jobs/worker/adopt.sh JOBID [NEW_NAME]     (login node; NEW_NAME e.g. wk-w2-5)
#   undo: rm runs/overrides/JOBID.env         (before the job starts)
#   jobs/worker/adopt.sh --print              (the override text only; tests)
# The override must act ONCE, in the job's own batch script: board tasks
# source _common.sh too (same SLURM_JOB_ID), and without the guard each task
# re-entered a worker instead of running (2075930, 2026-12-27: 3 GPU-h lost).
set -euo pipefail
export PATH=/usr/local/slurm/current/bin:$PATH
REPO=${REPO:-$HOME/mas-deepr-eden}
override_body() {
cat <<'EOF'
# Written by jobs/worker/adopt.sh: this queued job runs as a board worker.
# Only the job's own batch script adopts. Board tasks (TASK_ID set) and the adopted
# worker (WK_ADOPTED=1) source _common.sh too: without this they re-enter a worker.
if [ -n "${TASK_ID:-}" ] || [ -n "${WK_ADOPTED:-}" ]; then return 0; fi
_kv=()
for _v in $(compgen -e); do
  case $_v in
    SLURM*|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL|ROCR_VISIBLE_DEVICES|ZE_AFFINITY_MASK|\
    ENVIRONMENT|HOSTNAME|TMPDIR|HOME|USER|LOGNAME|SHELL|LANG|LC_*|XDG_*|PWD|\
    OMPI_*|PRTE_*|HYDRA_*|I_MPI_*|DBUS_*|SSH_*) _kv+=("$_v=${!_v}") ;;
  esac
done
echo "$(date '+%F %T') adopted: job ${SLURM_JOB_ID:-?} runs as a board worker (clean env: ${#_kv[@]} vars)"
cd "$HOME"
exec env -i "${_kv[@]}" WK_ADOPTED=1 \
  PATH=/usr/local/slurm/current/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash "$HOME/mas-deepr-eden/jobs/worker/worker.sbatch"
EOF
}
if [ "${1:-}" = --print ]; then override_body; exit 0; fi
j=${1:?usage: adopt.sh JOBID [NEW_NAME] | --print}
st=$(squeue -h -j "$j" -o %T 2>/dev/null || true)
[ "$st" = PENDING ] || { echo "adopt: job $j is not PENDING (${st:-gone})" >&2; exit 2; }
first=$(scontrol write batch_script "$j" - 2>/dev/null | grep -m1 -E '^[[:space:]]*(\.|source)[[:space:]]' || true)
case "$first" in
  *jobs/sft/_common.sh*) ;;
  *) echo "adopt: job $j does not source jobs/sft/_common.sh first (${first:-no source line}): not adoptable" >&2; exit 2 ;;
esac
grep -q 'runs/overrides/\$SLURM_JOB_ID.env' "$REPO/jobs/sft/_common.sh" \
  || { echo "adopt: $REPO/jobs/sft/_common.sh has no override hook" >&2; exit 2; }
mkdir -p "$REPO/runs/overrides"
f=$REPO/runs/overrides/$j.env
[ -e "$f" ] && cp "$f" "$f.bak.$(date +%s)"
override_body > "$f.tmp"
bash -n "$f.tmp"
mv "$f.tmp" "$f"
if [ -n "${2:-}" ]; then scontrol update JobId="$j" JobName="$2"; fi
echo "adopt: job $j -> board worker ($f)${2:+, renamed $2}"
