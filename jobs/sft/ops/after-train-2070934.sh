# Sourced by runs/ops/train-in-2070934.sh after training stopped (read only then,
# so it can be edited while training runs). Mid-training eval = mid_eval_main of
# jobs/sft/train_lib.sh: export the newest complete checkpoint (evals/step-N, KEEP,
# + HF model repo) and evaluate everything waiting (that step, an epoch export,
# step-0's probe) on both GPUs. Evals stop 15 min before the limit (resumable: a
# later eval job finishes them); at exit the thesis artifacts go to HF.
EVAL_CMD=${EVAL_CMD:-'set -uo pipefail
  . "$HOME/mas-deepr-eden/jobs/sft/_common.sh"; . "$REPO/jobs/sft/train_lib.sh"
  mid_eval_main; RC=$?; echo "mid_eval_main rc=$RC"; exit $RC'}
# Home copy of the newest complete checkpoint (resume/, ~64 GB) while the evals
# run: the next copy then resumes on any node (restore_from_home), and a wiped
# node /tmp loses nothing. mirror_ckpt is a no-op if that copy already exists.
MIRROR_CMD=${MIRROR_CMD:-'set -uo pipefail
  . "$HOME/mas-deepr-eden/jobs/sft/_common.sh"; . "$REPO/jobs/sft/train_lib.sh"
  c=""; for d in $(ls -d "$NODE_OUT"/checkpoint-* 2>/dev/null | grep -v "\.part$" | sort -Vr); do
    ckpt_complete "$d" && { c=$d; break; }; done
  [ -n "$c" ] || { echo "home copy: no complete checkpoint"; exit 1; }
  mirror_ckpt "$c"; RC=$?; echo "home copy of $(basename "$c") rc=$RC"; exit $RC'}
bash -c "$MIRROR_CMD" &
MIR=$!
bash -c "$EVAL_CMD" &
EV=$!
trap 'kill -USR1 $EV 2>/dev/null' USR1 TERM
( sleep $(( SLURM_JOB_END_TIME - 900 - $(date +%s) )); echo "$(date +%T) stopping evals (USR1)"; kill -USR1 $EV 2>/dev/null ) &
EV_TIMER=$!
wait $EV; ERC=$?
while kill -0 $EV 2>/dev/null; do wait $EV; ERC=$?; done
kill $EV_TIMER 2>/dev/null
echo "$(date +%T) mid-training eval step done rc=$ERC"
while kill -0 $MIR 2>/dev/null && [ "$(date +%s)" -lt $(( SLURM_JOB_END_TIME - 300 )) ]; do sleep 10; done
kill -0 $MIR 2>/dev/null && { echo "$(date +%T) home copy still running at limit-300s: stopped"; kill $MIR; }
wait $MIR 2>/dev/null; echo "$(date +%T) home copy step rc=$?"
