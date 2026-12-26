# Sourced by runs/ops/train-in-2070934.sh after training stopped (read only then,
# so it can be edited while training runs). Mid-training eval = mid_eval_main of
# jobs/sft/train_lib.sh: export the newest complete checkpoint (evals/step-N, KEEP,
# + HF model repo) and evaluate everything waiting (that step, an epoch export,
# step-0's probe) on both GPUs. Evals stop 15 min before the limit (resumable: a
# later eval job finishes them); at exit the thesis artifacts go to HF.
EVAL_CMD=${EVAL_CMD:-'set -uo pipefail
  . "$HOME/mas-deepr-eden/jobs/sft/_common.sh"; . "$REPO/jobs/sft/train_lib.sh"
  mid_eval_main; RC=$?; echo "mid_eval_main rc=$RC"; exit $RC'}
bash -c "$EVAL_CMD" &
EV=$!
trap 'kill -USR1 $EV 2>/dev/null' USR1 TERM
( sleep $(( SLURM_JOB_END_TIME - 900 - $(date +%s) )); echo "$(date +%T) stopping evals (USR1)"; kill -USR1 $EV 2>/dev/null ) &
EV_TIMER=$!
wait $EV; ERC=$?
while kill -0 $EV 2>/dev/null; do wait $EV; ERC=$?; done
kill $EV_TIMER 2>/dev/null
echo "$(date +%T) mid-training eval step done rc=$ERC"
