#!/bin/bash
# learner_stop_75: torchrun's rc 1 for ranks that exited 75 after a requested stop
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
check() { local name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fails=$((fails + 1)); fi; }
REPO=$T SRC=$R GRPO_RUN=x NODE_OUT=$T/n . "$R/jobs/grpo/grpo_lib.sh"
report() {  # report CODE... -> torchrun failure block
  echo "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: "
  local r=0 c; for c in "$@"; do printf '  rank      : %s (local_rank: %s)\n  exitcode  : %s (pid: 12%s)\n' $r $r "$c" $r; r=$((r + 1)); done
}
{ echo "GRPO stopped on request at step 69"; report 75 75; } > "$T/a.log"
check "stop + all 75 -> 75" learner_stop_75 "$T/a.log"
{ echo "GRPO stopped on request at step 69"; report 75 1; } > "$T/b.log"
declare -f learner_stop_75 > "$T/f.sh"
check "stop + one rank 1 -> not 75 (direct)" bash -c ". $T/f.sh; ! learner_stop_75 $T/b.log"
{ report 75 75; } > "$T/c.log"
check "no stop line -> not 75" bash -c ". $T/f.sh; ! learner_stop_75 $T/c.log"
{ echo "GRPO stopped on request at step 69"; report -15 75; } > "$T/g.log"
check "stop + 75 and SIGTERM -15 (real 12-31 pattern) -> 75" bash -c ". $T/f.sh; learner_stop_75 $T/g.log"
{ echo "GRPO stopped on request at step 69"; report -15 -15; } > "$T/h.log"
check "stop + only -15 -> not 75" bash -c ". $T/f.sh; ! learner_stop_75 $T/h.log"
{ echo "GRPO stopped on request at step 69"; report -9 75; } > "$T/d.log"
check "killed rank (-9) -> not 75" bash -c ". $T/f.sh; ! learner_stop_75 $T/d.log"
{ echo "GRPO stopped on request at step 69"; } > "$T/e.log"
check "stop line, no report -> not 75" bash -c ". $T/f.sh; ! learner_stop_75 $T/e.log"
check "missing log -> not 75" bash -c ". $T/f.sh; ! learner_stop_75 $T/none.log"
[ "$fails" -eq 0 ] && echo "ALL OK" || { echo "$fails FAILED"; exit 1; }
