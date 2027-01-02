#!/bin/bash
# grpo_mirror_state status.json rule: after a resume from an older checkpoint the
# node step is below home's stale step; a newer "updated" must still be mirrored
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0
check() { local name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fails=$((fails + 1)); fi; }
HOME_OUT=$T/home; NODE_OUT=$T/node; REPO=$T; SRC=$R; GRPO_RUN=x
. "$R/jobs/grpo/grpo_lib.sh"
export HOME_OUT NODE_OUT
mkdir -p "$HOME_OUT" "$NODE_OUT"
st() { printf '{"step": %s, "max_steps": 500, "updated": %s}\n' "$2" "$3" > "$1"; }
home_step() { python3 -c "import json;print(json.load(open('$HOME_OUT/status.json'))['step'])"; }
run() { grpo_mirror_state --quiet >/dev/null 2>&1; }

st "$HOME_OUT/status.json" 29 1000; st "$NODE_OUT/status.json" 22 2000; run
check "resumed run (node step 22 < home 29, newer) -> mirrored" test "$(home_step)" = 22
st "$HOME_OUT/status.json" 29 1000; st "$NODE_OUT/status.json" 5 500; run
check "stale node (older, lower step) -> home kept" test "$(home_step)" = 29
st "$HOME_OUT/status.json" 29 1000; st "$NODE_OUT/status.json" 30 900; run
check "node higher step (older clock) -> mirrored (old rule)" test "$(home_step)" = 30
st "$HOME_OUT/status.json" 29 1000; echo '{"step": 22}' > "$NODE_OUT/status.json"; run
check "node without updated, lower step -> home kept" test "$(home_step)" = 29
check "_grpo_status_updated missing file -> 0" test "$(_grpo_status_updated "$T/none.json")" = 0
[ "$fails" -eq 0 ] && echo "ALL OK" || { echo "$fails FAILED"; exit 1; }
