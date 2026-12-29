#!/bin/bash
# Exercises jobs/sft/eval_lib.sh end to end with stubs: vLLM (tiny HTTP
# server), python modules (preflight / generate / eval_ckpt), MCP. Needs
# bash >= 4.3 + python3; no GPU, no network. Run: bash tests/jobs/eval_lib_harness.sh
set -uo pipefail
unset HF_TOKEN HF_BACKUP_REPO   # never push to the real HF repo from a test
SRC=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/eval-harness.XXXXXX")
export SLURM_JOB_ID=harness$$ USER=${USER:-t}
trap 'rm -rf "$T" "/tmp/$USER-$SLURM_JOB_ID"' EXIT
FAILS=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local msg=$1; shift; if "$@"; then ok "$msg"; else bad "$msg"; fi; }

# -- stubs ----------------------------------------------------------------------
STUB=$T/stub; export STUB_LOG=$T/stublog; mkdir -p "$STUB" "$STUB_LOG" "$T/.local/bin"
cat > "$STUB/server.py" <<'EOF'
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self): self._send({})
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send({"choices": [{"message": {"content": "OK"}}]})
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
EOF
cat > "$T/.local/bin/uv" <<'EOF'
#!/bin/bash
args=("$@"); port=""; model=""
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[$i]}" = serve ] && model=${args[$((i + 1))]}
  [ "${args[$i]}" = --port ] && port=${args[$((i + 1))]}
done
echo "$model gpu=$CUDA_VISIBLE_DEVICES hf=${HF_HOME:-}" >> "$STUB_LOG/served.txt"
case "$model" in *"${STUB_VLLM_FAIL:-@none@}"*) echo "engine boom"; exit 1 ;; esac
exec python3 "$(dirname "$0")/../../stub/server.py" "$port"
EOF
cat > "$STUB/fakepy" <<'EOF'
#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
argv = sys.argv[1:]
assert argv[0] == "-m"
module, rest = argv[1].rsplit(".", 1)[-1], argv[2:]
log = Path(os.environ["STUB_LOG"])
with (log / "calls.txt").open("a") as f:
    f.write(f"{module} {' '.join(rest)}\n")
def opt(name):
    return rest[rest.index(name) + 1] if name in rest else None
def sets():
    return dict(rest[i + 1].split("=", 1) for i, a in enumerate(rest) if a == "--set")
if module == "preflight":
    if "mcp" in rest and os.environ.get("STUB_MCP_FAIL"):
        sys.exit(1)
    sys.exit(0)
if module == "generate":
    s = sets(); out = Path(s["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    name = out.name
    if os.environ.get("STUB_GEN_SLEEP"):
        signal.signal(signal.SIGUSR1, lambda *_: sys.exit(3))
        time.sleep(float(os.environ["STUB_GEN_SLEEP"]))
    if os.environ.get("STUB_GEN_FAIL_SET") == name:
        sys.exit(2)
    n = sum(1 for _ in open(s["prompts"]))
    done = out / "done.jsonl"
    have = sum(1 for _ in open(done)) if done.exists() else 0
    with done.open("a") as f:
        for i in range(have, n):
            f.write(json.dumps({"question_id": f"{name}{i}"}) + "\n")
    sys.exit(0)
if module == "eval_ckpt":
    cmd = rest[0]; step = Path(opt("--step-dir")) if opt("--step-dir") else None
    if cmd == "score":
        sets_done = sorted(p.name for p in (step / "gen").iterdir())
        (step / "metrics.json").write_text(json.dumps({
            "progress/interim": 0.1, "sets": sets_done,
            "probe": (step / "probe.json").exists()}))
    elif cmd == "grade":
        (step / "graded.json").write_text(json.dumps({"progress/graded": 0.2}))
    elif cmd == "probe":
        (step / "probe.json").write_text("{}")
    sys.exit(0)
sys.exit(f"unknown module {module}")
EOF
chmod +x "$T/.local/bin/uv" "$STUB/fakepy"

# -- environment as a job sees it -------------------------------------------
export HOME=$T UV_CACHE_DIR=$T/uvc; mkdir -p "$UV_CACHE_DIR"
. "$SRC/jobs/sft/_common.sh" > /dev/null
mkdir -p "$REPO/runs/data/eval" "$REPO/sft/configs"
for s in indomain frames research_qa; do
  printf '{"question_id":"a"}\n{"question_id":"b"}\n' > "$REPO/runs/data/eval/$s.jsonl"
done
touch "$REPO/sft/configs/eval_ckpt.yaml" "$REPO/sft/configs/eval_gen.yaml"
export PY=$STUB/fakepy UV_PROJECT_ENVIRONMENT=$T/venv
export JUDGE_HF_HOME=$T/judge-hf   # "weights already on this node"
mkdir -p "$JUDGE_HF_HOME/hub/models--openai--gpt-oss-120b/snapshots"
start_mcp() { sleep 600 & PIDS+=($!); MCP_URL=http://127.0.0.1:9/mcp; }
export -f start_mcp

run_eval() {  # run_eval RUN_DIR GPUS... (fresh shell = fresh job)
  local run=$1; shift
  ( PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
    . "$SRC/jobs/sft/eval_lib.sh"; trap eval_stop USR1 TERM
    cd "$REPO"; eval_all "$run" "$@" ) > "$T/out.log" 2>&1
}
step() {  # step RUN NAME [weights|hf|none]
  local d=$REPO/runs/sft/$1/evals/$2; mkdir -p "$d"
  case ${3:-weights} in
    weights) touch "$d/READY" "$d/model.safetensors" ;;
    hf) echo Qwen/Qwen3-4B-Instruct-2507 > "$d/MODEL_ID" ;;
    none) touch "$d/READY" ;;
  esac
  echo "$d"
}

# 1. two GPUs: base model + exported step; pruned step skipped; old metrics graded
R=$REPO/runs/sft/r1
S0=$(step r1 step-0 hf); S3=$(step r1 step-300); S6=$(step r1 step-600 none)
S9=$(step r1 step-900); echo '{}' > "$S9/metrics.json"
: > "$STUB_LOG/served.txt"
run_eval "$R" 0 1; RC=$?
check "1: rc 0" [ "$RC" -eq 0 ]
for d in "$S0" "$S3"; do
  check "1: $(basename "$d") scored + graded" test -f "$d/metrics.json" -a -f "$d/graded.json"
  check "1: $(basename "$d") ran 3 sets" grep -q '"indomain", "frames", "research_qa"\|"frames", "indomain", "research_qa"' "$d/metrics.json"
done
check "1: pruned step-600 not evaluated" test ! -e "$S6/metrics.json"
check "1: step-900 graded only" test -f "$S9/graded.json" -a ! -d "$S9/gen"
check "1: base model served by HF id" grep -q "^Qwen/Qwen3-4B-Instruct-2507 " "$STUB_LOG/served.txt"
check "1: judge served once, node-local HF_HOME" [ "$(grep -c "^openai/gpt-oss-120b .*hf=$JUDGE_HF_HOME" "$STUB_LOG/served.txt")" -eq 1 ]
check "1: both GPUs used" bash -c "grep -q 'gpu=0' $STUB_LOG/served.txt && grep -q 'gpu=1' $STUB_LOG/served.txt"
check "1: no locks left" bash -c "! ls -d $R/evals/*/.lock 2>/dev/null"
check "1: summary written" grep -q "eval_ckpt summary" "$STUB_LOG/calls.txt"

# 2. a set fails (policy down): not scored, rc 1; rerun resumes and scores
R=$REPO/runs/sft/r2; S=$(step r2 step-100)
STUB_GEN_FAIL_SET=frames run_eval "$R" 0; RC=$?
check "2: incomplete run not scored" test ! -e "$S/metrics.json"
check "2: rc 1 (work left)" [ "$RC" -eq 1 ]
check "2: log says not scored" grep -q "incomplete: frames -> not scored" "$T/out.log"
run_eval "$R" 0; RC=$?
check "2: rerun scores, rc 0" [ -f "$S/metrics.json" -a "$RC" -eq 0 ]
check "2: done questions not duplicated" [ "$(wc -l < "$S/gen/indomain/done.jsonl")" -eq 2 ]

# 3. locks: live lock skipped, stale lock taken over
R=$REPO/runs/sft/r3; A=$(step r3 step-1); B=$(step r3 step-2)
mkdir "$A/.lock" "$B/.lock"; touch "$A/.lock/heartbeat"
touch -d '2 hours ago' "$B/.lock/heartbeat" "$B/.lock"
run_eval "$R" 0
check "3: live lock respected" test ! -e "$A/metrics.json" -a -d "$A/.lock"
check "3: stale lock taken" test -f "$B/metrics.json" -a ! -e "$B/.lock"

# 4. stop signal: in-flight generation stops, nothing scored, lock released
R=$REPO/runs/sft/r4; S=$(step r4 step-5)
( export STUB_GEN_SLEEP=120; PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
  . "$SRC/jobs/sft/eval_lib.sh"; trap eval_stop USR1 TERM
  cd "$REPO"; eval_all "$R" 0 ) > "$T/out4.log" 2>&1 &
J=$!; sleep 6; kill -USR1 "$J"; START=$(date +%s)
wait "$J"; while kill -0 "$J" 2>/dev/null; do wait "$J"; done
check "4: stopped within 30 s" [ $(( $(date +%s) - START )) -lt 30 ]
check "4: not scored" test ! -e "$S/metrics.json"
check "4: lock released" test ! -e "$S/.lock"
check "4: log says stop" grep -q "stop requested" "$T/out4.log"
check "4: no judge after stop" bash -c "! grep -q 'serving openai' $T/out4.log"

# 5. validation records appear later: probe added, metrics re-scored, no regrade
R=$REPO/runs/sft/r5; S=$(step r5 step-7)
echo '{}' > "$S/metrics.json"; echo '{"progress/graded":0.9}' > "$S/graded.json"
mkdir -p "$REPO/runs/data/sft"; echo '{}' > "$REPO/runs/data/sft/mas_deepr_sft_val.records.jsonl"
: > "$STUB_LOG/served.txt"
run_eval "$R" 0
check "5: probe written" test -f "$S/probe.json"
check "5: re-scored with probe" grep -q '"probe": true' "$S/metrics.json"
check "5: graded kept" grep -q 0.9 "$S/graded.json"
check "5: no judge needed" bash -c "! grep -q gpt-oss $STUB_LOG/served.txt"

# 6. MCP broken: abort before serving any model
R=$REPO/runs/sft/r6; S=$(step r6 step-8)
: > "$STUB_LOG/served.txt"
STUB_MCP_FAIL=1 run_eval "$R" 0; RC=$?
check "6: rc 1, nothing served" [ "$RC" -eq 1 -a ! -s "$STUB_LOG/served.txt" ]

# 7. a step's server fails to start: other steps still run
rm -rf "$JUDGE_HF_HOME"; export JUDGE_MIN_FREE_GB=100000   # and: no room for the judge
R=$REPO/runs/sft/r7; A=$(step r7 step-10); B=$(step r7 step-20)
STUB_VLLM_FAIL=r7/evals/step-10 run_eval "$R" 0
check "7: broken step skipped, next scored" [ ! -e "$A/metrics.json" -a -f "$B/metrics.json" ]
check "7: no room for judge -> not graded, said so" grep -q "no grading" "$T/out.log"

# 8. order: newest first (final + epoch-3 candidates before epoch 1 and base)
R=$REPO/runs/sft/r8; step r8 step-0 hf >/dev/null; step r8 step-50 >/dev/null
step r8 step-150 >/dev/null; : > "$STUB_LOG/served.txt"
run_eval "$R" 0
ORDER=$(awk '{print $1}' "$STUB_LOG/served.txt" | sed 's:.*/::' | tr '\n' ' ')
check "8: served newest first ($ORDER)" [ "$ORDER" = "step-150 step-50 Qwen3-4B-Instruct-2507 " ]

# 9. sourced inside a function (train_lib project_env -> mid-eval / post-train
#    evals): globals declared in eval_lib must survive (2026-12-27 crash:
#    LOCK_HB local -> "syntax error: operand expected" on the step path)
load_in_fn() { . "$SRC/jobs/sft/eval_lib.sh"; }
unset JUDGE_MIN_FREE_GB   # undo scenario 7: judge weights on the node again
mkdir -p "$JUDGE_HF_HOME/hub/models--openai--gpt-oss-120b/snapshots"
R=$REPO/runs/sft/r9; S=$(step r9 step-80)
( PIDS=(); trap 'cleanup_pids "${PIDS[@]}"' EXIT
  load_in_fn; trap eval_stop USR1 TERM
  cd "$REPO"; eval_all "$R" 0 ) > "$T/out9.log" 2>&1; RC=$?
check "9: sourced in a function: rc 0, scored + graded" \
  [ "$RC" -eq 0 -a -f "$S/metrics.json" -a -f "$S/graded.json" ]
check "9: no bash syntax error" bash -c "! grep -q 'syntax error' $T/out9.log"

echo "---"; [ "$FAILS" -eq 0 ] && echo "ALL OK" || { echo "$FAILS FAILED"; tail -40 "$T/out.log"; }
exit "$FAILS"
