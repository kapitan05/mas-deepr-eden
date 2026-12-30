#!/bin/bash
# Exercises jobs/sft/eval_final.sh end to end with stubs: vLLM (tiny HTTP
# server), python modules (preflight / generate / eval_final), MCP, venv.
# Needs Linux bash >= 4.3 + python3 (df -BG); no GPU, no network.
# Run: bash tests/jobs/eval_final_harness.sh
set -uo pipefail
unset HF_TOKEN HF_BACKUP_REPO WANDB_API_KEY TASK_DEADLINE   # never touch real services
SRC=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/final-harness.XXXXXX")
export SLURM_JOB_ID=fharness$$ USER=${USER:-t}
trap 'rm -rf "$T" /tmp/$USER-$SLURM_JOB_ID /tmp/$USER-fh-*' EXIT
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
args=("$@"); port=""; model=""; tp=1
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[$i]}" = serve ] && model=${args[$((i + 1))]}
  [ "${args[$i]}" = --port ] && port=${args[$((i + 1))]}
  [ "${args[$i]}" = --tensor-parallel-size ] && tp=${args[$((i + 1))]}
done
echo "$model gpu=$CUDA_VISIBLE_DEVICES tp=$tp hf=${HF_HOME:-} args=$*" >> "$STUB_LOG/served.txt"
echo "$(basename "$TASK_LOCAL") $model args=$*" >> "$STUB_LOG/served-all.txt"
exec python3 "$(dirname "$0")/../../stub/server.py" "$port"
EOF
cat > "$STUB/fakepy" <<'EOF'
#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
argv = sys.argv[1:]
if argv[:1] != ["-m"]:  # _profile.sh may call `$PY -m mas_deepr_eden.profiles`
    sys.exit(1)
module, rest = argv[1].rsplit(".", 1)[-1], argv[2:]
log = Path(os.environ["STUB_LOG"])
with (log / "calls.txt").open("a") as f:
    f.write(f"{module} {' '.join(rest)}\n")
def opt(name):
    return rest[rest.index(name) + 1] if name in rest else None
def sets():
    return dict(rest[i + 1].split("=", 1) for i, a in enumerate(rest) if a == "--set")
if module == "profiles":
    sys.exit(1)  # -> stdlib fallback parser in _profile.sh
if module == "preflight":
    sys.exit(1 if "mcp" in rest and os.environ.get("STUB_MCP_FAIL") else 0)
if module == "generate":
    s = sets(); out = Path(s["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    bench = out.parent.name
    if os.environ.get("STUB_GEN_SLEEP_SET") == bench:
        signal.signal(signal.SIGUSR1, lambda *_: sys.exit(3))
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(3))
        time.sleep(60)
    if os.environ.get("STUB_GEN_FAIL_SET") == bench:
        sys.exit(2)
    n = sum(1 for _ in open(s["prompts"]))
    done = out / "done.jsonl"
    have = sum(1 for _ in open(done)) if done.exists() else 0
    with done.open("a") as f:
        for i in range(have, n):
            f.write(json.dumps({"question_id": f"{bench}{i}"}) + "\n")
    sys.exit(0)
if module == "eval_final":
    cmd = rest[0]
    if cmd == "build-sets":
        out = Path(opt("--out-dir")); out.mkdir(parents=True, exist_ok=True)
        for b in ("frames", "research_qa", "healthbench", "simpleqa"):
            (out / f"{b}.jsonl").write_text("".join(f'{{"question_id":"{b}{i}"}}\n' for i in range(5)))
        (out / "manifest.json").write_text("{}")
        sys.exit(0)
    if cmd == "build-sqav2":
        out = Path(opt("--out-dir")); out.mkdir(parents=True, exist_ok=True)
        (out / "sqav2.jsonl").write_text("".join(f'{{"question_id":"sqav2{i}"}}\n' for i in range(5)))
        sys.exit(0)
    if cmd == "grade":
        bench = opt("--bench"); d = Path(opt("--bench-dir"))
        if os.environ.get("STUB_GRADE_SLEEP_SET") == bench:
            def _stop(*_):
                (d / "grades.cache.jsonl").write_text('{"k": "partial"}\n')
                sys.exit(3)
            signal.signal(signal.SIGUSR1, _stop)
            signal.signal(signal.SIGTERM, _stop)
            time.sleep(60)
        if os.environ.get("STUB_GRADE_RC_SET") == bench:
            sys.exit(int(os.environ["STUB_GRADE_RC"]))
        rows = [json.loads(l) for l in open(Path(opt("--sets-dir")) / f"{bench}.jsonl")]
        n = len(rows)
        score = dict(kv.split("=") for kv in os.environ.get("STUB_SCORES", "").split(",") if kv)
        sc = float(score.get(opt("--model-label") or "", 1))
        (d / "per_question.jsonl").write_text("".join(
            json.dumps({"question_id": r.get("question_id"), "score": sc}) + "\n" for r in rows))
        (d / "results.json").write_text(json.dumps({"bench": bench, "n": n, "headline": 0.5, "metrics": {}}))
        sys.exit(0)
    if cmd == "summary":
        root = Path(opt("--root")); root.mkdir(parents=True, exist_ok=True)
        rows = sorted(p.parent.parent.name for p in root.glob("*/*/results.json"))
        (root / "RESULTS.tsv").write_text("model\n" + "\n".join(sorted(set(rows))) + "\n")
        sys.exit(0)
if module == "drtulu_published":
    cmd = rest[0]
    bench = opt("--bench"); d = Path(opt("--bench-dir"))
    if cmd == "convert":
        if os.environ.get("STUB_CONVERT_FAIL_SET") == bench:
            sys.exit(1)
        g = d / "gen"; g.mkdir(parents=True, exist_ok=True)
        (g / "records-00000.jsonl").write_text('{"record_id":"r"}\n')
        (g / "done.jsonl").write_text('{"question_id":"q0"}\n')
        (g / "GEN_DONE").write_text("drtulu\n")
        sys.exit(0)
    if cmd == "agreement":
        (d / "judge_agreement.json").write_text(json.dumps({"bench": bench, "n": 5}))
        sys.exit(0)
if module == "hf_backup":
    sys.exit(0)
sys.exit(f"unknown module {module} {rest[:1]}")
EOF
chmod +x "$T/.local/bin/uv" "$STUB/fakepy"
cat > "$STUB/mas_env.sh" <<'EOF'
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
start_mcp() { sleep 600 & PIDS+=($!); MCP_URL=http://127.0.0.1:9/mcp; }
EOF

# -- environment as a task sees it ------------------------------------------
export HOME=$T UV_CACHE_DIR=$T/uvc SRC MAS_ENV_SH=$STUB/mas_env.sh PY=$STUB/fakepy
mkdir -p "$UV_CACHE_DIR" "$T/mas-deepr-eden/runs/data/benchmarks"
REPO=$T/mas-deepr-eden
export JUDGE_HF_HOME=$T/judge-hf   # "weights already on this node"
mkdir -p "$JUDGE_HF_HOME/hub/models--openai--gpt-oss-120b/snapshots"
export MIRROR_EVERY_S=3600
export NODE_HF_HOME=$T/node-hf   # stands for /tmp/$USER-hf

run_task() {  # run_task LOG [VAR=value...]: a fresh task process (own TASK_LOCAL)
  local log=$1; shift
  ( export TASK_LOCAL=/tmp/$USER-fh-$RANDOM CUDA_VISIBLE_DEVICES=${GPUS_UNDER_TEST:-0}
    for kv in "$@"; do export "${kv?}"; done
    exec bash "$SRC/jobs/sft/eval_final.sh" ) > "$T/$log" 2>&1
}
calls() { grep -c "$1" "$STUB_LOG/calls.txt" 2>/dev/null || true; }
R=$REPO/runs/eval_final

# 1. full run, base 4B: sets built, one policy + one judge server, 5 benches
: > "$STUB_LOG/calls.txt"
run_task out1.log MODEL_LABEL=base-4b TASK_PROFILE=qwen3-4b-nothink; RC=$?
check "1: rc 0" [ "$RC" -eq 0 ]
check "1: sets built once" [ "$(calls 'eval_final build-sets')" -eq 1 ]
for b in frames research_qa healthbench simpleqa sqav2; do
  check "1: $b GEN_DONE + results on home" test -f "$R/base-4b/$b/gen/GEN_DONE" -a -s "$R/base-4b/$b/results.json"
done
check "1: DONE + MODEL ident" bash -c "test -f $R/base-4b/DONE && grep -q 'Qwen/Qwen3-4B-Instruct-2507|qwen3-4b-nothink' $R/base-4b/MODEL"
check "1: policy served once, profile flags" [ "$(grep -c '^Qwen/Qwen3-4B-Instruct-2507 gpu=0 tp=1' "$STUB_LOG/served.txt")" -eq 1 ]
check "1: tool parser from profile" grep -q -- '--tool-call-parser hermes' "$STUB_LOG/served.txt"
check "1: judge served once, node-local weights" [ "$(grep -c "^openai/gpt-oss-120b gpu=0 tp=1 hf=$JUDGE_HF_HOME" "$STUB_LOG/served.txt")" -eq 1 ]
check "1: generate x5 with eval config + concurrency" [ "$(grep -c 'generate --config .*eval_gen.yaml.*concurrency=32' "$STUB_LOG/calls.txt")" -eq 5 ]
check "1: grade x5 with --wandb + judge url" [ "$(grep -c 'eval_final grade .*judge_base_url=http.*--wandb' "$STUB_LOG/calls.txt")" -eq 5 ]
check "1: sqav2 set built once (gated rubrics)" [ "$(calls 'eval_final build-sqav2')" -eq 1 ]
check "1: RESULTS.tsv lists the model" grep -q '^base-4b$' "$R/RESULTS.tsv"
check "1: per-call cap = profile max_completion_len on every generate" bash -c "grep '^generate ' $STUB_LOG/calls.txt | grep -c -- '--set max_tokens=4096' | grep -qx 5"
check "1: PROTOCOL recorded" grep -qx "temperature=0.7 top_p=0.8 top_k= min_p= presence_penalty= max_tokens=4096 gen_set=" "$R/base-4b/PROTOCOL"
check "1: no sampling extras for a profile without them" bash -c "! grep '^generate ' $STUB_LOG/calls.txt | grep -q -- 'top_k=\\|presence_penalty='"

# 2. rerun: nothing left -> no server, no generate, still rc 0
: > "$STUB_LOG/served.txt"; : > "$STUB_LOG/calls.txt"
run_task out2.log MODEL_LABEL=base-4b TASK_PROFILE=qwen3-4b-nothink; RC=$?
check "2: rc 0, nothing served" [ "$RC" -eq 0 -a ! -s "$STUB_LOG/served.txt" ]
check "2: no generate / grade" [ "$(calls generate)" -eq 0 -a "$(calls 'eval_final grade')" -eq 0 ]

# 2b. same label, other sampling protocol -> refused before any work
run_task out2b.log MODEL_LABEL=base-4b TASK_PROFILE=qwen3-4b-nothink GEN_MAX_TOKENS=100; RC=$?
check "2b: changed protocol refused (rc 2)" bash -c "[ $RC -eq 2 ] && grep -q 'was run with' $T/out2b.log"

# 3. same label, other model -> refused
run_task out3.log MODEL_LABEL=base-4b TASK_PROFILE=qwen3-8b-think; RC=$?
check "3: other model under same label refused (rc 2)" [ "$RC" -eq 2 ]
check "3: says why" grep -q "holds runs of" "$T/out3.log"

# 3b. 8B thinking profile: Qwen thinking sampling + per-call cap reach generate
: > "$STUB_LOG/calls.txt"
run_task out3b.log MODEL_LABEL=think-8b TASK_PROFILE=qwen3-8b-think BENCHES=frames; RC=$?
check "3b: rc 0" [ "$RC" -eq 0 ]
check "3b: generate gets temp/top_p/cap/top_k/min_p/presence_penalty" bash -c "grep '^generate ' $STUB_LOG/calls.txt | grep -- 'temperature=0.6' | grep -- 'top_p=0.95' | grep -- 'max_tokens=6144' | grep -- 'top_k=20' | grep -- 'min_p=0.0' | grep -q -- 'presence_penalty=1.0'"
check "3b: PROTOCOL has them" grep -qx "temperature=0.6 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.0 max_tokens=6144 gen_set=" "$R/think-8b/PROTOCOL"

# 4. USR1 during generation of healthbench -> rc 75, partial kept, no judge
: > "$STUB_LOG/served.txt"
( export TASK_LOCAL=/tmp/$USER-fh-4 CUDA_VISIBLE_DEVICES=0 MODEL_LABEL=stop-4b \
    TASK_PROFILE=qwen3-4b-nothink STUB_GEN_SLEEP_SET=healthbench
  exec bash "$SRC/jobs/sft/eval_final.sh" ) > "$T/out4.log" 2>&1 &
TP=$!
for _ in $(seq 60); do grep -q "healthbench: generating" "$T/out4.log" && break; sleep 1; done
sleep 2; START=$(date +%s); kill -USR1 "$TP"; wait "$TP"; RC=$?
check "4: rc 75 (resume later)" [ "$RC" -eq 75 ]
check "4: stopped within 30 s" [ $(( $(date +%s) - START )) -lt 30 ]
check "4: earlier benches mirrored" test -f "$R/stop-4b/frames/gen/GEN_DONE" -a -f "$R/stop-4b/research_qa/gen/GEN_DONE"
check "4: healthbench not marked done" test ! -f "$R/stop-4b/healthbench/gen/GEN_DONE"
check "4: no judge after stop" bash -c "! grep -q '^openai/gpt-oss' $STUB_LOG/served.txt"
check "4: no DONE" test ! -f "$R/stop-4b/DONE"
run_task out4b.log MODEL_LABEL=stop-4b TASK_PROFILE=qwen3-4b-nothink; RC=$?
check "4: resume completes (rc 0, DONE)" [ "$RC" -eq 0 -a -f "$R/stop-4b/DONE" ]
check "4: resume skipped finished benches" [ "$(grep -c 'generating' "$T/out4b.log")" -eq 3 ]

# 5. policy dies on research_qa (generate rc 2) -> rc 1; frames still graded
run_task out5.log MODEL_LABEL=fail-4b TASK_PROFILE=qwen3-4b-nothink STUB_GEN_FAIL_SET=research_qa; RC=$?
check "5: rc 1" [ "$RC" -eq 1 ]
check "5: frames graded, research_qa not" test -s "$R/fail-4b/frames/results.json" -a ! -e "$R/fail-4b/research_qa/results.json"
check "5: later benches not started" test ! -e "$R/fail-4b/healthbench/gen"

# 6. grading says generation unusable (rc 2 suspect) -> gen moved aside, rerun regenerates
run_task out6.log MODEL_LABEL=sus-4b TASK_PROFILE=qwen3-4b-nothink STUB_GRADE_RC_SET=simpleqa STUB_GRADE_RC=2; RC=$?
check "6: rc 1" [ "$RC" -eq 1 ]
check "6: gen moved aside on home" bash -c "ls -d $R/sus-4b/simpleqa/gen.bad-* >/dev/null 2>&1 && test ! -e $R/sus-4b/simpleqa/gen"
: > "$STUB_LOG/calls.txt"
run_task out6b.log MODEL_LABEL=sus-4b TASK_PROFILE=qwen3-4b-nothink; RC=$?
check "6: rerun regenerates simpleqa only, rc 0" [ "$RC" -eq 0 -a "$(calls generate)" -eq 1 ]

# 7. teacher TP=2: both GPUs for the policy, node-local weights; judge on gpu 0
: > "$STUB_LOG/served.txt"
GPUS_UNDER_TEST=0,1 run_task out7.log MODEL_LABEL=teacher TASK_PROFILE=qwen3-235b-nothink BENCHES=frames; RC=$?
check "7: rc 0" [ "$RC" -eq 0 ]
check "7: policy tp=2 on gpus 0,1, /tmp weights" grep -q "^QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ gpu=0,1 tp=2 hf=$NODE_HF_HOME " "$STUB_LOG/served.txt"
check "7: judge on gpu 0" grep -q "^openai/gpt-oss-120b gpu=0 tp=1" "$STUB_LOG/served.txt"
run_task out7b.log MODEL_LABEL=teacher2 TASK_PROFILE=qwen3-235b-nothink BENCHES=frames; RC=$?
check "7: TP=2 on one GPU refused (rc 2)" [ "$RC" -eq 2 ]

# 8. little time left before the judge -> rc 75, generation kept
run_task out8.log MODEL_LABEL=late-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=frames TASK_DEADLINE=$(( $(date +%s) + 600 )); RC=$?
check "8: rc 75, gen done, no results" [ "$RC" -eq 75 -a -f "$R/late-4b/frames/gen/GEN_DONE" -a ! -e "$R/late-4b/frames/results.json" ]
check "8: log says grading next time" grep -q "grading next time" "$T/out8.log"

# 9. MODEL_FILE: missing -> 75 (not ready); weights dir -> served by path
run_task out9.log MODEL_LABEL=sft-4b TASK_PROFILE=qwen3-4b-nothink MODEL_FILE=runs/sft/q/FINAL_MODEL; RC=$?
check "9: missing MODEL_FILE -> rc 75" [ "$RC" -eq 75 ]
mkdir -p "$REPO/runs/sft/q/evals/step-335"; touch "$REPO/runs/sft/q/evals/step-335/model.safetensors"
echo "runs/sft/q/evals/step-335" > "$REPO/runs/sft/q/FINAL_MODEL"
: > "$STUB_LOG/served.txt"
run_task out9b.log MODEL_LABEL=sft-4b TASK_PROFILE=qwen3-4b-nothink MODEL_FILE=runs/sft/q/FINAL_MODEL BENCHES=simpleqa; RC=$?
check "9: rc 0, weights dir served" [ "$RC" -eq 0 ] && grep -q "^$REPO/runs/sft/q/evals/step-335 gpu=0" "$STUB_LOG/served.txt"
check "9: served path check" grep -q "^$REPO/runs/sft/q/evals/step-335 gpu=0" "$STUB_LOG/served.txt"

# 10. LIMIT smoke: truncated sets, no W&B, DONE
: > "$STUB_LOG/calls.txt"
run_task out10.log MODEL_LABEL=smoke-4b TASK_PROFILE=qwen3-4b-nothink LIMIT=2; RC=$?
check "10: rc 0 + DONE" [ "$RC" -eq 0 -a -f "$R/smoke-4b/DONE" ]
check "10: 2 questions graded" [ "$(wc -l < "$R/smoke-4b/frames/per_question.jsonl")" -eq 2 ]
check "10: no --wandb in smoke" bash -c "! grep -q -- '--wandb' $STUB_LOG/calls.txt"

# 11. MCP broken -> rc 1 before any question (policy served, no generate)
: > "$STUB_LOG/calls.txt"
run_task out11.log MODEL_LABEL=mcp-4b TASK_PROFILE=qwen3-4b-nothink STUB_MCP_FAIL=1; RC=$?
check "11: rc 1, no generate" [ "$RC" -eq 1 -a "$(calls generate)" -eq 0 ]

# 13. one label, one task per bench in parallel: each copies only its own files;
#     DONE once all four benches have results
mkdir -p "$R/par-4b/frames/gen"; echo v1 > "$R/par-4b/frames/gen/marker.txt"
( export TASK_LOCAL=/tmp/$USER-fh-13 CUDA_VISIBLE_DEVICES=0 MODEL_LABEL=par-4b \
    TASK_PROFILE=qwen3-4b-nothink BENCHES=simpleqa STUB_GEN_SLEEP_SET=simpleqa
  exec bash "$SRC/jobs/sft/eval_final.sh" ) > "$T/out13a.log" 2>&1 &
TP=$!
for _ in $(seq 60); do grep -q "simpleqa: generating" "$T/out13a.log" && break; sleep 1; done
run_task out13b.log MODEL_LABEL=par-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=frames; RC=$?
check "13: frames task rc 0 + results, no label DONE" bash -c "[ $RC -eq 0 ] && test -s $R/par-4b/frames/results.json -a ! -f $R/par-4b/DONE"
check "13: frames task says what is left" grep -q "still needs research_qa healthbench simpleqa sqav2" "$T/out13b.log"
echo v2-newer > "$R/par-4b/frames/gen/marker.txt"   # newer home data while simpleqa runs
wait "$TP"; RC=$?
check "13: simpleqa task rc 0 + results, no label DONE" bash -c "[ $RC -eq 0 ] && test -s $R/par-4b/simpleqa/results.json -a ! -f $R/par-4b/DONE"
check "13: newer file of another bench not overwritten" grep -qx v2-newer "$R/par-4b/frames/gen/marker.txt"
check "13: own log folders" bash -c "test -f $R/par-4b/logs/simpleqa/gen-simpleqa.log -a -f $R/par-4b/logs/frames/gen-frames.log -a ! -e $R/par-4b/logs/simpleqa/gen-frames.log"
run_task out13c.log MODEL_LABEL=par-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=research_qa; RC=$?
check "13: 3 of 4 -> still no DONE" bash -c "[ $RC -eq 0 ] && test ! -f $R/par-4b/DONE"
run_task out13d.log MODEL_LABEL=par-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=healthbench; RC=$?
check "13: 4 of 5 -> still no DONE" bash -c "[ $RC -eq 0 ] && test ! -f $R/par-4b/DONE"
run_task out13s.log MODEL_LABEL=par-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=sqav2; RC=$?
check "13: 5th bench (sqav2) -> label DONE" bash -c "[ $RC -eq 0 ] && test -f $R/par-4b/DONE"
run_task out13e.log MODEL_LABEL=par-4b TASK_PROFILE=qwen3-4b-nothink BENCHES=frames,x; RC=$?
check "13: unknown bench refused (rc 2)" [ "$RC" -eq 2 ]

# 14. GRADE_ONLY=1 + PUBLISHED_SOURCE=drtulu: no policy server, no MCP, USR1
#     stop during grading -> rc 75 & resume, DONE after 4 benches (no frames)
run_task out14_frames.log MODEL_LABEL=dr-tulu-8b-published GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=frames; RC=$?
check "14: drtulu rejects frames (rc 2)" [ "$RC" -eq 2 ]

: > "$STUB_LOG/served.txt"; : > "$STUB_LOG/calls.txt"
( export TASK_LOCAL=/tmp/$USER-fh-14 CUDA_VISIBLE_DEVICES=0 \
    MODEL_LABEL=dr-tulu-8b-published MODEL=rl-research/DR-Tulu-8B \
    GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=healthbench \
    STUB_GRADE_SLEEP_SET=healthbench
  exec bash "$SRC/jobs/sft/eval_final.sh" ) > "$T/out14a.log" 2>&1 &
TP=$!
for _ in $(seq 60); do grep -q "healthbench: grading" "$T/out14a.log" && break; sleep 1; done
sleep 1; kill -USR1 "$TP"; wait "$TP"; RC=$?
check "14: grade-only USR1 stop -> rc 75" [ "$RC" -eq 75 ]
check "14: no policy server served in grade-only" bash -c "! grep -q 'DR-Tulu' $STUB_LOG/served.txt"
check "14: judge served once" [ "$(grep -c '^openai/gpt-oss-120b gpu=0 tp=1' "$STUB_LOG/served.txt")" -eq 1 ]
check "14: partial grades.cache.jsonl + GEN_DONE mirrored" test -f "$R/dr-tulu-8b-published/healthbench/gen/GEN_DONE" -a -s "$R/dr-tulu-8b-published/healthbench/grades.cache.jsonl"
check "14: no results.json yet after stop" test ! -e "$R/dr-tulu-8b-published/healthbench/results.json"

: > "$STUB_LOG/calls.txt"
run_task out14b.log MODEL_LABEL=dr-tulu-8b-published MODEL=rl-research/DR-Tulu-8B \
  GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=healthbench; RC=$?
check "14: resume completes (rc 0)" [ "$RC" -eq 0 ]
check "14: resume did not re-convert" [ "$(calls 'drtulu_published convert')" -eq 0 ]
check "14: results + judge_agreement written" test -s "$R/dr-tulu-8b-published/healthbench/results.json" -a -s "$R/dr-tulu-8b-published/healthbench/judge_agreement.json"
check "14: 1 of 4 -> no label DONE yet" test ! -f "$R/dr-tulu-8b-published/DONE"

for b in research_qa simpleqa; do
  run_task "out14_$b.log" MODEL_LABEL=dr-tulu-8b-published MODEL=rl-research/DR-Tulu-8B \
    GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=$b; RC=$?
  check "14: $b rc 0 + agreement" [ "$RC" -eq 0 -a -s "$R/dr-tulu-8b-published/$b/judge_agreement.json" ]
done
check "14: 3 of 4 -> still no DONE" test ! -f "$R/dr-tulu-8b-published/DONE"
run_task out14_sqav2.log MODEL_LABEL=dr-tulu-8b-published MODEL=rl-research/DR-Tulu-8B \
  GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=sqav2; RC=$?
check "14: 4th bench (sqav2) -> label DONE without frames" [ "$RC" -eq 0 -a -f "$R/dr-tulu-8b-published/DONE" ]
check "14: sqav2 has no judge_agreement.json" test ! -e "$R/dr-tulu-8b-published/sqav2/judge_agreement.json"

# 14b. GRADE_ONLY=1 rc 2 does NOT move gen/ aside
run_task out14_bad.log MODEL_LABEL=dr-tulu-bad MODEL=rl-research/DR-Tulu-8B \
  GRADE_ONLY=1 PUBLISHED_SOURCE=drtulu BENCHES=simpleqa \
  STUB_GRADE_RC_SET=simpleqa STUB_GRADE_RC=2; RC=$?
check "14b: grade-only rc 2 fails (rc 1) but keeps gen/" [ "$RC" -eq 1 -a -d "$R/dr-tulu-bad/simpleqa/gen" ]

# 15. tracking evals (jobs/sft/track_final.sh -> eval_final.sh with EVAL_HOME_DIR /
#     EVAL_SETS_DIR / EVAL_WANDB=0 -> select_final.py), real scripts, stub servers
TRK=$REPO/runs/sft/trk
for s in 10 20 30; do
  mkdir -p "$TRK/evals/step-$s"; touch "$TRK/evals/step-$s/READY" "$TRK/evals/step-$s/model.safetensors"
done
echo 10 > "$TRK/evals/epoch-1"; echo 20 > "$TRK/evals/epoch-3"
mkdir -p "$TRK/evals/step-40"   # no READY yet: never tracked
for b in frames research_qa healthbench simpleqa sqav2; do   # a reference model's full results
  mkdir -p "$R/base-qwen3-8b-think/$b"
  python3 -c "import json,sys; [print(json.dumps({'question_id': json.loads(l)['question_id'], 'score': 0.25})) for l in open(sys.argv[1])]" \
    "$REPO/runs/data/eval_final/$b.jsonl" > "$R/base-qwen3-8b-think/$b/per_question.jsonl"
done
cp "$R/RESULTS.tsv" "$T/results-before.tsv"
track() {  # track LOG [VAR=value...]
  local log=$1; shift
  ( export TASK_LOCAL=/tmp/$USER-fh-trk$RANDOM TASK_PROFILE=qwen3-8b-think RUN=trk
    for kv in "$@"; do export "${kv?}"; done
    exec bash "$SRC/jobs/sft/track_final.sh" ) > "$T/$log" 2>&1
}
: > "$STUB_LOG/calls.txt"; : > "$STUB_LOG/served.txt"
track out15a.log TRACK_ONLY=epoch-1 CUDA_VISIBLE_DEVICES=0; RC=$?
check "15a: epoch-1 only: rc 0, step-10 DONE, TRACKED-epoch-1" bash -c "[ $RC -eq 0 ] && test -f $TRK/evals/step-10/track/DONE -a -s $TRK/evals/TRACKED-epoch-1"
check "15a: other exports untouched" test ! -e "$TRK/evals/step-20/track" -a ! -e "$TRK/evals/step-30/track"
check "15a: 5 benches graded into step-10/track" bash -c "ls $TRK/evals/step-10/track/*/results.json | wc -l | grep -qx 5"
check "15a: subsets built (5 x 5 rows), manifest ids" bash -c "python3 -c \"import json; m=json.load(open('$REPO/runs/data/eval_final/track/manifest.json')); assert all(len(v['ids'])==5 for v in m['benches'].values()), m\""
check "15a: grade without --wandb, tracking sets" bash -c "grep 'eval_final grade' $STUB_LOG/calls.txt | grep -v -- '--wandb' | grep -c -- '--sets-dir $REPO/runs/data/eval_final/track' | grep -qx 5"
check "15a: no final-sets rebuild, RESULTS.tsv untouched" bash -c "[ \$(grep -c 'build-sets\|build-sqav2' $STUB_LOG/calls.txt) -eq 0 ] && cmp -s $T/results-before.tsv $R/RESULTS.tsv"
check "15a: TRACKING.tsv: base ref row + step-10 row" bash -c "grep -qP '^base-qwen3-8b-think\t\t0.2500\t' $TRK/evals/TRACKING.tsv && grep -qP '^step-10\t10\t1.0000\t.*\t1.0000$' $TRK/evals/TRACKING.tsv"
track out15a2.log TRACK_ONLY=epoch-1 CUDA_VISIBLE_DEVICES=0; RC=$?
check "15a: rerun is a no-op (rc 0, nothing served)" bash -c "[ $RC -eq 0 ] && [ \$(grep -c . $STUB_LOG/served.txt) -eq 2 ]"
# 15b. USR1 while step-20/30 generate -> children stopped, rc 75, no EVALS_DONE
( export TASK_LOCAL=/tmp/$USER-fh-trkb TASK_PROFILE=qwen3-8b-think RUN=trk CUDA_VISIBLE_DEVICES=0,1 STUB_GEN_SLEEP_SET=healthbench GATE_FILE=runs/sft/trk/evals/GATE
  exec bash "$SRC/jobs/sft/track_final.sh" ) > "$T/out15b.log" 2>&1 &
TP=$!
for _ in $(seq 60); do [ "$(grep -c 'generate .*healthbench' "$STUB_LOG/calls.txt")" -ge 2 ] && break; sleep 0.5; done
kill -USR1 $TP; wait $TP; RC=$?
check "15b: USR1 -> rc 75" [ "$RC" -eq 75 ]
check "15b: both exports ran in parallel on own GPUs" bash -c "grep -q 'gpu=0 ' $STUB_LOG/served.txt && grep -q 'gpu=1 ' $STUB_LOG/served.txt"
check "15b: no EVALS_DONE / FINAL_MODEL" test ! -e "$TRK/evals/EVALS_DONE" -a ! -e "$TRK/FINAL_MODEL"
check "15b: stop (75) leaves the gate closed" test ! -e "$TRK/evals/GATE"
# 15c. resume: both finish, TRACKING.tsv, EVALS_DONE, FINAL_MODEL = epoch 3 (better)
track out15c.log CUDA_VISIBLE_DEVICES=0,1 SELECT_FINAL=1 STUB_SCORES=track-trk-step-20=0.7,track-trk-step-30=0.6 GATE_FILE=runs/sft/trk/evals/GATE; RC=$?
check "15c: rc 0, EVALS_DONE" bash -c "[ $RC -eq 0 ] && test -s $TRK/evals/EVALS_DONE"
check "15c: step-20 + step-30 DONE, step-40 not" test -f "$TRK/evals/step-20/track/DONE" -a -f "$TRK/evals/step-30/track/DONE" -a ! -e "$TRK/evals/step-40/track"
check "15c: TRACKING.tsv rows: base, DR-Tulu (graded above), 10, 20, 30" bash -c "cut -f1 $TRK/evals/TRACKING.tsv | tr '\n' ' ' | grep -qx 'label base-qwen3-8b-think dr-tulu-8b-published step-10 step-20 step-30 '"
check "15c: FINAL_MODEL = epoch 3 export (0.7 > 0.6)" bash -c "grep -qx 'runs/sft/trk/evals/step-20' $TRK/FINAL_MODEL && grep -q '\"chosen\": \"epoch-3\"' $TRK/FINAL_MODEL.json"
check "15c: done -> gate open" test -f "$TRK/evals/GATE"
track out15d.log TRACK_ONLY=bogus GATE_FILE=runs/sft/trk/evals/GATE2; RC=$?
check "15d: failed attempt (rc $RC) -> gate open too" bash -c "[ $RC -eq 2 ] && test -f $TRK/evals/GATE2"
track out15e.log PRUNE_RESUME=node; RC=$?
check "15e: no GATE_FILE -> no gate file" bash -c "[ $RC -eq 0 ] && [ \$(ls $TRK/evals | grep -c GATE) -eq 2 ]"
check "15e: PRUNE_RESUME=node runs the keep-on-node prune first" grep -q "prune-sft-resume.*no resume checkpoint" "$T/out15e.log"
# 15f. SELECT_FALLBACK=1 (user 12-30: never wait for a human): epoch 3 lacks a
#      graded subset -> no comparison, FINAL_MODEL = final step (epoch 5)
rm -f "$TRK/FINAL_MODEL" "$TRK/FINAL_MODEL.json" "$TRK/evals/step-20/track/sqav2/per_question.jsonl"
track out15f.log SELECT_FINAL=1 SELECT_FALLBACK=1; RC=$?
check "15f: fallback -> rc 0, FINAL_MODEL = final step-30" bash -c "[ $RC -eq 0 ] && grep -qx 'runs/sft/trk/evals/step-30' $TRK/FINAL_MODEL"
check "15f: reason recorded" bash -c "grep -q '\"fallback\": \"incomplete tracking\"' $TRK/FINAL_MODEL.json && grep -q 'select_final rc=0' $T/out15f.log"
check "15c: SQAv2 subset private" bash -c "[ \$(stat -c %a $REPO/runs/data/eval_final/track/sqav2.jsonl) = 600 ]"

# 12. no stray processes: every stub server of the runs is gone
sleep 1
LEFT=$(pgrep -f "$STUB/server.py" | tr '\n' ' ')
for p in $LEFT; do  # which run leaked it: its port -> the served.txt line
  port=$(tr '\0' ' ' < /proc/$p/cmdline | awk '{print $NF}')
  echo "leftover pid $p port $port: $(grep -h -- "--port $port" "$STUB_LOG/served-all.txt" | cut -c1-60)"
done
check "12: no stub servers left" [ -z "$LEFT" ]

echo
[ "$FAILS" -eq 0 ] && echo "ALL OK" || echo "$FAILS FAILED"
[ "$FAILS" -eq 0 ]
