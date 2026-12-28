#!/bin/bash
# Exercises the 8B board-task wrappers end to end with stubs:
#   jobs/sft/gen_task.sh       (pool -> generation -> judge/filter/export -> EXPORT_DONE)
#   jobs/sft/train_task.sh     (train_lib with the 8B-think profile, A/B z3/z2,
#                               epoch exports, home copy in replace mode)
#   jobs/sft/track_eval_task.sh (eval_lib stubbed: it has its own harness)
# Real code: the wrappers, _common.sh, _profile.sh (stdlib path), train_lib.sh,
# data_ready.py, train_monitor.py. Stubs: generate.sbatch, uv (venvs, vLLM =
# tiny HTTP server), git, nvidia-smi, LLaMA-Factory, the project-venv python.
# Needs Linux bash >= 4.3 + python3; no GPU, no network.
# Run: bash tests/jobs/sft8b_tasks_harness.sh
set -uo pipefail
unset HF_TOKEN HF_BACKUP_REPO WANDB_API_KEY TASK_DEADLINE CODE_REV MODEL_PROFILE TASK_PROFILE
SRC=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/sft8b-harness.XXXXXX")
export USER=${USER:-t} SLURM_JOB_ID=s8h$$
trap 'pkill -f "$T/stub/server.py" 2>/dev/null; rm -rf "$T" /tmp/"$USER"-s8h$$-*' EXIT
FAILS=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local msg=$1; shift; if "$@"; then ok "$msg"; else bad "$msg"; fi; }

# -- stubs ----------------------------------------------------------------------
STUB=$T/stub; export STUB_LOG=$T/stublog STUB_SRC=$SRC
mkdir -p "$STUB" "$STUB_LOG" "$T/.local/bin"
cat > "$STUB/server.py" <<'EOF'
import http.server, json, sys
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers()
        self.wfile.write(b"{}")
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
EOF
cat > "$T/.local/bin/uv" <<'EOF'
#!/bin/bash
echo "uv $*" >> "$STUB_LOG/uv.txt"
case "$1 ${2:-}" in
  "sync --frozen") mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"; cp "$HOME/stub/fakepy" "$UV_PROJECT_ENVIRONMENT/bin/python"; exit 0 ;;
  "venv -q") d=${@: -1}; mkdir -p "$d/bin"; cp "$HOME/stub/lfpython" "$d/bin/python"; cp "$HOME/stub/llamafactory-cli" "$d/bin/"; exit 0 ;;
  "pip freeze") echo "torch==9.9.9"; exit 0 ;;
  "pip install") exit 0 ;;
esac
args=("$@"); port=""; model=""
for ((i = 0; i < ${#args[@]}; i++)); do
  [ "${args[$i]}" = serve ] && model=${args[$((i + 1))]}
  [ "${args[$i]}" = --port ] && port=${args[$((i + 1))]}
done
[ -n "$port" ] || exit 0
echo "$model gpu=$CUDA_VISIBLE_DEVICES hf=${HF_HOME:-} args=$*" >> "$STUB_LOG/served.txt"
exec python3 "$HOME/stub/server.py" "$port"
EOF
cat > "$T/.local/bin/git" <<'EOF'
#!/bin/bash
case "$*" in *clone*) mkdir -p "${@: -1}" ;; *rev-parse*) echo stub ;; esac
exit 0
EOF
cat > "$T/.local/bin/nvidia-smi" <<'EOF'
#!/bin/bash
echo 40000
EOF
cat > "$T/.local/bin/lfs" <<'EOF'
#!/bin/bash
# home usage in KB from $HOME/lfs_kb (default 10 GB), lfs quota -u layout
kb=$(cat "$HOME/lfs_kb" 2>/dev/null || echo 10485760)
printf 'Disk quotas for usr x (uid 1):\n      Filesystem  kbytes   quota   limit   grace   files   quota   limit   grace\n'
printf '      /mnt/evafs %s       0       0       -  1000       0       0       -\n' "$kb"
EOF
cat > "$T/.local/bin/cp" <<EOF
#!/bin/bash
case "\$*" in *"/resume/"*".part"*) sleep "\${STUB_CP_SLEEP:-0}" ;; esac
exec $(command -v cp) "\$@"
EOF
# generate.sbatch: one record + done line per question; STUB_GEN_STOP_AFTER=N
# -> N questions, then waits for USR1 and exits 0 (= the real "interrupted")
cat > "$STUB/generate.sbatch" <<'EOF'
#!/bin/bash
P=$1
echo "gen profile=$MODEL_PROFILE filter=$FILTER out=$OUT raw=$SFT_RAW_OUT tok=$STUDENT_TOKENIZER local=$TASK_LOCAL prompts=$P" >> "$STUB_LOG/gen.txt"
mkdir -p "$OUT"
python3 - "$P" "$OUT" "${STUB_GEN_STOP_AFTER:-}" <<'PY'
import json, sys
from pathlib import Path
p, out, stop = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
qids = [json.loads(l)["question_id"] for l in open(p) if l.strip()]
done = out / "done.jsonl"
have = {json.loads(l)["question_id"] for l in open(done)} if done.exists() else set()
todo = [q for q in qids if q not in have][: int(stop) if stop else None]
n = len(list(out.glob("records-*.jsonl")))
with open(out / f"records-{n:05d}.jsonl", "a") as r, done.open("a") as d:
    for q in todo:
        for role in ("manager", "browser", "synthesizer"):
            r.write(json.dumps({"question_id": q, "role": role}) + "\n")
        d.write(json.dumps({"question_id": q, "status": "ok"}) + "\n")
PY
if [ -n "${STUB_GEN_STOP_AFTER:-}" ]; then
  touch "$STUB_LOG/gen-waiting"; trap 'exit 0' USR1
  for _ in $(seq 120); do sleep 0.5; done; exit 9
fi
exit 0
EOF
cat > "$STUB/fakepy" <<'EOF'
#!/usr/bin/env python3
"""Project-venv python: think_pool, filter, export (with provenance)."""
import hashlib, json, os, signal, sys, time
from pathlib import Path
a = sys.argv[1:]
log = Path(os.environ["STUB_LOG"])
with (log / "py.txt").open("a") as f:
    f.write(" ".join(a) + "\n")
if a[:1] != ["-m"]:
    sys.exit(1)
mod = a[1].rsplit(".", 1)[-1]
def opt(n):
    return a[a.index(n) + 1] if n in a else None
def sets():
    return dict(a[i + 1].split("=", 1) for i, x in enumerate(a) if x == "--set")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
if mod == "profiles":
    sys.exit(1)  # -> stdlib fallback in _profile.sh
if mod == "think_pool":
    src, out = Path(opt("--prompts")), Path(opt("--out"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src.read_text())
    Path(str(out) + ".report.json").write_text(json.dumps({"n": 6, "ids_sha256": "abc"}))
    sys.exit(0)
if mod == "filter":
    s = sets(); g = Path(s["records"].strip("[]")); out = Path(s["out"])
    if os.environ.get("STUB_FILTER_HANG"):
        (log / "filter-running").touch()
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        time.sleep(60); sys.exit(9)
    sys.path.insert(0, os.path.join(os.environ["STUB_SRC"], "src/mas_deepr_eden/sft"))
    from data_ready import file_sha256, records_fingerprint, shard_files
    lines = [l for p in sorted(g.glob("records-*.jsonl")) for l in open(p)]
    out.write_text("".join(lines))
    (g / "filtered.stats.json").write_text(json.dumps({
        "records_fingerprint": records_fingerprint(shard_files(g)), "filter_policy": "step_drop",
        "out_bytes": out.stat().st_size, "out_sha256": file_sha256(out),
        "input_questions": len(lines) // 3, "kept_questions": len(lines) // 3,
        "kept_records": len(lines), "question_yield": 1.0,
        "kept_by_role": {}, "trajectory_rejects": {}, "thinking": s.get("thinking"),
        "tokenizer": s.get("tokenizer")}))
    sys.exit(0)
if mod == "export_llamafactory":
    rec = Path(opt("--records")); out = Path(opt("--out-dir"))
    i = a.index("--exclude-questions") if "--exclude-questions" in a else len(a)
    exc = [Path(p) for p in a[i + 1:] if not p.startswith("--")]
    out.mkdir(parents=True, exist_ok=True)
    think = "" if os.environ.get("STUB_EXPORT_NOTHINK") else "<think>\nplan\n</think>\n\n"
    rows, recs = [], []
    for k in range(int(os.environ.get("STUB_ROWS", "80"))):
        conv = [{"from": "human", "value": "q"},
                {"from": "function_call", "value": think + '{"name": "s"}'},
                {"from": "observation", "value": "r"},
                {"from": "gpt", "value": think + "answer"}]
        rows.append(json.dumps({"conversations": conv, "tools": "T"}))
        recs.append(json.dumps({"question_id": f"q{k}", "n_tokens": 100 + k}))
    (out / "mas_deepr_sft.jsonl").write_text("\n".join(rows) + "\n")
    (out / "mas_deepr_sft.records.jsonl").write_text("\n".join(recs) + "\n")
    info = {"mas_deepr_sft": {"file_name": "mas_deepr_sft.jsonl", "formatting": "sharegpt"}}
    for role in ("manager", "browser", "synthesizer"):
        info[f"mas_deepr_sft_val_{role}"] = {"file_name": f"mas_deepr_sft_val_{role}.jsonl"}
    (out / "dataset_info.json").write_text(json.dumps(info))
    (out / "dataset_stats.json").write_text(json.dumps({
        "inputs": [{"name": rec.name, "sha256": sha(rec)}],
        "exclude_files": [{"name": p.name, "sha256": sha(p)} for p in exc],
        "args": {"template": opt("--template"), "tokenizer": opt("--tokenizer"), "max_tokens": opt("--max-tokens")},
        "mas_deepr_sft": {"export": {"kept": len(rows)}, "records": len(rows), "questions": len(rows) // 3,
                          "by_role": {"manager": 20, "browser": 40, "synthesizer": 20},
                          "by_source": {"2wiki": len(rows)}, "tokens": {"mean": 150}}}))
    sys.exit(0)
if mod == "think_gate":  # the real one: tests/sft/test_think_gate.py (pydantic)
    d = Path(opt("--probe-dir"))
    if (d / "VETO").exists():
        sys.exit(4)
    if (d / "APPROVED").exists():
        print(json.dumps({"decision": "approved-before"})); sys.exit(0)
    rep = json.loads((d / "probe_report.json").read_text())
    ok = rep.get("think_presence_pct", 0) >= 90
    res = {"decision": "approved" if ok else "failed", "reasons": [] if ok else ["think_presence_pct low"],
           "pool_questions": sum(1 for _ in open(opt("--pool"))), "cutoff": int(opt("--cutoff"))}
    (d / ("APPROVED" if ok else "GATE_FAILED.json")).write_text(json.dumps(res))
    print(json.dumps(res)); sys.exit(0 if ok else 3)
if mod in ("preflight", "hf_backup", "wandb_meta"):
    sys.exit(0)
sys.exit(f"fakepy: unexpected {a}")
EOF
cat > "$STUB/lfpython" <<'EOF'
#!/bin/bash
case "$*" in
  *"import torch"*) echo "torch 9.9 cuda 13 transformers 5.17.0 deepspeed 0.20.0" ;;
  *wandb_meta*) echo "SFT_RUN_NAME=sft-test"; echo "WANDB_RUN_ID=abc"; echo "SFT_EVAL_RUN_ID=abc-eval" ;;
  *) exec python3 "$@" ;;
esac
EOF
cat > "$STUB/llamafactory-cli" <<'EOF'
#!/usr/bin/env python3
"""Fake LLaMA-Factory train (as in train_lib_harness.sh), logs the config too."""
import json, os, shutil, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
kv = dict(x.split("=", 1) for x in args[2:] if "=" in x)
kv = {k: v.strip('"') for k, v in kv.items()}
with (Path(os.environ["STUB_LOG"]) / "lf_calls.txt").open("a") as f:
    alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    f.write(f"cfg={args[1]} " + " ".join(args[2:]) + (f" alloc={alloc}" if alloc else "") + "\n")
out = Path(kv["output_dir"]); out.mkdir(parents=True, exist_ok=True)
oom_at = int(os.environ.get("STUB_OOM_AT", "0"))  # main run only, until expandable segments
spe = int(os.environ.get("STUB_SPE", "10"))
# like LLaMA-Factory: max_steps wins, else epochs x steps/epoch (80 rows / 8)
if "max_steps" in kv:
    total = int(kv["max_steps"])
elif "num_train_epochs" in kv:
    total = round(float(kv["num_train_epochs"]) * spe)
else:
    total = int(os.environ.get("STUB_TOTAL", "30"))
save, logn = int(kv.get("save_steps", 10)), int(kv.get("logging_steps", 5))
start = 0
if kv.get("resume_from_checkpoint"):
    start = json.loads((Path(kv["resume_from_checkpoint"]) / "trainer_state.json").read_text())["global_step"]
if kv.get("overwrite_output_dir") == "true":
    (out / "trainer_log.jsonl").unlink(missing_ok=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
def hms(s):
    s = int(s); return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"
for s in range(start + 1, total + 1):
    time.sleep(float(os.environ.get("STUB_STEP_S", "0.2")))
    if oom_at and s == oom_at and "max_steps" not in kv and "expandable_segments" not in alloc:
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", file=sys.stderr)
        sys.exit(1)
    if s % logn == 0:
        with (out / "trainer_log.jsonl").open("a") as f:
            f.write(json.dumps({"current_steps": s, "total_steps": total, "loss": round(2 / (1 + 0.05 * s), 6),
                                "lr": 4e-5 * (1 - s / total), "epoch": s / spe,
                                "elapsed_time": hms((s - start) * 10), "total_tokens": s * 1000}) + "\n")
    if s % save == 0:
        c = out / f"checkpoint-{s}"; c.mkdir()
        (c / "model.safetensors").write_text("w"); (c / "config.json").write_text("{}")
        (c / f"global_step{s}").mkdir()
        (c / "trainer_state.json").write_text(json.dumps({"global_step": s, "epoch": s / spe, "log_history": []}))
        for old in out.glob("checkpoint-*"):
            if old != c:
                shutil.rmtree(old)
(out / "model.safetensors").write_text("final"); (out / "config.json").write_text("{}")
(out / "trainer_state.json").write_text(json.dumps({"global_step": total, "epoch": total / spe, "log_history": []}))
EOF
chmod +x "$T"/.local/bin/* "$STUB"/*

# -- the repo as Eden home has it --------------------------------------------------
export HOME=$T UV_CACHE_DIR=$T/uvc JUDGE_HF_HOME=$T/judge-hf
R=$T/mas-deepr-eden; mkdir -p "$R/runs/data/eval" "$R/runs/gen/v2" "$UV_CACHE_DIR"
python3 - "$R" <<'EOF'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
rows = [{"question_id": f"p{i}", "source": "2wiki", "prompt": f"q{i}", "kind": "short_form"} for i in range(6)]
(r / "runs/data/prompts_v2.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
(r / "runs/gen/v2/filtered.verdicts.jsonl").write_text("")
(r / "runs/data/eval/indomain.jsonl").write_text('{"question_id": "p5"}\n')
EOF
cat > "$STUB/eval_lib.sh" <<'EOF'
EVAL_STOP_FILE=$LOCAL/eval.stop
stopping() { [ -f "$EVAL_STOP_FILE" ]; }
eval_stop() { touch "$EVAL_STOP_FILE"; }
eval_all() {
  echo "eval_all $1 data=$EVAL_DATA_DIR profile=${TASK_PROFILE:-} steps=$(ls "$1/evals" | tr '\n' ' ')" >> "$STUB_LOG/eval.txt"
  if [ -n "${STUB_EVAL_HANG:-}" ]; then touch "$STUB_LOG/eval-running"
    for _ in $(seq 100); do stopping && return 1; sleep 0.2; done; fi
  echo -e "step\tscore\nstep-0\t0.1" > "$1/evals/SUMMARY.tsv"
  return "${STUB_EVAL_RC:-0}"
}
EOF
cat > "$STUB/mas_env.sh" <<'EOF'
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv; PY=$STUB_PY
EOF
export STUB_PY=$STUB/fakepy

task() {  # task SCRIPT LOG [VAR=value...]: a fresh task process, as a worker starts it
  local script=$1 log=$2; shift 2
  ( export TASK_LOCAL=/tmp/$USER-s8h$$-$RANDOM CODE=$SRC CODE_SHA=harness CUDA_VISIBLE_DEVICES=0,1
    for kv in "$@"; do export "${kv?}"; done
    exec bash "$SRC/jobs/sft/$script" ) > "$T/$log" 2>&1
}
task_bg() {  # same, in the background; pid in TASK_PID
  local script=$1 log=$2; shift 2
  ( export TASK_LOCAL=/tmp/$USER-s8h$$-$RANDOM CODE=$SRC CODE_SHA=harness CUDA_VISIBLE_DEVICES=0,1
    for kv in "$@"; do export "${kv?}"; done
    exec bash "$SRC/jobs/sft/$script" ) > "$T/$log" 2>&1 &
  TASK_PID=$!
}
waitfor() { for _ in $(seq 100); do [ -e "$1" ] && return 0; sleep 0.2; done; return 1; }
GEN=(GEN_SBATCH=$STUB/generate.sbatch TASK_PROFILE=qwen3-235b-think MIN_ROWS=10)
G=$R/runs/gen/v3-think; D=$R/runs/data/sft-8b-think; P=$R/runs/data/prompts_think.jsonl

# == gen_task ======================================================================
GD=$R/runs/probes/teacher-think; mkdir -p "$GD"; EV=$R/runs/sft/qwen3-8b-think/events.log
# G0. Gate B: VETO blocks; a failing probe report refuses; neither generates
touch "$GD/VETO"; echo '{"think_presence_pct": 100}' > "$GD/probe_report.json"
task gen_task.sh g0a.log "${GEN[@]}"; RC=$?
check "G0: VETO -> rc 2, no generation, no APPROVED" bash -c "[ $RC -eq 2 ] && [ ! -s $STUB_LOG/gen.txt ] && [ ! -e $GD/APPROVED ] && grep -q 'VETO' $EV"
check "G0: pool built from all v2-kept questions (in-domain excluded)" bash -c "[ -s $P.report.json ] && grep -q 'think_pool .*--all-kept' $STUB_LOG/py.txt && grep -q 'exclude $R/runs/data/eval/indomain.jsonl' $STUB_LOG/py.txt"
rm "$GD/VETO"; echo '{"think_presence_pct": 10}' > "$GD/probe_report.json"
task gen_task.sh g0b.log "${GEN[@]}"; RC=$?
check "G0: failing probe -> rc 2, GATE_FAILED.json, no APPROVED, no generation" bash -c "[ $RC -eq 2 ] && [ -s $GD/GATE_FAILED.json ] && [ ! -e $GD/APPROVED ] && [ ! -s $STUB_LOG/gen.txt ]"
check "G0: gate got the pool + cutoff 20480; event says FAILED" bash -c "grep -q 'think_gate --probe-dir $GD --pool $P --cutoff 20480 --max-tokens 8192' $STUB_LOG/py.txt && grep -q 'Gate B FAILED' $EV"
echo '{"think_presence_pct": 100}' > "$GD/probe_report.json"; rm "$GD/GATE_FAILED.json"

# G1. gate passes -> APPROVED; time too short for the teacher -> 75 before anything heavy
task gen_task.sh g1.log "${GEN[@]}" TASK_DEADLINE=$(( $(date +%s) + 600 )); RC=$?
check "G1: gate auto-approves (APPROVED + event)" bash -c "[ -s $GD/APPROVED ] && grep -q 'Gate B auto-APPROVED' $EV"
check "G1: rc 75, generation not started" bash -c "[ $RC -eq 75 ] && [ ! -s $STUB_LOG/gen.txt ]"
check "G1: says why" grep -q "generation next time" "$T/g1.log"

# G2. USR1 during generation -> 75; POOL_SHA pinned; generation half done
N_GATE=$(grep -c think_gate "$STUB_LOG/py.txt")
task_bg gen_task.sh g2.log "${GEN[@]}" STUB_GEN_STOP_AFTER=3
waitfor "$STUB_LOG/gen-waiting"; kill -USR1 "$TASK_PID"; wait "$TASK_PID"; RC=$?
check "G2: rc 75 after USR1" [ "$RC" -eq 75 ]
check "G2: generate.sbatch with the teacher profile, FILTER=0, Qwen3-8B tokens, same LOCAL" \
  grep -q "gen profile=qwen3-235b-think filter=0 out=$G raw=$R/runs/data/sft-8b-think-raw tok=Qwen/Qwen3-8B local=/tmp/$USER-s8h$$-" "$STUB_LOG/gen.txt"
check "G2: POOL_SHA pinned" test -s "$G/POOL_SHA"
check "G2: 3 of 6 questions done" [ "$(wc -l < "$G/done.jsonl")" -eq 3 ]
check "G2: no filter yet" bash -c "! grep -q sft.filter $STUB_LOG/py.txt"
check "G2: approved before -> gate not re-run" bash -c "[ \$(grep -c think_gate $STUB_LOG/py.txt) -eq $N_GATE ] && grep -q 'Gate B: approved before' $T/g2.log"

# G3. pool edited after generation began -> refuse (rc 2)
cp "$P" "$T/pool.bak"; echo '{"question_id":"x","source":"2wiki","prompt":"x","kind":"short_form"}' >> "$P"
task gen_task.sh g3.log "${GEN[@]}"; RC=$?
check "G3: changed pool -> rc 2" bash -c "[ $RC -eq 2 ] && grep -q 'pool changed' $T/g3.log"
cp "$T/pool.bak" "$P"

# G4. USR1 during the judge filter -> 75, judge server gone
rm -f "$STUB_LOG/gen-waiting"
task_bg gen_task.sh g4.log "${GEN[@]}" STUB_FILTER_HANG=1
waitfor "$STUB_LOG/filter-running"; sleep 0.5; kill -USR1 "$TASK_PID"; wait "$TASK_PID"; RC=$?
check "G4: generation finished first (6 done)" [ "$(wc -l < "$G/done.jsonl")" -eq 6 ]
check "G4: judge served on GPU 0, node-local weights" grep -q "^openai/gpt-oss-120b gpu=0 hf=$JUDGE_HF_HOME" "$STUB_LOG/served.txt"
check "G4: filter with Qwen3-8B tokens, cutoff 20480, thinking" \
  grep -q "sft.filter .*max_tokens=20480 --set tokenizer=Qwen/Qwen3-8B --set thinking=true" "$STUB_LOG/py.txt"
check "G4: rc 75 after USR1 in the filter" [ "$RC" -eq 75 ]
sleep 1
check "G4: no judge server / filter left" bash -c "! pgrep -f '$STUB/[s]erver.py' > /dev/null && ! pgrep -f '[s]ft.filter' > /dev/null"
check "G4: no EXPORT_DONE" test ! -e "$G/EXPORT_DONE"

# G5. export without <think> -> checks fail (rc 1), no EXPORT_DONE
task gen_task.sh g5.log "${GEN[@]}" STUB_EXPORT_NOTHINK=1; RC=$?
check "G5: rc 1 + EXPORT_CHECK_FAILED" bash -c "[ $RC -eq 1 ] && [ -s $G/EXPORT_CHECK_FAILED.json ] && [ ! -e $G/EXPORT_DONE ]"
check "G5: reason: no <think>" grep -q "carry <think>" "$G/EXPORT_CHECK_FAILED.json"
check "G5: export template qwen3, Qwen3-8B, 20480, in-domain excluded" \
  grep -q "export_llamafactory --records $G/filtered.jsonl --out-dir $D --max-tokens 20480 --template qwen3 --tokenizer Qwen/Qwen3-8B --val-fraction 0.05 --exclude-questions $R/runs/data/eval/indomain.jsonl" "$STUB_LOG/py.txt"

# G6. a fresh export -> EXPORT_DONE (no new generation, no new filter)
rm -f "$D/dataset_stats.json"; : > "$STUB_LOG/gen.txt"; N_FILTER=$(grep -c 'sft.filter' "$STUB_LOG/py.txt")
task gen_task.sh g6.log "${GEN[@]}"; RC=$?
check "G6: rc 0 + EXPORT_DONE" bash -c "[ $RC -eq 0 ] && [ -s $G/EXPORT_DONE ] && [ ! -e $G/EXPORT_CHECK_FAILED.json ]"
check "G6: no generation, no second filter" bash -c "[ ! -s $STUB_LOG/gen.txt ] && [ \$(grep -c 'sft.filter' $STUB_LOG/py.txt) -eq $N_FILTER ]"
check "G6: EXPORT_DONE content" python3 -c "
import json,sys; d=json.load(open('$G/EXPORT_DONE'))
sys.exit(0 if d['think_share_of_assistant_turns']==1.0 and d['export']['records']==80 and d['pool']['file']=='$P' and not d['problems'] else 1)"
check "G6: events in the run's events.log" bash -c "grep -q 'generation complete' $R/runs/sft/qwen3-8b-think/events.log && grep -q EXPORT_DONE $R/runs/sft/qwen3-8b-think/events.log"
task gen_task.sh g6b.log "${GEN[@]}"; RC=$?
check "G6: rerun after EXPORT_DONE -> rc 0 at once" bash -c "[ $RC -eq 0 ] && grep -q 'EXPORT_DONE already' $T/g6b.log"

# G7. GEN_LIMIT=4: only the first 4 pool questions; EXPORT_DONE names that pool
G7=$R/runs/gen/v3-lim; D7=$R/runs/data/sft-lim
task gen_task.sh g7.log "${GEN[@]}" GEN_LIMIT=4 OUT=runs/gen/v3-lim SFT_OUT=runs/data/sft-lim RUN=lim; RC=$?
check "G7: rc 0, 4 questions generated" bash -c "[ $RC -eq 0 ] && [ \$(wc -l < $G7/done.jsonl) -eq 4 ]"
check "G7: EXPORT_DONE names the cut pool" grep -q "prompts_think.first-4.jsonl" "$G7/EXPORT_DONE"

# == train_task ====================================================================
TR=(TASK_PROFILE=qwen3-8b-think GLOBAL_BATCH=8 WATCH_S=1 CKPT_QUIET_S=1 AB_TIMEOUT_S=60
    MIRROR_EVERY_S=0 STUB_CP_SLEEP=1 STUB_STEP_S=0.6 NODE_OUT=$T/node/qwen3-8b-think)
H=$R/runs/sft/qwen3-8b-think
# T1. no profile -> refuse (the 4B defaults would train)
task train_task.sh t1.log; RC=$?
check "T1: no profile -> rc 2" [ "$RC" -eq 2 ]
# T2. full run: 8B-think config, A/B z3/z2 only, 5 epochs, epochs 1+3 exported, home copy <= 1
: > "$STUB_LOG/lf_calls.txt"
( mx=0; while [ ! -e "$T/stop-sampler" ]; do
    n=$(ls -d "$H"/resume/checkpoint-* 2>/dev/null | wc -l); [ "$n" -gt "$mx" ] && mx=$n
    echo "$mx" > "$T/resume-max"; sleep 0.1; done ) &
SAMPLER=$!
task train_task.sh t2.log "${TR[@]}"; RC=$?
touch "$T/stop-sampler"; wait "$SAMPLER" 2>/dev/null
check "T2: rc 0 + TRAIN_DONE" bash -c "[ $RC -eq 0 ] && [ -f $H/TRAIN_DONE ]"
check "T2: 8B-think LLaMA-Factory config" grep -q "^cfg=$SRC/sft/configs/qwen3-8b-think-sft.yaml " "$STUB_LOG/lf_calls.txt"
check "T2: A/B ran z3 + z2, never z1" bash -c "grep -q run_name=ab-z3 $STUB_LOG/lf_calls.txt && grep -q run_name=ab-z2 $STUB_LOG/lf_calls.txt && ! grep -q run_name=ab-z1 $STUB_LOG/lf_calls.txt"
check "T2: num_train_epochs=5 on the main run" bash -c "grep -v run_name=ab- $STUB_LOG/lf_calls.txt | grep -q 'num_train_epochs=5'"
check "T2: dataset = the 8B-think export" grep -q "dataset_dir=$D " "$STUB_LOG/lf_calls.txt"
check "T2: epochs 1, 3 + final exported" bash -c "[ -f $H/evals/epoch-1 ] && [ -f $H/evals/epoch-3 ] && [ ! -e $H/evals/epoch-2 ] && [ -f $H/evals/step-50/READY ]"
check "T2: home checkpoint dropped before the final export" bash -c "grep -n 'deleted before the final export' $H/events.log | head -1 | cut -d: -f1 > $T/t2-del; grep -n 'exported qwen3-8b-think -> evals/step-50' $H/events.log | head -1 | cut -d: -f1 > $T/t2-exp; [ -s $T/t2-del ] && [ \$(cat $T/t2-del) -lt \$(cat $T/t2-exp) ]"
check "T2: no full checkpoint left in home after TRAIN_DONE" bash -c "! ls -d $H/resume/checkpoint-* 2>/dev/null | grep -q ."
check "T2: home copies made" grep -q "home copy of checkpoint" "$H/events.log"
check "T2: replace mode: never 2 home checkpoints at once" [ "$(cat "$T/resume-max")" -le 1 ]
check "T2: plan from the data (8 rows/update)" grep -q "PLAN_GLOBAL_BATCH=8" "$H/train_plan.env"
# T3. after TRAIN_DONE -> rc 0, no training
: > "$STUB_LOG/lf_calls.txt"; task train_task.sh t3.log "${TR[@]}"; RC=$?
check "T3: TRAIN_DONE -> rc 0, nothing run" bash -c "[ $RC -eq 0 ] && [ ! -s $STUB_LOG/lf_calls.txt ]"
# T4. USR1 mid-training -> 75; the next attempt resumes and finishes (GEN_LIMIT pool via EXPORT_DONE)
H4=$R/runs/sft/lim
TR4=(TASK_PROFILE=qwen3-8b-think GLOBAL_BATCH=8 WATCH_S=1 CKPT_QUIET_S=1 AB=0 RESUME_TEST=0
     MIRROR_EVERY_S=0 RUN=lim DATA_DIR=runs/data/sft-lim GEN_DIR=runs/gen/v3-lim NODE_OUT=$T/node/lim STUB_STEP_S=0.4)
task_bg train_task.sh t4.log "${TR4[@]}"
waitfor "$T/node/lim/checkpoint-10/trainer_state.json"; sleep 1.5; kill -USR1 "$TASK_PID"; wait "$TASK_PID"; RC=$?
check "T4: rc 75 after USR1, not done" bash -c "[ $RC -eq 75 ] && [ ! -f $H4/TRAIN_DONE ]"
check "T4: data check used the GEN_LIMIT pool (no 'generation incomplete')" bash -c "grep -q 'prompts=$R/runs/data/prompts_think.first-4.jsonl' $T/t4.log && ! grep -q 'generation incomplete' $H4/events.log"
check "T4: no LF left" bash -c "! pgrep -f '[l]lamafactory-cli train .*output_dir=$T/node/lim' > /dev/null"
task train_task.sh t4b.log "${TR4[@]}" STUB_STEP_S=0.05; RC=$?
check "T4: next attempt resumed and finished" bash -c "[ $RC -eq 0 ] && [ -f $H4/TRAIN_DONE ] && grep -q 'resume_from_checkpoint=$T/node/lim/checkpoint-' $STUB_LOG/lf_calls.txt"
# T5. TRAIN_FAILED -> rc 1 (needs a human)
mkdir -p "$R/runs/sft/bad"; echo "nan loss" > "$R/runs/sft/bad/TRAIN_FAILED"
task train_task.sh t5.log TASK_PROFILE=qwen3-8b-think RUN=bad; RC=$?
check "T5: TRAIN_FAILED -> rc 1" bash -c "[ $RC -eq 1 ] && grep -q 'nan loss' $T/t5.log"
# T6. AB_ONLY (memory check): data + env + A/B (with stress rows), AB_DONE, no training
: > "$STUB_LOG/lf_calls.txt"; H6=$R/runs/sft/memck
TR6=(TASK_PROFILE=qwen3-8b-think GLOBAL_BATCH=8 WATCH_S=1 AB_TIMEOUT_S=60 RUN=memck DATA_CHECK=0
     DATA_DIR=runs/data/sft-8b-think AB_ONLY=1 AB_STRESS_TOKENS=1000 NODE_OUT=$T/node/memck)
task train_task.sh t6.log "${TR6[@]}"; RC=$?
check "T6: rc 0 + AB_DONE + zero.env, no TRAIN_DONE" bash -c "[ $RC -eq 0 ] && [ -f $H6/AB_DONE ] && [ -s $H6/zero.env ] && [ ! -e $H6/TRAIN_DONE ]"
check "T6: A/B z3 + z2 ran, no main training" bash -c "grep -q run_name=ab-z3 $STUB_LOG/lf_calls.txt && grep -q run_name=ab-z2 $STUB_LOG/lf_calls.txt && ! grep -v run_name=ab- $STUB_LOG/lf_calls.txt | grep -q ."
check "T6: 2 stress rows >= 1000 tokens in the A/B data" python3 -c "
import json,sys; d=json.load(open('$H6/zero_ab_data.json'))
sys.exit(0 if d['stress_rows']==2 and min(d['stress_tokens_est'])>=1000 and d['rows']==66 else 1)"
check "T6: A/B data logged in events" grep -q 'A/B data: {.*"stress_rows": 2' "$H6/events.log"
: > "$STUB_LOG/lf_calls.txt"; task train_task.sh t6b.log "${TR6[@]}"; RC=$?
check "T6: rerun -> rc 0 at once, nothing run" bash -c "[ $RC -eq 0 ] && grep -q 'AB_DONE already' $T/t6b.log && [ ! -s $STUB_LOG/lf_calls.txt ]"
# T7. home quota near the hard limit: exports first. Copy mode; once the first home
# checkpoint copy exists, usage jumps to 215 GB: the next export deletes that copy
# to make room, later copies are skipped, training + all exports still finish.
H7=$R/runs/sft/quota; rm -f "$T/lfs_kb"
( while [ ! -e "$T/stop-q" ]; do
    compgen -G "$H7/resume/checkpoint-*/COMPLETE" > /dev/null && { echo 225443840 > "$T/lfs_kb"; break; }
    sleep 0.1; done ) &
QS=$!
task train_task.sh t7.log TASK_PROFILE=qwen3-8b-think GLOBAL_BATCH=8 WATCH_S=1 CKPT_QUIET_S=1 AB=0 RESUME_TEST=0 \
  RUN=quota MIRROR_MODE=copy MIRROR_EVERY_S=0 STUB_STEP_S=0.3 DATA_CHECK=0 DATA_DIR=runs/data/sft-8b-think \
  NODE_OUT=$T/node/quota; RC=$?
touch "$T/stop-q"; wait "$QS" 2>/dev/null; rm -f "$T/lfs_kb"
check "T7: rc 0 + TRAIN_DONE under quota pressure" bash -c "[ $RC -eq 0 ] && [ -f $H7/TRAIN_DONE ]"
check "T7: home copy deleted to make room for an export" grep -q "home quota: home checkpoint copy deleted to make room for the step-" "$H7/events.log"
check "T7: later home copies skipped" grep -q "home quota: no home copy of checkpoint-" "$H7/events.log"
check "T7: epochs 1, 3 + final exported" bash -c "[ -f $H7/evals/epoch-1 ] && [ -f $H7/evals/epoch-3 ] && [ -f $H7/evals/step-50/READY ]"
check "T7: no export failed" bash -c "! grep -q 'export step-.* FAILED' $H7/events.log"
# T8. CUDA OOM mid-training -> rc != 0 + alloc.env; the retry resumes with expandable segments
H8=$R/runs/sft/oom; : > "$STUB_LOG/lf_calls.txt"
TR8=(TASK_PROFILE=qwen3-8b-think GLOBAL_BATCH=8 WATCH_S=1 CKPT_QUIET_S=1 AB=0 RESUME_TEST=0 RUN=oom
     MIRROR_EVERY_S=0 STUB_STEP_S=0.1 DATA_CHECK=0 DATA_DIR=runs/data/sft-8b-think NODE_OUT=$T/node/oom STUB_OOM_AT=23)
task train_task.sh t8.log "${TR8[@]}"; RC=$?
check "T8: OOM -> rc != 0 (retry), not TRAIN_FAILED" bash -c "[ $RC -ne 0 ] && [ $RC -ne 75 ] && [ ! -e $H8/TRAIN_FAILED ] && [ ! -e $H8/TRAIN_DONE ]"
check "T8: alloc.env = expandable segments + event" bash -c "grep -qx 'expandable_segments:True' $H8/alloc.env && grep -q 'CUDA OOM: next attempt resumes with' $H8/events.log"
task train_task.sh t8b.log "${TR8[@]}"; RC=$?
check "T8: retry resumed with expandable segments and finished" bash -c "[ $RC -eq 0 ] && [ -f $H8/TRAIN_DONE ] && grep 'resume_from_checkpoint=$T/node/oom/checkpoint-20' $STUB_LOG/lf_calls.txt | grep -q 'alloc=expandable_segments:True'"
check "T8: first attempt ran without the setting" bash -c "head -1 $STUB_LOG/lf_calls.txt | grep -vq 'alloc='"

# == filter_early (user decision 2026-12-28 #4) ======================================
# F1. finished questions only, complete lines only; scores -> the early cache, seeded
# by the main + declared extra caches; marker. F2. main filter finished -> no-op.
GF=$R/runs/gen/fe; XF=$R/runs/gen/fe-x; mkdir -p "$GF" "$XF"
echo '{"question_id":"q1"}' > "$GF/done.jsonl"
printf '{"question_id":"q1","record_id":"a"}\n{"question_id":"q2","record_id":"b"}\n{"question_id":"q1","rec' > "$GF/records-00000.jsonl"
echo '{"key":"k"}' > "$XF/filtered.cache.jsonl"; echo "runs/data/px.jsonl:runs/gen/fe-x" > "$GF/extra_candidates.txt"
: > "$STUB_LOG/py.txt"
task filter_early.sh f1.log TASK_PROFILE=qwen3-235b-think OUT=runs/gen/fe; RC=$?
check "F1: rc 0 + FILTER_EARLY_DONE" bash -c "[ $RC -eq 0 ] && [ -s $GF/FILTER_EARLY_DONE ]"
check "F1: snapshot = 1 finished question, 1 record" grep -q '"questions": 1, "records": 1' "$GF/FILTER_EARLY_DONE"
check "F1: filter -> early cache, extra cache as seed" grep -q "sft.filter .*records=\[.*/early/records\] .*cache_out=$GF/filtered.early.cache.jsonl .*cache_seed=\[$XF/filtered.cache.jsonl\]" "$STUB_LOG/py.txt"
echo '{"filter_policy": "step_drop"}' > "$GF/filtered.stats.json"; rm -f "$GF/FILTER_EARLY_DONE"; : > "$STUB_LOG/py.txt"
task filter_early.sh f2.log TASK_PROFILE=qwen3-235b-think OUT=runs/gen/fe; RC=$?
check "F2: main filter done -> rc 0, no filter run" bash -c "[ $RC -eq 0 ] && [ -s $GF/FILTER_EARLY_DONE ] && ! grep -q sft.filter $STUB_LOG/py.txt"

# == track_eval_task ================================================================
EV=(TASK_PROFILE=qwen3-8b-think MAS_ENV_SH=$STUB/mas_env.sh EVAL_LIB_SH=$STUB/eval_lib.sh)
# E1. evaluates the run with its own validation data; base model as step-0; EVALS_DONE
task track_eval_task.sh e1.log "${EV[@]}"; RC=$?
check "E1: rc 0 + EVALS_DONE" bash -c "[ $RC -eq 0 ] && [ -s $H/evals/EVALS_DONE ]"
check "E1: step-0 = base Qwen3-8B" grep -qx "Qwen/Qwen3-8B" "$H/evals/step-0/MODEL_ID"
check "E1: eval_all on the run, its val data, the profile" grep -q "eval_all $H data=$D profile=qwen3-8b-think steps=.*step-0.*step-50" "$STUB_LOG/eval.txt"
# E2. eval_all incomplete -> rc 1, no marker
task track_eval_task.sh e2.log "${EV[@]}" RUN=lim DATA_DIR=runs/data/sft-lim STUB_EVAL_RC=1; RC=$?
check "E2: rc 1, no EVALS_DONE" bash -c "[ $RC -eq 1 ] && [ ! -e $H4/evals/EVALS_DONE ]"
# E3. USR1 -> eval_stop -> 75
task_bg track_eval_task.sh e3.log "${EV[@]}" RUN=lim DATA_DIR=runs/data/sft-lim STUB_EVAL_HANG=1
waitfor "$STUB_LOG/eval-running"; kill -USR1 "$TASK_PID"; wait "$TASK_PID"; RC=$?
check "E3: rc 75 after USR1, no marker" bash -c "[ $RC -eq 75 ] && [ ! -e $H4/evals/EVALS_DONE ]"
# E4. SELECT_FINAL=1: after EVALS_DONE, FINAL_MODEL = better of epoch 3 / final step
HS=$R/runs/sft/sel
for s in 0 30 50; do mkdir -p "$HS/evals/step-$s"; touch "$HS/evals/step-$s/READY"; done
echo 30 > "$HS/evals/epoch-3"
echo '{"eval/frames/short/acc": 0.6, "graded/research_qa/long/score": 0.5}' > "$HS/evals/step-30/graded.json"
echo '{"eval/frames/short/acc": 0.4, "graded/research_qa/long/score": 0.5}' > "$HS/evals/step-50/graded.json"
task track_eval_task.sh e4.log "${EV[@]}" RUN=sel SELECT_FINAL=1; RC=$?
check "E4: rc 0, FINAL_MODEL = epoch-3 step" bash -c "[ $RC -eq 0 ] && [ \"\$(cat $HS/FINAL_MODEL)\" = runs/sft/sel/evals/step-30 ]"
check "E4: decision report + KEEP" bash -c "grep -q '\"chosen\": \"epoch-3\"' $HS/FINAL_MODEL.json && [ -f $HS/evals/step-30/KEEP ]"

sleep 1
LEFT=$(pgrep -af "$STUB/[s]erver.py|[l]lamafactory-cli train .*output_dir=$T/|[s]ft.filter")
[ -n "$LEFT" ] && echo "left over: $LEFT"
check "no stub servers / LF / filter left" [ -z "$LEFT" ]
echo "---"; [ "$FAILS" -eq 0 ] && echo "ALL OK" || { echo "$FAILS FAILED"; for f in "$T"/*.log; do echo "== $f"; tail -12 "$f"; done; }
exit "$FAILS"
