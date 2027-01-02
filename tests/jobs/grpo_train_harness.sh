#!/bin/bash
# Exercises jobs/grpo/train_grpo.sh (production GRPO W4 task) end to end with
# stubs: two "nodes" (rank 0/1, own NODE_OUT and TASK_LOCAL) on one machine.
# Real code: train_grpo.sh, _common.sh, _profile.sh (stdlib path), _mas_env.sh,
# grpo_lib.sh (lock, MCP watchdog, restore/mirror, eval export).
# Stubs: uv (venv + pip), git, nvidia-smi, vLLM (tiny HTTP server),
# accelerate -> fake trainer (checkpoints, STOP file, resume, TRAIN_DONE),
# venv python (MCP server = sleep, preflight = ok).
# Needs Linux bash >= 4.3, python3, curl, flock; no GPU, no network.
# Run: bash tests/jobs/grpo_train_harness.sh
set -uo pipefail
unset HF_TOKEN HF_BACKUP_REPO WANDB_API_KEY CODE_REV TASK_PROFILE MODEL_PROFILE
SRC=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/grpo-harness.XXXXXX")
export USER=${USER:-t} HOME=$T UV_CACHE_DIR=$T/uvc CODE=$SRC
export STUB_LOG=$T/stublog GRPO_MCP_BOOT_S=1 GRPO_WATCHDOG_POLL_S=5 LOCK_BEAT_S=5
# home quota (lfs) faked: plenty of room unless a test says otherwise
echo 1000000 > "$T/homefree"; export GRPO_FAKE_HOME_FREE_MB=$T/homefree
trap 'pkill -f "$T/stub/" 2>/dev/null; rm -rf "$T"' EXIT
FAILS=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local msg=$1; shift; if "$@"; then ok "$msg"; else bad "$msg"; fi; }

# -- stubs ----------------------------------------------------------------------
STUB=$T/stub
mkdir -p "$STUB" "$STUB_LOG" "$T/.local/bin"
cat > "$STUB/server.py" <<'EOF'
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers()
        self.wfile.write(b"{}")
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
EOF
cat > "$STUB/fakepy" <<'EOF'
#!/bin/bash
case "$*" in
  *run_mcp_server.py*) exec python3 -c "import time; time.sleep(3600)" "mcp-stub-$HOME" ;;
  *mas_deepr_eden.sft.preflight*) exit 0 ;;
  *mas_deepr_eden.sft.hf_backup*) echo "hf $*" >> "$STUB_LOG/hf.txt"; exit 0 ;;
  *"import trl, vllm"*) echo "trl 1.20.0 vllm 0.34.0"; exit 0 ;;
  *"offload_params=True"*) printf 'fsdp_version: 2\nfsdp_offload_params: true\n'; exit 0 ;;
  *"offload_params=False"*) printf 'fsdp_version: 2\nfsdp_offload_params: false\n'; exit 0 ;;
esac
exec python3 "$@"
EOF
cat > "$STUB/vllm" <<'EOF'
#!/bin/bash
if [ "$*" = "serve --help=all" ]; then
  [ "${STUB_VLLM_NO_MASK:-0}" = 1 ] || echo "  --return-sampling-mask"
  exit 0
fi
args=("$@"); port=""
for ((i = 0; i < ${#args[@]}; i++)); do [ "${args[$i]}" = --port ] && port=${args[$((i + 1))]}; done
echo "gpu=${CUDA_VISIBLE_DEVICES:-} args=$*" >> "$STUB_LOG/served.txt"
[ -n "${STUB_VLLM_DIE_S:-}" ] && exec timeout "$STUB_VLLM_DIE_S" python3 "$HOME/stub/server.py" "$port"
exec python3 "$HOME/stub/server.py" "$port"
EOF
cat > "$STUB/accelerate" <<'EOF'
#!/bin/bash
echo "accelerate $* alloc=${PYTORCH_CUDA_ALLOC_CONF:-unset}" >> "$STUB_LOG/accelerate.txt"
exec python3 "$HOME/stub/trainer.py"
EOF
cat > "$STUB/trainer.py" <<'EOF'
import json, os, shutil, sys, time
from pathlib import Path
out = Path(os.environ["GRPO_OUT_DIR"]); stop = Path(os.environ["GRPO_STOP_FILE"])
max_steps = int(os.environ["GRPO_MAX_STEPS"])
save_steps = int(os.environ.get("GRPO_SAVE_STEPS", "10"))
fail_at = int(os.environ.get("STUB_TRAIN_FAIL_AT", "0"))
step_s = float(os.environ.get("STUB_STEP_S", "0.2"))
log = Path(os.environ["STUB_LOG"]) / "train.txt"
def complete(c): return (c / "trainer_state.json").exists() and (c / "rollout_state.json").exists()
steps = sorted(int(p.name[11:]) for p in out.glob("checkpoint-*") if p.name[11:].isdigit() and complete(p))
start = steps[-1] if steps else 0
def note(s):
    with log.open("a") as f: f.write(s + "\n")
seg = os.environ.get("GRPO_SEGMENT_FROM", "")
if start == 0 and seg:  # trl_train.segment_position: the export's step
    start = int((Path(seg) / "READY").read_text().split()[0])
note(f"seg={seg or '-'}")
note(f"start={start} out={out} url={os.environ.get('GRPO_VLLM_URL')} model={os.environ['GRPO_MODEL']} "
     f"profile={os.environ.get('GRPO_PROFILE')} ctx={os.environ.get('MAS_CONTEXT_WINDOW_TOKENS')} "
     f"mcp={os.environ.get('MAS_MCP_SERVER_URL', '')[:16]} gpus={os.environ.get('CUDA_VISIBLE_DEVICES')} "
     f"mode={os.environ.get('GRPO_MEMORY_MODE')} nl={os.environ.get('GRPO_N_LEARNERS')}")
def save(step):
    c = out / f"checkpoint-{step}"; c.mkdir(parents=True, exist_ok=True)
    (c / "model.safetensors").write_text(f"w{step}"); (c / "config.json").write_text("{}")
    (c / "rollout_state.json").write_text(json.dumps({"prompt_index": step * 4}))
    (c / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    for old in sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name[11:]))[:-2]:
        shutil.rmtree(old)
step = start
while step < max_steps:
    time.sleep(step_s); step += 1
    if fail_at and step >= fail_at:
        note(f"failed={step}"); sys.exit(1)
    (out / "status.json").write_text(json.dumps({"step": step}))
    with (out / "groups.jsonl").open("a") as g: g.write(json.dumps({"group": step}) + "\n")
    if step % save_steps == 0:
        save(step)
        every = int(os.environ.get("GRPO_EVAL_EVERY", "0"))
        if every and step % every == 0:
            e = out / "eval-export" / f"step-{step}"; e.mkdir(parents=True, exist_ok=True)
            (e / "model-00001-of-00001.safetensors").write_text(f"bf16-{step}")
            (e / "config.json").write_text("{}"); (e / "READY").write_text(str(step))
    if stop.exists():
        if step % save_steps: save(step)
        note(f"stopped={step}"); sys.exit(75)
(out / "final_model").mkdir(exist_ok=True)
(out / "final_model" / "model.safetensors").write_text("final")
(out / "final_model" / "READY").write_text(str(step))
(out / "TRAIN_DONE").write_text(json.dumps({"step": step}))
note(f"done={step}"); sys.exit(0)
EOF
cat > "$T/.local/bin/uv" <<'EOF'
#!/bin/bash
echo "uv $*" >> "$STUB_LOG/uv.txt"
case "$1 ${2:-}" in
  "sync --frozen") mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"; cp "$HOME/stub/fakepy" "$UV_PROJECT_ENVIRONMENT/bin/python"; exit 0 ;;
  "pip install") prev=""; d=""
    for a in "$@"; do [ "$prev" = --python ] && d=$(dirname "$a"); prev=$a; done
    [ -n "$d" ] || exit 3
    cp "$HOME/stub/vllm" "$HOME/stub/accelerate" "$d/"; exit 0 ;;
esac
exit 0
EOF
cat > "$T/.local/bin/git" <<'EOF'
#!/bin/bash
case "$*" in *clone*) mkdir -p "${@: -1}" ;; esac
exit 0
EOF
printf '#!/bin/bash\nexit 0\n' > "$T/.local/bin/nvidia-smi"
chmod +x "$STUB"/* "$T/.local/bin"/*

# -- fixtures -------------------------------------------------------------------
R=$T/mas-deepr-eden
mkdir -p "$R/runs/data/rl"
P=$R/runs/data/rl/rl_prompts_stage1.jsonl
echo '{"question_id":"q1","source":"musique","prompt":"q?","kind":"short_form","answer":"a"}' > "$P"
JOB=100
run_pair() {  # run_pair TAG [ENV...]: both ranks; sets RC0 RC1
  local tag=$1; shift
  JOB=$((JOB + 1))
  for r in 0 1; do
    env SLURM_JOB_ID=$JOB TASK_NODE_RANK=$r TASK_NNODES=2 TASK_ATTEMPT=1 \
      TASK_LOCAL="$T/local$r-$JOB" NODE_OUT="${NODE_DIR[$r]}" \
      GRPO_RUN=grpo-h GRPO_MODEL=Qwen/Qwen3-8B GRPO_PROMPTS="$P" \
      GRPO_MAX_STEPS="${MAXS:-4}" GRPO_SAVE_STEPS=2 GRPO_MIRROR_S=1 GRPO_TMP_NEED_GB=0 "$@" \
      bash "$SRC/jobs/grpo/train_grpo.sh" > "$T/$tag.$r.log" 2>&1 &
    PID[$r]=$!
  done
}
wait_pair() { wait "${PID[0]}"; RC0=$?; wait "${PID[1]}"; RC1=$?; }
run_single() {  # run_single TAG [ENV...]: one W2 node (2 GPUs); sets SPID
  local tag=$1; shift
  JOB=$((JOB + 1))
  env SLURM_JOB_ID=$JOB TASK_NODE_RANK=0 TASK_NNODES=1 TASK_ATTEMPT=1 CUDA_VISIBLE_DEVICES=0,1 \
    TASK_LOCAL="$T/local-s-$JOB" NODE_OUT="$T/nodeS" \
    GRPO_RUN=grpo-h GRPO_MODEL=Qwen/Qwen3-8B GRPO_PROMPTS="$P" \
    GRPO_MAX_STEPS="${MAXS:-4}" GRPO_SAVE_STEPS=2 GRPO_MIRROR_S=1 GRPO_TMP_NEED_GB=0 "$@" \
    bash "$SRC/jobs/grpo/train_grpo.sh" > "$T/$tag.log" 2>&1 &
  SPID=$!
}
H=$R/runs/grpo/grpo-h
NODE_DIR=("$T/nodeA" "$T/nodeB")

# 1. fresh run: tie -> rank 1 learns; vLLM flags; DONE; eval export; home mirror
run_pair t1; wait_pair
check "1: both ranks rc 0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "1: rank 1 is learner" grep -q "role=learner" "$T/t1.1.log"
check "1: rank 0 serves" grep -q "role=policy" "$T/t1.0.log"
check "1: DONE written" grep -q "step=4" "$H/DONE"
check "1: FINAL_MODEL = final export dir (next stage / final evals)" bash -c "[ \"\$(cat $H/FINAL_MODEL)\" = $H/evals/step-4 ]"
check "1: final eval snapshot" test -f "$H/evals/step-4/READY" -a -f "$H/evals/step-4/model.safetensors"
check "1: vLLM DP=2 + replay flags" grep -q -- "--data-parallel-size 2 --enable-scale-out .*--return-sampling-mask" "$STUB_LOG/served.txt"
check "1: vLLM processed logprobs + nccl sync" grep -q -- "--logprobs-mode processed_logprobs.*" "$STUB_LOG/served.txt"
check "1: learner got vLLM url, MCP, ctx" grep -q "start=0 out=$T/nodeB url=http://.*:[0-9]* model=Qwen/Qwen3-8B profile=qwen3-8b-think ctx=[0-9]* mcp=http://127.0.0.1" "$STUB_LOG/train.txt"
check "1: default memory mode -> FSDP2 config file (not DDP)" grep -q -- "--num_processes 2 --main_process_port [0-9]* --config_file .*accelerate_fsdp2.yaml -m mas_deepr_eden.grpo.trl_train" "$STUB_LOG/accelerate.txt"
check "1: no --multi_gpu (DDP = 8B OOM)" bash -c "! grep -q -- --multi_gpu $STUB_LOG/accelerate.txt"
check "1: default yaml without offload" grep -q "fsdp_offload_params: false" "${NODE_DIR[1]}/accelerate_fsdp2.yaml"
check "1: learner: PyTorch default allocator (no PYTORCH_CUDA_ALLOC_CONF)" grep -q "trl_train alloc=unset" "$STUB_LOG/accelerate.txt"
check "1: checkpoint mirrored home (COMPLETE)" test -f "$H/resume/checkpoint-4/COMPLETE"
check "1: groups.jsonl mirrored" test "$(wc -l < "$H/groups.jsonl")" = 4
check "1: run lock released" test ! -e "$H/RUN_LOCK"
# [m]: the pattern must not match this check's own bash -c command line
check "1: MCP stopped" bash -c "! pgrep -f '[m]cp-stub-$T' >/dev/null"

# 2. DONE: both ranks exit 0 without installing
: > "$STUB_LOG/uv.txt"
run_pair t2; wait_pair
check "2: done -> rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "2: nothing installed" test ! -s "$STUB_LOG/uv.txt"

# 3. stop (USR1) mid-run -> save + rc 75 both; resume on the node with the
#    checkpoint even after ranks swap; then finish
rm -rf "$H" "$T"/nodeA "$T"/nodeB
MAXS=40 run_pair t3 STUB_STEP_S=0.5
for _ in $(seq 120); do grep -q "^start=" "$STUB_LOG/train.txt" 2>/dev/null && break; sleep 0.5; done
: > "$STUB_LOG/train.txt"
for _ in $(seq 120); do [ -f "$T/nodeB/status.json" ] && break; sleep 0.5; done
sleep 2
kill -USR1 "${PID[0]}" "${PID[1]}"
wait_pair
check "3: stopped -> rc 75/75 (got $RC0/$RC1)" [ "$RC0" = 75 ] && [ "$RC1" = 75 ]
STOPPED=$(sed -n 's/^stopped=//p' "$STUB_LOG/train.txt")
check "3: trainer stopped at step $STOPPED and saved it" test -f "$T/nodeB/checkpoint-$STOPPED/trainer_state.json"
check "3: stop checkpoint mirrored (no quiet wait)" test -f "$H/resume/checkpoint-$STOPPED/COMPLETE"
check "3: no DONE" test ! -e "$H/DONE"
NODE_DIR=("$T/nodeB" "$T/nodeA")   # ranks swap nodes: rank 0 now holds the checkpoint
MAXS=40 run_pair t3b; wait_pair
check "3b: resumed run finishes rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "3b: rank 0 learns (has the newer checkpoint)" grep -q "role=learner (local ckpt step $STOPPED" "$T/t3b.0.log"
check "3b: resumed from step $STOPPED" grep -q "^start=$STOPPED out=$T/nodeB" "$STUB_LOG/train.txt"
check "3b: STOP file from the last job removed" test ! -e "$T/nodeB/STOP"

# 4. both nodes wiped -> learner restores the mirrored checkpoint from home
rm -f "$H/DONE"; rm -rf "$T"/nodeA "$T"/nodeB "$H/evals"
: > "$STUB_LOG/train.txt"
HSTEP=$(basename "$(ls -d "$H"/resume/checkpoint-* | sort -V | tail -1)"); HSTEP=${HSTEP#checkpoint-}
MAXS=$((HSTEP + 2)) run_pair t4; wait_pair
check "4: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "4: resumed from home checkpoint-$HSTEP" grep -q "^start=$HSTEP " "$STUB_LOG/train.txt"
check "4: groups.jsonl history kept (home longer than node)" test "$(wc -l < "$H/groups.jsonl")" -ge "$HSTEP"

# 5. learner failure -> rc 1 both, event logged
rm -rf "$H" "$T"/nodeA "$T"/nodeB
run_pair t5 STUB_TRAIN_FAIL_AT=2; wait_pair
check "5: learner fail -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "5: failure in events.log" grep -q "learner rc=1" "$H/events.log"

# 6. vLLM without --return-sampling-mask -> fail fast on both ranks
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/train.txt"
run_pair t6 STUB_VLLM_NO_MASK=1; wait_pair
check "6: no sampling mask -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "6: reason logged" grep -q "lacks --return-sampling-mask" "$H/events.log"
check "6: learner never launched" test ! -s "$STUB_LOG/train.txt"

# 7. live run lock held by another job -> learner refuses
rm -rf "$H" "$T"/nodeA "$T"/nodeB
mkdir -p "$H/RUN_LOCK"; echo "job=999 node=x" > "$H/RUN_LOCK/owner"; touch "$H/RUN_LOCK/heartbeat"
run_pair t7; wait_pair
check "7: lock held -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "7: other job's lock kept" grep -q "job=999" "$H/RUN_LOCK/owner"

# 8. fsdp2_offload -> accelerate config file
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/accelerate.txt"
run_pair t8 GRPO_MEMORY_MODE=fsdp2_offload; wait_pair
check "8: offload rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "8: accelerate --config_file" grep -q -- "--config_file ${NODE_DIR[1]}/accelerate_fsdp2.yaml" "$STUB_LOG/accelerate.txt"
check "8: yaml has offload" grep -q "fsdp_offload_params: true" "${NODE_DIR[1]}/accelerate_fsdp2.yaml"

# 9. missing RL pool -> fail before any install
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/uv.txt"
mv "$P" "$P.bak"; run_pair t9; wait_pair; mv "$P.bak" "$P"
check "9: no pool -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "9: nothing installed" test ! -s "$STUB_LOG/uv.txt"

# 10. GRPO_MODEL_FILE (repo-relative, SFT FINAL_MODEL style) -> absolute weights dir
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/train.txt"; : > "$STUB_LOG/served.txt"
mkdir -p "$R/runs/sft/q8/epoch-3"; echo w > "$R/runs/sft/q8/epoch-3/model.safetensors"
echo "runs/sft/q8/epoch-3" > "$R/runs/sft/q8/FINAL_MODEL"
run_pair t10 GRPO_MODEL= GRPO_MODEL_FILE=runs/sft/q8/FINAL_MODEL; wait_pair
check "10: model file rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "10: learner starts from the SFT dir" grep -q "model=$R/runs/sft/q8/epoch-3 " "$STUB_LOG/train.txt"
check "10: vLLM serves the SFT dir" grep -q "serve $R/runs/sft/q8/epoch-3 " "$STUB_LOG/served.txt"

# 11. model file not written yet -> 75 on both ranks (not ready, no attempt used)
rm -rf "$H" "$T"/nodeA "$T"/nodeB
run_pair t11 GRPO_MODEL= GRPO_MODEL_FILE=runs/sft/none/FINAL_MODEL; wait_pair
check "11: no model file -> rc 75/75 (got $RC0/$RC1)" [ "$RC0" = 75 ] && [ "$RC1" = 75 ]

# 12. weights dir without safetensors -> fail
rm -rf "$H" "$T"/nodeA "$T"/nodeB; mkdir -p "$R/runs/sft/empty"
run_pair t12 GRPO_MODEL=runs/sft/empty; wait_pair
check "12: no weights -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "12: reason logged" grep -q "no weights in $R/runs/sft/empty" "$H/events.log"

# 17. periodic eval snapshots (trainer eval-export/step-N) -> home evals/step-N, node copy removed
rm -rf "$H" "$T"/nodeA "$T"/nodeB
MAXS=6 run_pair t17 GRPO_EVAL_EVERY=2; wait_pair
check "17: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "17: step-2 and step-4 exported home" test -f "$H/evals/step-2/READY" -a -f "$H/evals/step-4/model-00001-of-00001.safetensors"
check "17: final step-6 exported" test -f "$H/evals/step-6/READY"
check "17: node eval-export copies removed" bash -c "! ls -d '$T'/nodeB/eval-export/step-* >/dev/null 2>&1"

# 13. W2 single node: vLLM DP=1 on gpu 0 (localhost url), learner on gpu 1 (1 process, lora)
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/train.txt"; : > "$STUB_LOG/served.txt"; : > "$STUB_LOG/accelerate.txt"
run_single t13; wait "$SPID"; RC=$?
check "13: W2 rc 0 (got $RC)" [ "$RC" = 0 ]
check "13: role single" grep -q "role=single (vLLM gpu 0, learner gpu 1" "$T/t13.log"
check "13: vLLM on gpu 0, DP=1" grep -q -- "^gpu=0 args=serve Qwen/Qwen3-8B .*--data-parallel-size 1 " "$STUB_LOG/served.txt"
check "13: learner gpu 1, lora, 1 learner, local url" grep -q "url=http://127.0.0.1:[0-9]* .* gpus=1 mode=lora nl=1" "$STUB_LOG/train.txt"
check "13: accelerate 1 process, no multi_gpu" grep -q -- "--num_processes 1 --main_process_port [0-9]* --mixed_precision bf16 -m" "$STUB_LOG/accelerate.txt"
check "13: DONE + eval export" test -f "$H/DONE" -a -f "$H/evals/step-4/READY"
check "13: servers stopped" bash -c "! pgrep -f '$STUB/[s]erver.py' >/dev/null"

# 14. W2: vLLM dies mid-run -> learner stopped (saves) -> failure, not a silent 75
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/train.txt"
MAXS=400 run_single t14 STUB_STEP_S=0.5 STUB_VLLM_DIE_S=30; wait "$SPID"; RC=$?
check "14: vLLM death -> rc 1 (got $RC)" [ "$RC" = 1 ]
check "14: reason logged" grep -q "vLLM died (step [0-9]* saved)" "$H/events.log"
check "14: learner saved before exit" bash -c "ls -d '$T'/nodeS/checkpoint-* >/dev/null 2>&1"

# 15. W2: USR1 -> 75, then the next W2 job resumes and finishes
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/train.txt"
MAXS=40 run_single t15 STUB_STEP_S=0.5
for _ in $(seq 120); do [ -f "$T/nodeS/status.json" ] && break; sleep 0.5; done
sleep 2; kill -USR1 "$SPID"; wait "$SPID"; RC=$?
check "15: stop -> rc 75 (got $RC)" [ "$RC" = 75 ]
STOPPED=$(sed -n 's/^stopped=//p' "$STUB_LOG/train.txt")
: > "$STUB_LOG/train.txt"
MAXS=40 run_single t15b; wait "$SPID"; RC=$?
check "15b: resume rc 0 (got $RC)" [ "$RC" = 0 ]
check "15b: resumed from step $STOPPED" grep -q "^start=$STOPPED " "$STUB_LOG/train.txt"

# 16. W2 with one visible GPU -> failure
rm -rf "$H" "$T/nodeS"
run_single t16 CUDA_VISIBLE_DEVICES=0; wait "$SPID"; RC=$?
check "16: one GPU -> rc 1 (got $RC)" [ "$RC" = 1 ]

# 19. pilot (jobs/grpo/pilot_task.sh, W2): start weights = the SFT export named by
#     evals/epoch-1; no marker -> 75; after DONE the export is listed, weights deleted
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/train.txt"
pilot() {  # pilot TAG [ENV...]; sets RC
  local tag=$1; shift
  JOB=$((JOB + 1))
  env -u GRPO_MODEL SLURM_JOB_ID=$JOB TASK_NODE_RANK=0 TASK_NNODES=1 TASK_ATTEMPT=1 \
    CUDA_VISIBLE_DEVICES=0,1 TASK_LOCAL="$T/local-p-$JOB" NODE_OUT="$T/nodeS" \
    GRPO_RUN=grpo-h GRPO_PROMPTS="$P" GRPO_MAX_STEPS=4 GRPO_SAVE_STEPS=2 GRPO_MIRROR_S=1 \
    PILOT_SFT_RUN=q8p "$@" bash "$SRC/jobs/grpo/pilot_task.sh" > "$T/$tag.log" 2>&1
  RC=$?
}
pilot t19a
check "19a: no epoch marker -> rc 75 (got $RC)" [ "$RC" = 75 ]
check "19a: nothing started" test ! -e "$H/DONE" -a ! -s "$STUB_LOG/train.txt"
E1=$R/runs/sft/q8p/evals/step-7; mkdir -p "$E1"; echo w > "$E1/model.safetensors"
pilot t19x   # marker still missing although the dir exists
check "19x: dir without marker -> rc 75 (got $RC)" [ "$RC" = 75 ]
echo 7 > "$R/runs/sft/q8p/evals/epoch-1"
pilot t19y   # marker, but the export is not READY yet
check "19y: export not READY -> rc 75 (got $RC)" [ "$RC" = 75 ]
touch "$E1/READY"
pilot t19b
check "19b: pilot rc 0 (got $RC)" [ "$RC" = 0 ]
check "19b: learner starts from the epoch-1 export" grep -q "model=$E1 " "$STUB_LOG/train.txt"
check "19b: DONE + export listed" bash -c "test -f $H/DONE && grep -q 'model.safetensors' $H/EXPORT_CHECK.txt"
check "19b: export weights deleted, READY kept" bash -c "! ls $H/evals/step-4/*.safetensors >/dev/null 2>&1 && test -f $H/evals/step-4/READY"
check "19b: SFT export untouched" test -f "$E1/model.safetensors"
pilot t19c PILOT_KEEP_WEIGHTS=1   # DONE already: nothing to do, rc 0
check "19c: rerun after DONE -> rc 0 (got $RC)" [ "$RC" = 0 ]

# 18. HF backup: pushed by default when token + repo set; GRPO_HF_PUSH=0 (smokes) pushes nothing
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/hf.txt"
run_single t18 HF_TOKEN=fake HF_BACKUP_REPO=own/runs; wait "$SPID"; RC=$?
check "18: push on: rc 0 (got $RC)" [ "$RC" = 0 ]
check "18: push on: weights -> own/grpo-h step-4" grep -q -- "--repo own/grpo-h --repo-type model --path-in-repo step-4" "$STUB_LOG/hf.txt"
check "18: push on: ON_HF marker" test -f "$H/evals/step-4/ON_HF"
rm -rf "$H" "$T/nodeS"; : > "$STUB_LOG/hf.txt"
run_single t18b HF_TOKEN=fake HF_BACKUP_REPO=own/runs GRPO_HF_PUSH=0; wait "$SPID"; RC=$?
check "18b: push off: rc 0 (got $RC)" [ "$RC" = 0 ]
check "18b: push off: no hf_backup call" test ! -s "$STUB_LOG/hf.txt"
check "18b: push off: no ON_HF, export still READY" test ! -e "$H/evals/step-4/ON_HF" -a -f "$H/evals/step-4/READY"

ND_SAVED=("${NODE_DIR[@]}"); NODE_DIR=("$T/nodeA" "$T/nodeB")
# 20. node disk: learner node still short after eviction -> fail fast (rc 1 both)
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/train.txt"
echo 10 > "$T/fakefree"
run_pair t20 GRPO_TMP_NEED_GB=50 FAKE_FREE_GB="$T/fakefree" GRPO_TMP_EVICT_HF=; wait_pair
check "20: node disk short -> rc 1/1 (got $RC0/$RC1)" [ "$RC0" = 1 ] && [ "$RC1" = 1 ]
check "20: reason logged" grep -q "node disk too small for checkpoints" "$H/events.log"
check "20: learner never launched" test ! -s "$STUB_LOG/train.txt"

# 21. node disk: evicting our own re-downloadable model cache makes room -> run proceeds
rm -rf "$H" "$T"/nodeA "$T"/nodeB "$T/hf"
M=$T/hf/hub/models--zzorg--zz-evict-me; mkdir -p "$M/snapshots/s1" "$T/hf/hub/blobs"
printf 'xx' > "$T/hf/hub/blobs/b1"; ln -s "$T/hf/hub/blobs/b1" "$M/snapshots/s1/w.safetensors"
echo 49 > "$T/fakefree"
run_pair t21 GRPO_HF_HOME="$T/hf" GRPO_TMP_NEED_GB=50 FAKE_FREE_GB="$T/fakefree" GB_BYTES=1 \
  GRPO_TMP_EVICT_HF=zzorg/zz-evict-me; wait_pair
check "21: room after eviction -> rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "21: model cache evicted" test ! -e "$M" -a ! -e "$T/hf/hub/blobs/b1"
check "21: eviction in the learner log" grep -q "zzorg/zz-evict-me: evicted" "$T/t21.1.log"
check "21: policy node does not check (no room log)" bash -c "! grep -q tmp-room $T/t21.0.log"

# 22. node room: node dirs of finished runs (DONE at home) removed, others kept
rm -rf "$H" "$T"/nodeA "$T"/nodeB "$T/baseB"
mkdir -p "$T/baseB/grpo-old" "$T/baseB/grpo-live" "$R/runs/grpo/grpo-old"
touch "$R/runs/grpo/grpo-old/DONE" "$T/baseB/grpo-old/x" "$T/baseB/grpo-live/x"
echo 100 > "$T/fakefree"
NODE_DIR=("$T/nodeA" "$T/baseB/grpo-h")
run_pair t22 GRPO_NODE_BASE="$T/baseB" GRPO_TMP_NEED_GB=1 FAKE_FREE_GB="$T/fakefree"; wait_pair
check "22: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "22: finished run's node dir removed" test ! -e "$T/baseB/grpo-old"
check "22: unfinished run's node dir kept" test -e "$T/baseB/grpo-live/x"
check "22: own node dir kept (checkpoints)" bash -c "ls -d $T/baseB/grpo-h/checkpoint-* >/dev/null"
check "22: removal logged" grep -q "removed node dir of finished run grpo-old" "$H/events.log"
NODE_DIR=("$T/nodeA" "$T/nodeB")

# 23. home quota: no room for a checkpoint copy -> skipped (one event per checkpoint), run DONE
rm -rf "$H" "$T"/nodeA "$T"/nodeB
echo 0 > "$T/homefree0"
run_pair t23 GRPO_FAKE_HOME_FREE_MB="$T/homefree0" GRPO_MIRROR_MARGIN_MB=0 GRPO_EXPORT_MB=0; wait_pair
check "23: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "23: DONE" test -f "$H/DONE"
check "23: no resume copy" bash -c "! ls -d $H/resume/checkpoint-* >/dev/null 2>&1"
check "23: skip logged once for checkpoint-4" test "$(grep -c 'checkpoint mirror of checkpoint-4 skipped: home quota' "$H/events.log")" = 1
# 23b. an older home copy makes room only if it goes first -> removed, newer copy made
rm -f "$H/DONE"; mkdir -p "$H/resume/checkpoint-2"; echo old > "$H/resume/checkpoint-2/w"; touch "$H/resume/checkpoint-2/COMPLETE"
MAXS=6 run_pair t23b GRPO_FAKE_HOME_FREE_MB="$T/homefree0" GRPO_MIRROR_MARGIN_MB=0 GRPO_EXPORT_MB=0; wait_pair
check "23b: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "23b: newest checkpoint mirrored" test -f "$H/resume/checkpoint-6/COMPLETE"
check "23b: older copy removed first" test ! -e "$H/resume/checkpoint-2"
check "23b: logged" grep -q "older resume copies removed before mirroring" "$H/events.log"

# 24. GRPO_ALLOC_CONF reaches the learner only when set
rm -rf "$H" "$T"/nodeA "$T"/nodeB; : > "$STUB_LOG/accelerate.txt"
run_pair t24 GRPO_ALLOC_CONF=expandable_segments:True; wait_pair
check "24: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "24: alloc conf passed to the learner" grep -q "trl_train alloc=expandable_segments:True" "$STUB_LOG/accelerate.txt"
# 25. export reserve: exports still to come are kept free first; the final copy waits for none
LIBR() { HOME_OUT=$T/rsv/h NODE_OUT=$T/rsv/n GRPO_MAX_STEPS=$1 GRPO_EVAL_EVERY=$2 GRPO_EXPORT_MB=1 \
  bash -c ". '$SRC/jobs/grpo/grpo_lib.sh'; _grpo_export_reserve_mb $3"; }
rm -rf "$T/rsv"; mkdir -p "$T/rsv/h" "$T/rsv/n"
check "25: stage 1 at step 10 keeps 2 exports" [ "$(LIBR 100 50 10)" = 2 ]
check "25: stage 2 at step 10 keeps 5 exports" [ "$(LIBR 500 100 10)" = 5 ]
check "25: off-grid final counted (7/3 at 6)" [ "$(LIBR 7 3 6)" = 1 ]
mkdir -p "$T/rsv/n/eval-export/step-50"
check "25: snapshot on node not yet exported counted" [ "$(LIBR 100 50 50)" = 2 ]
mkdir -p "$T/rsv/h/evals/step-50" "$T/rsv/h/evals/step-100"; touch "$T/rsv/h/evals/step-50/READY"
check "25: exported snapshot not counted" [ "$(LIBR 100 50 50)" = 1 ]
touch "$T/rsv/h/evals/step-100/READY"
check "25: all exported -> 0" [ "$(LIBR 100 50 100)" = 0 ]
rm -rf "$H" "$T"/nodeA "$T"/nodeB; echo 1000 > "$T/homefree1k"
run_pair t25 GRPO_FAKE_HOME_FREE_MB="$T/homefree1k" GRPO_MIRROR_MARGIN_MB=0 GRPO_EXPORT_MB=2000; wait_pair
check "25: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "25: final export made" test -f "$H/evals/step-4/READY"
check "25: copy skipped (final export pending)" bash -c "! ls -d $H/resume/checkpoint-* >/dev/null 2>&1"
check "25: reserve logged" grep -q "kept for exports to come" "$H/events.log"
rm -rf "$H" "$T"/nodeA "$T"/nodeB
run_pair t25b GRPO_FAKE_HOME_FREE_MB="$T/homefree1k" GRPO_MIRROR_MARGIN_MB=0 GRPO_EXPORT_MB=500; wait_pair
check "25b: room for copy + export -> mirrored" test -f "$H/resume/checkpoint-4/COMPLETE"

# 26. home room + SFT node dirs: dead copies of finished runs go at learner start
rm -rf "$H" "$T"/nodeA "$T"/nodeB "$T/sftB"
for n in grpo-fin grpo-run; do mkdir -p "$R/runs/grpo/$n/resume/checkpoint-9"; echo w > "$R/runs/grpo/$n/resume/checkpoint-9/w"; done
touch "$R/runs/grpo/grpo-fin/DONE"
for n in sft-fin sft-keep sft-nofinal sft-run; do mkdir -p "$T/sftB/$n/checkpoint-91" "$R/runs/sft/$n"; done
touch "$R/runs/sft/sft-fin/TRAIN_DONE" "$R/runs/sft/sft-keep/TRAIN_DONE" "$R/runs/sft/sft-nofinal/TRAIN_DONE" "$R/runs/sft/sft-fin/DELETE_OK"
echo "runs/sft/sft-fin/evals/step-80" > "$R/runs/sft/sft-fin/FINAL_MODEL"
echo "runs/sft/sft-keep/evals/step-80" > "$R/runs/sft/sft-keep/FINAL_MODEL"
run_pair t26 GRPO_SFT_NODE_BASE="$T/sftB" GRPO_TMP_NEED_GB=1 FAKE_FREE_GB="$T/fakefree"; wait_pair
check "26: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "26: finished GRPO run's home copy removed" test ! -e "$R/runs/grpo/grpo-fin/resume/checkpoint-9"
check "26: unfinished GRPO run's home copy kept" test -f "$R/runs/grpo/grpo-run/resume/checkpoint-9/w"
check "26: finished SFT node dir with DELETE_OK removed" test ! -e "$T/sftB/sft-fin"
check "26: finished SFT node dir without DELETE_OK kept" test -d "$T/sftB/sft-keep/checkpoint-91"
check "26: SFT without FINAL_MODEL kept" test -d "$T/sftB/sft-nofinal/checkpoint-91"
check "26: SFT still training kept" test -d "$T/sftB/sft-run/checkpoint-91"
check "26: logged" bash -c "grep -q 'removed resume copy of finished run grpo-fin' $H/events.log && grep -q 'removed SFT node dir of finished run sft-fin' $H/events.log && grep -q 'SFT node dir of sft-keep kept' $H/events.log"
rm -rf "$R/runs/grpo/grpo-fin" "$R/runs/grpo/grpo-run" "$R/runs/sft/sft-fin" "$R/runs/sft/sft-keep" "$R/runs/sft/sft-nofinal" "$R/runs/sft/sft-run"
# 27. every checkpoint lost (both nodes + home): continue from the newest export
rm -rf "$H" "$T"/nodeA "$T"/nodeB
for s in 2 4; do mkdir -p "$H/evals/step-$s"; echo w > "$H/evals/step-$s/model-00001-of-00001.safetensors"; echo "$s" > "$H/evals/step-$s/READY"; done
mkdir -p "$H/evals/step-6"; echo 6 > "$H/evals/step-6/READY"   # no weights: not a candidate
: > "$STUB_LOG/train.txt"; : > "$STUB_LOG/served.txt"
MAXS=8 run_pair t27; wait_pair
check "27: rc 0/0 (got $RC0/$RC1)" [ "$RC0" = 0 ] && [ "$RC1" = 0 ]
check "27: event" grep -q "continuing from export step-4 (weights only" "$H/events.log"
check "27: learner starts at the export's step" bash -c "grep -qx 'seg=$H/evals/step-4' $STUB_LOG/train.txt && grep -q 'start=4 out=.*model=$H/evals/step-4 ' $STUB_LOG/train.txt"
check "27: policy serves the export" grep -q "args=serve $H/evals/step-4 " "$STUB_LOG/served.txt"
check "27: DONE at 8" grep -q "step=8" "$H/DONE"
# 27b. a node checkpoint exists -> normal resume, no segment
rm -f "$H/DONE"; rm -rf "$H/resume" "$H/evals/step-8"; : > "$H/events.log"
: > "$STUB_LOG/train.txt"
MAXS=10 run_pair t27b; wait_pair
check "27b: resumed from the node checkpoint" bash -c "grep -qx seg=- $STUB_LOG/train.txt && grep -q '^start=8 out=' $STUB_LOG/train.txt"
check "27b: no segment event" bash -c "! grep -q 'continuing from export' $H/events.log"
# 27c. switched off -> starts from the stage's model at 0
rm -rf "$H" "$T"/nodeA "$T"/nodeB
mkdir -p "$H/evals/step-2"; echo w > "$H/evals/step-2/m.safetensors"; echo 2 > "$H/evals/step-2/READY"
: > "$STUB_LOG/train.txt"
MAXS=4 run_pair t27c GRPO_SEGMENT_RESTART=0; wait_pair
check "27c: off -> start=0" bash -c "grep -qx seg=- $STUB_LOG/train.txt && grep -q '^start=0 out=' $STUB_LOG/train.txt"
NODE_DIR=("${ND_SAVED[@]}")

echo
if [ "$FAILS" = 0 ]; then echo "ALL OK"; else echo "$FAILS FAILED"; fi
[ "$FAILS" = 0 ]
