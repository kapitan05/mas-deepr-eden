#!/bin/bash
# Exercises jobs/sft/train_lib.sh with stubs: a fake LLaMA-Factory (real-format
# trainer_log.jsonl, checkpoints with trainer_state.json, resume, SIGTERM),
# fake uv/git/nvidia-smi; the real data_ready.py + train_monitor.py.
# Needs bash >= 4.3 + python3 >= 3.10. Run: bash tests/jobs/train_lib_harness.sh
set -uo pipefail
unset HF_TOKEN HF_BACKUP_REPO   # never push to the real HF repo from a test
SRC_REAL=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/train-harness.XXXXXX")
export USER=${USER:-t}
trap 'rm -rf "$T" /tmp/"$USER"-th$$-*' EXIT
FAILS=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; FAILS=$((FAILS + 1)); }
check() { local msg=$1; shift; if "$@"; then ok "$msg"; else bad "$msg"; fi; }

export HOME=$T UV_CACHE_DIR=$T/uvc STUB_LOG=$T/stublog
mkdir -p "$UV_CACHE_DIR" "$STUB_LOG" "$T/.local/bin" "$T/stub"
R=$T/mas-deepr-eden
mkdir -p "$R/src/mas_deepr_eden/sft" "$R/sft/configs" "$R/jobs/sft"
cp "$SRC_REAL"/src/mas_deepr_eden/__init__.py "$R/src/mas_deepr_eden/"
cp "$SRC_REAL"/src/mas_deepr_eden/sft/{__init__,data_ready,train_monitor}.py "$R/src/mas_deepr_eden/sft/"
cp "$SRC_REAL"/sft/configs/ds_z*.json "$SRC_REAL"/sft/configs/qwen3-4b-sft.yaml "$R/sft/configs/"
cp "$SRC_REAL"/jobs/sft/*.sh "$R/jobs/sft/"

# -- stubs ----------------------------------------------------------------------
cat > "$T/.local/bin/git" <<'EOF'
#!/bin/bash
case "$*" in *clone*) mkdir -p "${@: -1}" ;; *rev-parse*) echo stub ;; esac
exit 0
EOF
cat > "$T/.local/bin/nvidia-smi" <<'EOF'
#!/bin/bash
echo "${STUB_MEM_MIB:-40000}"
EOF
cat > "$T/.local/bin/uv" <<'EOF'
#!/bin/bash
echo "uv $*" >> "$STUB_LOG/uv.txt"
case "$1 $2" in
  "venv -q") d=${@: -1}; mkdir -p "$d/bin"
    cp "$HOME/stub/lfpython" "$d/bin/python"; cp "$HOME/stub/llamafactory-cli" "$d/bin/" ;;
  "pip freeze") echo "torch==9.9.9"; echo "deepspeed==0.18.4" ;;
  "sync --frozen") mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"; cp "$HOME/stub/fakepy" "$UV_PROJECT_ENVIRONMENT/bin/python" ;;
esac
exit 0
EOF
cat > "$T/stub/lfpython" <<'EOF'
#!/bin/bash
case "$*" in
  *"import torch"*) echo "torch 9.9 cuda 13 transformers 5.17.0 deepspeed 0.18.4" ;;
  *wandb_meta*) echo "SFT_RUN_NAME=sft-test"; echo "WANDB_RUN_ID=abc"; echo "SFT_EVAL_RUN_ID=abc-eval" ;;
  *) exec python3 "$@" ;;
esac
EOF
cat > "$T/stub/fakepy" <<'EOF'
#!/usr/bin/env python3
"""Project-venv python: only the export is used here (writes provenance)."""
import hashlib, json, os, sys
from pathlib import Path
a = sys.argv[1:]
with open(os.path.join(os.environ["STUB_LOG"], "py.txt"), "a") as f:
    f.write(" ".join(a) + "\n")
if a[:2] == ["-m", "mas_deepr_eden.sft.export_llamafactory"]:
    rec = Path(a[a.index("--records") + 1]); out = Path(a[a.index("--out-dir") + 1])
    exc = [Path(p) for p in a[a.index("--exclude-questions") + 1:] if not p.startswith("--")]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_info.json").write_text("{}")
    (out / "dataset_stats.json").write_text(json.dumps({
        "inputs": [{"name": rec.name, "sha256": sha(rec)}],
        "exclude_files": [{"name": p.name, "sha256": sha(p)} for p in exc],
        "mas_deepr_sft": {"export": {"kept": 100}}}))
    (out / "mas_deepr_sft.records.jsonl").write_text('{"question_id": "q1"}\n')
    sys.exit(0)
if a[:2] == ["-m", "mas_deepr_eden.sft.filter"]:
    kv = dict(x.split("=", 1) for x in a[a.index("--set") :] if "=" in x)
    dirs = [Path(d) for d in kv["records"].strip("[]").split(",")]
    out = Path(kv["out"])
    out.write_text("".join((d / "records-00000.jsonl").read_text() for d in dirs))
    shards = [s for d in dirs for s in sorted(d.glob("records-*.jsonl"))]
    lines = sorted(f"{s.name}\t{s.stat().st_size}\n" for s in shards)
    out.with_suffix(".stats.json").write_text(json.dumps({
        "records_fingerprint": hashlib.sha256("".join(lines).encode()).hexdigest(),
        "filter_policy": "step_drop", "out_bytes": out.stat().st_size,
        "out_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))
    sys.exit(0)
sys.exit(f"fakepy: unexpected {a}")
EOF
cat > "$T/stub/llamafactory-cli" <<'EOF'
#!/usr/bin/env python3
"""Fake LLaMA-Factory train: trainer_log.jsonl lines like LF's LogCallback
(elapsed restarts per process), checkpoints (trainer_state.json last,
save_total_limit 1), resume_from_checkpoint, SIGTERM, final model."""
import json, os, signal, sys, time
from pathlib import Path
args = sys.argv[1:]
kv = {}
for a in args[2:]:
    if "=" in a:
        k, v = a.split("=", 1); kv[k] = v.strip('"')
log = Path(os.environ["STUB_LOG"])
with (log / "lf_calls.txt").open("a") as f:
    f.write(" ".join(args[2:]) + "\n")
out = Path(kv["output_dir"]); out.mkdir(parents=True, exist_ok=True)
ds = Path(kv["deepspeed"]).stem.replace("ds_", "")
if kv.get("run_name", "").startswith("ab-") and ds in os.environ.get("STUB_AB_FAIL", "").split():
    print("RuntimeError: CUDA out of memory (stub)"); sys.exit(1)
total = int(kv.get("max_steps", os.environ.get("STUB_TOTAL", "30")))
save, logn = int(kv.get("save_steps", 10)), int(kv.get("logging_steps", 5))
evaln = int(kv.get("eval_steps", 0) or 0) if kv.get("eval_strategy") != "no" else 0
spe = int(os.environ.get("STUB_SPE", "10"))
speed = float(os.environ.get(f"STUB_SPEED_{ds}", "1"))
nan_at = int(os.environ.get("STUB_NAN_AT", "0"))
start = 0
if kv.get("resume_from_checkpoint"):
    start = json.loads((Path(kv["resume_from_checkpoint"]) / "trainer_state.json").read_text())["global_step"]
if kv.get("overwrite_output_dir") == "true":
    (out / "trainer_log.jsonl").unlink(missing_ok=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
def hms(sec):
    sec = int(sec); return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}"
def write(entry):
    with (out / "trainer_log.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
history = []
if start:
    history = json.loads((Path(kv["resume_from_checkpoint"]) / "trainer_state.json").read_text()).get("log_history", [])
def state(step):
    return json.dumps({"global_step": step, "epoch": step / spe, "log_history": history})
for s in range(start + 1, total + 1):
    time.sleep(float(os.environ.get("STUB_STEP_S", "0.3")))
    loss = float("nan") if nan_at and s >= nan_at else round(2.0 / (1 + 0.05 * s), 6)
    lr = 4e-5 * (1 - s / total)
    elapsed = (s - start) * 10 / speed      # simulated: 10 s/step at speed 1
    if s % logn == 0:
        write({"current_steps": s, "total_steps": total, "loss": loss, "lr": lr,
               "epoch": s / spe, "elapsed_time": hms(elapsed), "total_tokens": s * 1000})
    if s % logn == 0:
        history.append({"loss": loss, "step": s, "epoch": s / spe})
    if evaln and s % evaln == 0:   # eval_on_each_dataset: one entry per role
        for role in ("manager", "browser", "synthesizer"):
            history.append({f"eval_mas_deepr_sft_val_{role}_loss": round(1.0 / (1 + 0.01 * s), 4),
                            "step": s, "epoch": s / spe})
    if s % save == 0:
        c = out / f"checkpoint-{s}"; c.mkdir()
        (c / "model.safetensors").write_text("w"); (c / "config.json").write_text("{}")
        (c / f"global_step{s}").mkdir()
        (c / "trainer_state.json").write_text(state(s))
        for old in out.glob("checkpoint-*"):
            if old != c:
                import shutil; shutil.rmtree(old)
(out / "model.safetensors").write_text("final"); (out / "config.json").write_text("{}")
(out / "trainer_state.json").write_text(state(total))
sys.exit(0)
EOF
cat > "$T/.local/bin/cp" <<EOF
#!/bin/bash
case "\$*" in *"/resume/"*".part"*) sleep "\${STUB_CP_SLEEP:-0}" ;; esac
exec $(command -v cp) "\$@"
EOF
chmod +x "$T"/.local/bin/* "$T"/stub/*

# -- data -----------------------------------------------------------------------
D=$R/runs/data/sft-test; mkdir -p "$D"
python3 - "$D" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rows = [json.dumps({"conversations": [], "i": i}) for i in range(80)]
recs = [json.dumps({"question_id": f"q{i}", "n_tokens": 100 + i}) for i in range(80)]
(d / "mas_deepr_sft.jsonl").write_text("\n".join(rows) + "\n")
(d / "mas_deepr_sft.records.jsonl").write_text("\n".join(recs) + "\n")
(d / "dataset_info.json").write_text(json.dumps({"mas_deepr_sft": {"file_name": "mas_deepr_sft.jsonl"}}))
(d / "dataset_stats.json").write_text(json.dumps({"mas_deepr_sft": {"export": {"kept": 80}}}))
EOF

export DATA_DIR=$D DATA_CHECK=0 NPROC=1 CUDA_VISIBLE_DEVICES=0 SAVE_STEPS=10 EVAL_STEPS=10
export EXPORT_EPOCHS=0 EVAL_AFTER=0 GEN_FALLBACK=0 WATCH_S=1 CKPT_QUIET_S=1 MIRROR_EVERY_S=0
export AB_TIMEOUT_S=60 STUB_TOTAL=30

job() {  # job ID [env...]: one Slurm job (fresh shell), output -> $T/job-ID.log
  local id=$1; shift
  ( export SLURM_JOB_ID=th$$-$id "$@"
    . "$R/jobs/sft/_common.sh" > /dev/null
    . "$R/jobs/sft/train_lib.sh"; ${ENTRY:-train_main} ) > "$T/job-$id.log" 2>&1
}
O() { echo "$R/runs/sft/$1"; }

# 1. first job: A/B (z1 OOM, z2 2x faster -> z2), resume test, train to the end
STUB_AB_FAIL=z1 STUB_SPEED_z2=2 job 1 RUN=r1 NODE_OUT=$T/node/r1; RC=$?
H=$(O r1)
check "1: rc 0" [ "$RC" -eq 0 ]
check "1: A/B chose z2" grep -qx "ZERO=z2" "$H/zero.env"
check "1: z1 rejected for its exit code" python3 -c "import json,sys;r={x['stage']:x for x in json.load(open('$H/zero_ab.json'))['runs']};sys.exit(0 if 'exit code != 0' in r['z1']['problems'] and not r['z2']['problems'] else 1)"
check "1: A/B ran EXTRA-free, 4 steps, logging 1" grep -q "max_steps=4 save_steps=4 logging_steps=1" "$STUB_LOG/lf_calls.txt"
check "1: resume test passed" python3 -c "import json,sys;sys.exit(0 if json.load(open('$H/resume_test.json'))['ok'] else 1)"
check "1: resumed with explicit checkpoint" grep -q "resume_from_checkpoint=$T/node/r1/checkpoint-" "$STUB_LOG/lf_calls.txt"
check "1: TRAIN_DONE + final export" test -f "$H/TRAIN_DONE" -a -f "$H/evals/step-30/READY"
check "1: first checkpoint exported (EXPORT_EPOCHS=0)" test -f "$H/evals/epoch-0"
check "1: status.json final step" python3 -c "import json,sys;sys.exit(0 if json.load(open('$H/status.json'))['step']>=25 else 1)"
check "1: status.json per-role val losses (from trainer_state)" python3 -c "import json,sys;s=json.load(open('$H/status.json'));sys.exit(0 if s['val_step']==30 and set(s['val_losses'])=={'manager','browser','synthesizer'} else 1)"
check "1: progress.tsv final row has val losses" bash -c "head -1 $H/progress.tsv | grep -q val_losses && tail -1 $H/progress.tsv | grep -q 'manager=' && [ \$(tail -1 $H/progress.tsv | cut -f2) = 30 ]"
check "1: home copy made, then cleaned at the end" bash -c "grep -q 'home copy of checkpoint' $H/events.log && ! ls -d $H/resume/checkpoint-* 2>/dev/null"
check "1: node checkpoint kept after TRAIN_DONE (no DELETE_OK)" bash -c "ls -d $T/node/r1/checkpoint-* >/dev/null 2>&1 && grep -q '\"step\": 30' $H/resume/KEPT_ON_NODE && grep -q 'kept on' $H/events.log"
check "1: constraints frozen" test -s "$H/lf-constraints.txt"
check "1: events tell the story" bash -c "grep -q 'A/B chose ZeRO z2' $H/events.log && grep -q 'resume test PASSED' $H/events.log && grep -q TRAIN_DONE $H/events.log"
check "1: trainer log has 2 segments (resume)" python3 -c "
import sys; sys.path.insert(0, '$R/src')
from pathlib import Path
from mas_deepr_eden.sft.train_monitor import read_log, segments
sys.exit(0 if len(segments(read_log(Path('$H/trainer_log.jsonl')))) == 2 else 1)"

# 2. a later copy after TRAIN_DONE: evaluation only (off here) -> quick exit 0
: > "$STUB_LOG/lf_calls.txt"
job 2 RUN=r1 NODE_OUT=$T/node/r1; RC=$?
check "2: rc 0, no training" [ "$RC" -eq 0 -a ! -s "$STUB_LOG/lf_calls.txt" ]

# 3. stop signal mid-training; next job resumes from the checkpoint and finishes
H=$(O r3)
( export SLURM_JOB_ID=th$$-3 RUN=r3 NODE_OUT=$T/node/r3 AB=0 RESUME_TEST=0 STUB_STEP_S=0.5
  . "$R/jobs/sft/_common.sh" > /dev/null; . "$R/jobs/sft/train_lib.sh"; train_main ) > "$T/job-3.log" 2>&1 &
J=$!
for _ in $(seq 60); do [ -d "$T/node/r3/checkpoint-10" ] && break; sleep 0.5; done
sleep 2; STOP_T=$(date +%s); kill -USR1 "$J"; wait "$J"; RC=$?
check "3: stopped cleanly (rc 0)" [ "$RC" -eq 0 ]
check "3: not done, checkpoint kept" [ ! -f "$H/TRAIN_DONE" -a -n "$(ls -d $T/node/r3/checkpoint-* 2>/dev/null)" ]
check "3: stop logged" grep -q "stopped; next job resumes from checkpoint-" "$H/events.log"
check "3: no LF process left" bash -c "! ps -eo args | grep -q '[l]lamafactory-cli train .*output_dir=$T/node/r3'"
check "3: stop took < 30 s" [ $(( $(date +%s) - STOP_T )) -lt 30 ]
job 3b RUN=r3 NODE_OUT=$T/node/r3 AB=0 RESUME_TEST=0; RC=$?
check "3: next job resumed and finished" [ "$RC" -eq 0 -a -f "$H/TRAIN_DONE" ]
check "3: ZeRO set without A/B" grep -qx "ZERO=z3" "$H/zero.env"

# 4. NaN loss: watcher stops the run, TRAIN_FAILED blocks later copies
H=$(O r4)
STUB_NAN_AT=12 job 4 RUN=r4 NODE_OUT=$T/node/r4 AB=0 RESUME_TEST=0 STUB_STEP_S=0.5; RC=$?
check "4: rc 1 + TRAIN_FAILED" [ "$RC" -eq 1 -a -f "$H/TRAIN_FAILED" ]
check "4: reason recorded" grep -q "nan loss" "$H/TRAIN_FAILED"
job 4b RUN=r4 NODE_OUT=$T/node/r4; RC=$?
check "4: next copy exits at once" bash -c "[ $RC -eq 1 ] && grep -q 'needs a fix' $T/job-4b.log"

# 5. cut save (no trainer_state.json) is removed before resuming
H=$(O r5); mkdir -p "$T/node/r5/checkpoint-10" "$T/node/r5/checkpoint-20"
echo '{"global_step": 10, "epoch": 1}' > "$T/node/r5/checkpoint-10/trainer_state.json"
job 5 RUN=r5 NODE_OUT=$T/node/r5 AB=0 RESUME_TEST=0; RC=$?
check "5: cut checkpoint-20 removed" grep -q "removing incomplete checkpoint-20" "$H/events.log"
check "5: resumed from checkpoint-10" grep -q "resume_from_checkpoint=$T/node/r5/checkpoint-10" "$STUB_LOG/lf_calls.txt"

# 6. A/B where nothing passes -> TRAIN_FAILED, no training
H=$(O r6)
STUB_AB_FAIL="z3 z2 z1" job 6 RUN=r6 NODE_OUT=$T/node/r6; RC=$?
check "6: rc 1, TRAIN_FAILED, no zero.env" [ "$RC" -eq 1 -a -f "$H/TRAIN_FAILED" -a ! -f "$H/zero.env" ]

# 7. data stage: generation incomplete -> stop (fallback off)
H=$(O r7); G=$R/runs/gen/t7; mkdir -p "$G" "$R/runs/data/eval"
printf '{"question_id":"a","source":"s"}\n{"question_id":"b","source":"s"}\n' > "$R/runs/data/p7.jsonl"
echo '{"question_id":"a"}' > "$G/done.jsonl"; echo '{"question_id":"a"}' > "$R/runs/data/eval/ex7.jsonl"
job 7 RUN=r7 DATA_CHECK=1 PROMPTS=$R/runs/data/p7.jsonl GEN_DIR=$G EXCLUDE=$R/runs/data/eval/ex7.jsonl; RC=$?
check "7: rc 1, generation incomplete" bash -c "[ $RC -eq 1 ] && grep -q 'generation incomplete; nothing to train on' $H/events.log"

# 8. data stage: filtered but not exported -> export with the exclusion -> train
echo '{"question_id":"b"}' >> "$G/done.jsonl"; echo '{"question_id":"a"}' > "$G/records-00000.jsonl"
python3 - "$G" "$R/src" <<'EOF'
import json, sys; sys.path.insert(0, sys.argv[2])
from pathlib import Path
from mas_deepr_eden.sft.data_ready import file_sha256, records_fingerprint, shard_files
g = Path(sys.argv[1]); f = g / "filtered.jsonl"; f.write_text('{"question_id": "b"}\n')
(g / "filtered.stats.json").write_text(json.dumps({
    "records_fingerprint": records_fingerprint(shard_files(g)), "filter_policy": "step_drop",
    "out_bytes": f.stat().st_size, "out_sha256": file_sha256(f)}))
EOF
H=$(O r8)
job 8 RUN=r8 DATA_CHECK=1 PROMPTS=$R/runs/data/p7.jsonl GEN_DIR=$G EXCLUDE=$R/runs/data/eval/ex7.jsonl \
  DATA_DIR=$R/runs/data/sft8 AB=0 RESUME_TEST=0; RC=$?
check "8: export ran with the eval exclusion" grep -q "export_llamafactory .*--exclude-questions $R/runs/data/eval/ex7.jsonl" "$STUB_LOG/py.txt"
check "8: data ready after export, then trained" bash -c "[ $RC -eq 0 ] && [ -f $H/TRAIN_DONE ]"

# 9. training ends while the home copy is still running (smoke 2070940: the
# cleanup deleted the checkpoint under a running cp): the watcher and its cp
# must be gone before the final export + cleanup
H=$(O r9)
T9=$(date +%s)
STUB_CP_SLEEP=15 job 9 RUN=r9 NODE_OUT=$T/node/r9 AB=0 RESUME_TEST=0; RC=$?
check "9: rc 0 + TRAIN_DONE" [ "$RC" -eq 0 -a -f "$H/TRAIN_DONE" ]
check "9: a home copy was cut (race reproduced)" bash -c "grep -q 'TRAIN_DONE' $H/events.log && ! grep -q 'home copy of checkpoint-30' $H/events.log"
check "9: no cp errors" bash -c "! grep -q 'cp: cannot' $T/job-9.log"
check "9: no copy left running" bash -c "! ps -eo args | grep -q '[r]9/resume/'"
check "9: resume dir empty (no .part)" bash -c "! ls -d $H/resume/checkpoint-* 2>/dev/null"
check "9: final export READY" test -f "$H/evals/step-30/READY"
sleep 16
check "9: nothing written after the job" bash -c "! ls -d $H/resume/checkpoint-* 2>/dev/null"

# 10. mid-training eval: stop training, then export the newest complete
# checkpoint and evaluate it (eval stubbed: eval_lib has its own harness)
H=$(O r10)
( export SLURM_JOB_ID=th$$-10 RUN=r10 NODE_OUT=$T/node/r10 AB=0 RESUME_TEST=0 STUB_STEP_S=0.5
  . "$R/jobs/sft/_common.sh" > /dev/null; . "$R/jobs/sft/train_lib.sh"; train_main ) > "$T/job-10.log" 2>&1 &
J=$!
for _ in $(seq 60); do [ -f "$T/node/r10/checkpoint-10/trainer_state.json" ] && break; sleep 0.5; done
sleep 2; kill -USR1 "$J"; wait "$J"
fake_mid_eval() { echo "fake eval: EVAL_AFTER=$EVAL_AFTER left=$EVAL_MIN_LEFT_S steps=$(ls "$HOME_OUT/evals" | tr '\n' ' ')"; }
export -f fake_mid_eval
N=$(ls -d "$T"/node/r10/checkpoint-* | sort -V | tail -1); N=${N##*-}
job 10e RUN=r10 NODE_OUT=$T/node/r10 MID_EVAL_FN=fake_mid_eval ENTRY=mid_eval_main; RC=$?
check "10: mid eval rc 0" [ "$RC" -eq 0 ]
check "10: newest checkpoint ($N) exported READY + KEEP" test -f "$H/evals/step-$N/READY" -a -f "$H/evals/step-$N/KEEP"
check "10: evals ran after the export (EVAL_AFTER=1, 1200 s)" grep -q "fake eval: EVAL_AFTER=1 left=1200 steps=.*step-$N" "$T/job-10e.log"
check "10: event logged" grep -q "mid-training eval: checkpoint-$N" "$H/events.log"
check "10: training untouched (checkpoint kept, no TRAIN_DONE)" [ ! -f "$H/TRAIN_DONE" -a -d "$T/node/r10/checkpoint-$N" ]

# 11. default exclusion = in-domain set + near-duplicate list when present:
# export gets both files; a later job accepts that export (no re-export)
echo '{"question_id":"a"}' > "$R/runs/data/eval/indomain.jsonl"
echo '{"question_id":"z"}' > "$R/runs/data/eval/train_exclude_neardup.jsonl"
echo '{"question_id":"y"}' > "$R/runs/data/eval/train_exclude_sqav2.jsonl"
: > "$R/runs/data/eval/train_exclude_empty.jsonl"   # empty -> not passed
H=$(O r11)
job 11 RUN=r11 DATA_CHECK=1 PROMPTS=$R/runs/data/p7.jsonl GEN_DIR=$G \
  DATA_DIR=$R/runs/data/sft11 AB=0 RESUME_TEST=0; RC=$?
check "11: export excluded in-domain + every train_exclude_* (name order)" grep -q "export_llamafactory .*sft11 .*--exclude-questions $R/runs/data/eval/indomain.jsonl $R/runs/data/eval/train_exclude_neardup.jsonl $R/runs/data/eval/train_exclude_sqav2.jsonl\$" "$STUB_LOG/py.txt"
check "11: rc 0 + TRAIN_DONE" [ "$RC" -eq 0 -a -f "$H/TRAIN_DONE" ]
job 11b RUN=r11b DATA_CHECK=1 PROMPTS=$R/runs/data/p7.jsonl GEN_DIR=$G \
  DATA_DIR=$R/runs/data/sft11 AB=0 RESUME_TEST=0; RC=$?
check "11: next job: data ready with all exclusions, no second export" bash -c "[ $RC -eq 0 ] && [ \$(grep -c 'sft11 ' $STUB_LOG/py.txt) -eq 1 ]"
rm -f "$R/runs/data/eval/train_exclude_"*.jsonl

# 12. run lock: copies on two nodes never run at once. Live holder -> exit 0, no
# training; stale holder (hard-killed) -> taken over; lock released at exit,
# also after a USR1 stop.
H=$(O r12); mkdir -p "$H/RUN_LOCK"; echo "job=other node=stud-3 since=x" > "$H/RUN_LOCK/owner"
touch "$H/RUN_LOCK/heartbeat"
: > "$STUB_LOG/lf_calls.txt"
job 12a RUN=r12 NODE_OUT=$T/node/r12 AB=0 RESUME_TEST=0; RC=$?
check "12: live lock -> rc 0, no training" [ "$RC" -eq 0 -a ! -s "$STUB_LOG/lf_calls.txt" -a ! -f "$H/TRAIN_DONE" ]
check "12: live lock logged, lock untouched" bash -c "grep -q 'run lock held by job=other node=stud-3' $H/events.log && grep -q '^job=other ' $H/RUN_LOCK/owner"
touch -d '-20 min' "$H/RUN_LOCK/heartbeat"
job 12b RUN=r12 NODE_OUT=$T/node/r12 AB=0 RESUME_TEST=0; RC=$?
check "12: stale lock taken over, trained to the end" bash -c "[ $RC -eq 0 ] && [ -f $H/TRAIN_DONE ] && grep -q 'stale run lock of job=other' $H/events.log"
check "12: lock released at exit" test ! -e "$H/RUN_LOCK"
H=$(O r12c)
( export SLURM_JOB_ID=th$$-12c RUN=r12c NODE_OUT=$T/node/r12c AB=0 RESUME_TEST=0 STUB_STEP_S=0.5
  . "$R/jobs/sft/_common.sh" > /dev/null; . "$R/jobs/sft/train_lib.sh"; train_main ) > "$T/job-12c.log" 2>&1 &
J=$!
for _ in $(seq 60); do [ -f "$H/RUN_LOCK/owner" ] && break; sleep 0.5; done
check "12: holder writes owner + heartbeat" bash -c "grep -q '^job=th$$-12c ' $H/RUN_LOCK/owner && test -f $H/RUN_LOCK/heartbeat"
job 12d RUN=r12c NODE_OUT=$T/node/r12d AB=0 RESUME_TEST=0; RC=$?
check "12: second copy while the first runs -> exits" bash -c "[ $RC -eq 0 ] && grep -q 'run lock held by job=th$$-12c' $H/events.log"
sleep 2; kill -USR1 "$J"; wait "$J"
check "12: USR1-stopped holder released the lock" test ! -e "$H/RUN_LOCK"

# 13. node switch: a node's leftover checkpoint-10 is behind home's
# checkpoint-20 (trained on the other node) -> home's is restored and resumed
H=$(O r13); N13=$T/node/r13
mkdir -p "$N13/checkpoint-10" "$H/resume/checkpoint-20"
python3 - "$N13/checkpoint-10" "$H/resume/checkpoint-20" <<'PYEOF'
import json, sys
from pathlib import Path
for d, s in zip(sys.argv[1:], (10, 20)):
    p = Path(d); (p / "model.safetensors").write_text("w"); (p / f"global_step{s}").mkdir()
    (p / "trainer_state.json").write_text(json.dumps({"global_step": s, "epoch": s / 10, "log_history": []}))
PYEOF
touch "$H/resume/checkpoint-20/COMPLETE"; touch -d '-5 min' "$N13/checkpoint-10/trainer_state.json"
echo '{"current_steps": 20, "loss": 1.0}' > "$H/trainer_log.jsonl"; echo '{"current_steps": 10, "loss": 1.5}' > "$N13/trainer_log.jsonl"
: > "$STUB_LOG/lf_calls.txt"
job 13 RUN=r13 NODE_OUT=$N13 AB=0 RESUME_TEST=0 ZERO=z3; RC=$?
check "13: home's newer checkpoint restored over the node's" bash -c "grep -q 'node has checkpoint-10, home has newer checkpoint-20' $H/events.log && grep -q 'restoring checkpoint-20 from home' $H/events.log"
check "13: resumed from checkpoint-20, finished" bash -c "grep -q 'resume_from_checkpoint=$N13/checkpoint-20' $STUB_LOG/lf_calls.txt && [ $RC -eq 0 ] && [ -f $H/TRAIN_DONE ]"

# 14. extra sets (user decision 2026-12-28): at the first filter a complete
# extra set is pinned and filtered with the main one (records + one merged
# prompt map); one not generated yet is left out for good (a later job does not
# re-filter when it completes)
G14=$R/runs/gen/t14; X1=$R/runs/gen/x14a; X2=$R/runs/gen/x14b; mkdir -p "$G14" "$X1" "$X2"
printf '{"question_id":"a","source":"s"}\n{"question_id":"b","source":"s"}\n' > "$R/runs/data/p14.jsonl"
printf '{"question_id":"a"}\n{"question_id":"b"}\n' > "$G14/done.jsonl"; echo '{"question_id":"a"}' > "$G14/records-00000.jsonl"
printf '{"question_id":"x1","source":"s"}' > "$R/runs/data/px14a.jsonl"   # no final newline
echo '{"question_id":"x1"}' > "$X1/done.jsonl"; echo '{"question_id":"x1"}' > "$X1/records-00000.jsonl"
echo '{"question_id":"y1","source":"s"}' > "$R/runs/data/px14b.jsonl"     # x14b: nothing generated
echo "runs/data/px14b.jsonl:runs/gen/x14b" > "$G14/extra_candidates.txt"
data14() { project_env || return 1; serve() { SERVE_URL=http://stub; SERVE_PID=; }; stop_server() { :; }; data_stage; }
: > "$STUB_LOG/py.txt"
job 14 RUN=r14 DATA_CHECK=1 PROMPTS=$R/runs/data/p14.jsonl GEN_DIR=$G14 EXCLUDE=$R/runs/data/eval/ex7.jsonl \
  DATA_DIR=$R/runs/data/sft14 EXTRA_GEN="runs/data/px14a.jsonl:runs/gen/x14a" ENTRY=data14; RC=$?
H=$(O r14)
check "14: data stage rc 0" [ "$RC" -eq 0 ]
check "14: only the complete extra set pinned" bash -c "[ \"\$(cat $G14/extra_sets.txt)\" = '$R/runs/data/px14a.jsonl:$X1' ]"
check "14: incomplete set logged as left out" grep -q "extra set $X2: not ready (data_ready rc=12)" "$T/job-14.log"
check "14: no cache seed without extra caches" bash -c "! grep -q cache_seed $STUB_LOG/py.txt"
check "14: filter got main + extra records, merged prompts" grep -q "sft.filter .*records=\[$G14,$X1\] .*prompts=$G14/prompts_filter.jsonl" "$STUB_LOG/py.txt"
check "14: merged prompt map = 3 questions, newline-safe" bash -c "[ \$(wc -l < $G14/prompts_filter.jsonl) -eq 3 ] && grep -q x1 $G14/prompts_filter.jsonl"
check "14: exported after the filter" grep -q "export_llamafactory .*sft14" "$STUB_LOG/py.txt"
echo '{"question_id":"y1"}' > "$X2/done.jsonl"; echo '{"question_id":"y1"}' > "$X2/records-00000.jsonl"
job 14b RUN=r14 DATA_CHECK=1 PROMPTS=$R/runs/data/p14.jsonl GEN_DIR=$G14 EXCLUDE=$R/runs/data/eval/ex7.jsonl \
  DATA_DIR=$R/runs/data/sft14 EXTRA_GEN="runs/data/px14a.jsonl:runs/gen/x14a" ENTRY=data14; RC=$?
check "14: later job: pinned set kept, no re-filter / re-export" bash -c "[ $RC -eq 0 ] && [ \$(grep -c 'sft.filter' $STUB_LOG/py.txt) -eq 1 ] && [ \$(grep -c 'sft14' $STUB_LOG/py.txt) -eq 1 ]"
# a filter output of the old policy is filtered again; the extra set's cache seeds it
echo '{"key": "k"}' > "$X1/filtered.cache.jsonl"
python3 - "$G14/filtered.stats.json" <<'PYEOF2'
import json, sys; p = sys.argv[1]; s = json.load(open(p)); s["filter_policy"] = "trajectory"; json.dump(s, open(p, "w"))
PYEOF2
job 14c RUN=r14 DATA_CHECK=1 PROMPTS=$R/runs/data/p14.jsonl GEN_DIR=$G14 EXCLUDE=$R/runs/data/eval/ex7.jsonl \
  DATA_DIR=$R/runs/data/sft14 ENTRY=data14; RC=$?
check "14: old-policy filter output -> filtered again (pinned set kept)" bash -c "[ $RC -eq 0 ] && [ \$(grep -c 'sft.filter .*records=\[$G14,$X1\]' $STUB_LOG/py.txt) -eq 2 ]"
check "14: extra set's score cache seeds the filter" grep -q "cache_seed=\[$X1/filtered.cache.jsonl\]" "$STUB_LOG/py.txt"

echo "---"; [ "$FAILS" -eq 0 ] && echo "ALL OK" || { echo "$FAILS FAILED"; for f in "$T"/job-*.log; do echo "== $f"; tail -15 "$f"; done; }
exit "$FAILS"
