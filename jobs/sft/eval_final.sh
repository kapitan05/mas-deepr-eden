#!/bin/bash
# Final benchmarks for one model (plan Milestone 4): FRAMES 824, ResearchQA
# 776, HealthBench 1000, SimpleQA 1000, SQAv2 100. Protocols, metrics and deviations:
# src/mas_deepr_eden/sft/eval_final.py. Board task (W1; W2 for TP=2 models):
#
#   MODEL_LABEL  required -> runs/eval_final/<MODEL_LABEL>/<bench>/
#   TASK_PROFILE / MODEL_PROFILE   serving + generation profile (required unless
#                GRADE_ONLY=1)
#   GRADE_ONLY   1 = skip policy server & MCP completely, only run the judge on
#                already-saved (or PUBLISHED_SOURCE-converted) answers
#   PUBLISHED_SOURCE  "drtulu" = convert pinned rl-research/DR-Tulu-8B-results
#                answers into gen/ before grading and compute judge_agreement.json
#                (DRTULU_SOURCE_DIR optional local override; no frames bench)
#   MODEL        HF id or weights dir (default: the profile's model)
#   MODEL_FILE   repo-relative file whose first line is the weights dir / HF id
#                (e.g. runs/sft/qwen3-4b/FINAL_MODEL), read at start
#   BENCHES      default "frames research_qa healthbench simpleqa sqav2" (or the
#                four published benches for PUBLISHED_SOURCE=drtulu); a subset
#                runs in parallel with other tasks of the same label (one task
#                per bench): each task copies only its own benches +
#                logs/<benches> to and from home, and DONE comes when every
#                bench in LABEL_BENCHES has results
#   CONC         generation concurrency (default 32); JUDGE_CONC (default 64)
#   LIMIT        first N questions of each set (smoke runs; use their own label)
#   GEN_SET      extra generate --set KEY=VALUE words (protocol stays logged)
#   EVAL_HOME_DIR / EVAL_SETS_DIR / EVAL_WANDB=0   tracking runs (track_final.sh):
#                results dir instead of runs/eval_final/<label>, the tracking
#                subsets instead of the final sets, no eval-final W&B run; no
#                RESULTS.tsv row, no HF backup
#   GEN_MAX_TOKENS  per-call completion cap (default: the profile's
#                max_completion_len; base Qwen3-8B thinking can loop to the
#                32k context, 2026-12-27 smoke: 2/66 calls, 7 min each)
#
# 1. policy phase: vLLM serves the model -> preflight (chat + tools) -> MCP
#    tools -> generation per bench (resumable; gen/GEN_DONE when complete)
# 2. judge phase: gpt-oss-120b (node-local weights) -> eval_final grade per
#    bench -> per_question.jsonl + results.json (+ W&B eval-final-<label>)
# 3. RESULTS.tsv over all models; DONE when every bench has results.json.
# Work happens node-local ($LOCAL) and is mirrored to Eden home after each
# step and every MIRROR_EVERY_S. Exit 0 = DONE, 75 = stopped/partial (the
# board runs it again later), else a failed attempt.
set -uo pipefail

SRC=${SRC:-${CODE:-$HOME/mas-deepr-eden}}
. "$SRC/jobs/sft/_common.sh"
. "$SRC/jobs/sft/_profile.sh"

GRADE_ONLY=${GRADE_ONLY:-0}
PUBLISHED_SOURCE=${PUBLISHED_SOURCE:-}
PROFILE=${MODEL_PROFILE:-${TASK_PROFILE:-}}
[ -n "${MODEL_LABEL:-}" ] || { echo "eval_final: MODEL_LABEL required"; exit 2; }
case "$MODEL_LABEL" in *[!A-Za-z0-9._-]*) echo "eval_final: bad MODEL_LABEL"; exit 2 ;; esac
if [ "$GRADE_ONLY" = 1 ]; then
  if [ -n "$PROFILE" ]; then
    load_profile_vars "$PROFILE" || exit 1
  else
    PROFILE_NAME=${PROFILE_NAME:-${PUBLISHED_SOURCE:-grade-only}}
    PROFILE_MODEL_ID=${MODEL:-}
    [ -z "$PROFILE_MODEL_ID" ] && [ "$PUBLISHED_SOURCE" = drtulu ] && PROFILE_MODEL_ID="rl-research/DR-Tulu-8B"
    PROFILE_MODEL_ID=${PROFILE_MODEL_ID:-$MODEL_LABEL}
    PROFILE_TP=1
    PROFILE_MAX_COMPLETION_LEN=""
    PROFILE_TEMPERATURE=""
    PROFILE_TOP_P=""
    PROFILE_TOP_K=""
    PROFILE_MIN_P=""
    PROFILE_PRESENCE_PENALTY=""
  fi
else
  [ -n "$PROFILE" ] || { echo "eval_final: TASK_PROFILE or MODEL_PROFILE required"; exit 2; }
  load_profile_vars "$PROFILE" || exit 1
fi

if [ -n "${MODEL_FILE:-}" ]; then
  MF=$MODEL_FILE; [[ "$MF" = /* ]] || MF=$REPO/$MF
  [ -s "$MF" ] || { echo "eval_final: MODEL_FILE $MF missing"; exit 75; }
  MODEL=$(head -1 "$MF" | tr -d '[:space:]')
fi
MODEL=${MODEL:-$PROFILE_MODEL_ID}
if [ "$GRADE_ONLY" != 1 ]; then
  case "$MODEL" in /*|runs/*) [[ "$MODEL" = /* ]] || MODEL=$REPO/$MODEL
    ls "$MODEL"/*.safetensors > /dev/null 2>&1 || { echo "eval_final: no weights in $MODEL"; exit 1; } ;;
  esac
fi

ALL_BENCHES="frames research_qa healthbench simpleqa sqav2"
if [ "$PUBLISHED_SOURCE" = drtulu ]; then
  LABEL_BENCHES=${LABEL_BENCHES:-"research_qa healthbench simpleqa sqav2"}
else
  LABEL_BENCHES=${LABEL_BENCHES:-$ALL_BENCHES}
fi
BENCHES=${BENCHES:-$LABEL_BENCHES}
for b in $BENCHES; do
  case " $ALL_BENCHES " in *" $b "*) ;; *) echo "eval_final: unknown bench '$b'"; exit 2 ;; esac
  if [ "$PUBLISHED_SOURCE" = drtulu ] && [ "$b" = frames ]; then
    echo "eval_final: drtulu published source has no 'frames' bench"
    exit 2
  fi
done
# A subset of benches (parallel per-bench tasks) keeps its own log folder.
BENCH_TAG=""
[ "$(printf '%s\n' $BENCHES | sort -u | xargs)" = "$(printf '%s\n' $LABEL_BENCHES | sort -u | xargs)" ] \
  || BENCH_TAG=$(printf '%s+' $BENCHES); BENCH_TAG=${BENCH_TAG%+}
CONC=${CONC:-32}
JUDGE_CONC=${JUDGE_CONC:-64}
GEN_MAX_TOKENS=${GEN_MAX_TOKENS:-$PROFILE_MAX_COMPLETION_LEN}
JUDGE_MODEL=${JUDGE_MODEL:-openai/gpt-oss-120b}
JUDGE_HF_HOME=${JUDGE_HF_HOME:-/tmp/$USER-hf}
MIRROR_EVERY_S=${MIRROR_EVERY_S:-900}
MIN_JUDGE_LEFT_S=${MIN_JUDGE_LEFT_S:-2700}
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
if [ "$GRADE_ONLY" = 1 ]; then
  TP=1
else
  TP=${EVAL_TP:-$PROFILE_TP}
fi
[ "${#GPUS[@]}" -ge "$TP" ] || { echo "eval_final: TP=$TP needs $TP GPUs, have ${GPUS[*]}"; exit 2; }

HOME_ROOT=${EVAL_HOME_DIR:-$REPO/runs/eval_final/$MODEL_LABEL}
OUT=$LOCAL/eval_final/$MODEL_LABEL
LOGS=$OUT/logs${BENCH_TAG:+/$BENCH_TAG}
SETS_DIR=${EVAL_SETS_DIR:-$REPO/runs/data/eval_final}
mkdir -p "$OUT" "$LOGS" "$HOME_ROOT"
export WANDB_DIR=$LOCAL/wandb WANDB_PROJECT=${WANDB_PROJECT:-mas-deepr-eden}
export FLASHINFER_WORKSPACE_BASE=$LOCAL
mkdir -p "$WANDB_DIR"
# Policy weights: ~/hf (Lustre) by default; TP>1 models (the 235B teacher,
# ~125 GB) or POLICY_HF_HOME=local -> node-local /tmp/$USER-hf, as generate.sbatch.
case "${POLICY_HF_HOME:-}" in
  local) HF_HOME=${NODE_HF_HOME:-/tmp/$USER-hf} ;;
  "") [ "$TP" -gt 1 ] && HF_HOME=${NODE_HF_HOME:-/tmp/$USER-hf} ;;
  *) HF_HOME=$POLICY_HF_HOME ;;
esac
export HF_HOME; mkdir -p "$HF_HOME"

# One label = one model: never mix runs of two models in one directory.
IDENT="$MODEL|$PROFILE_NAME"
if [ -s "$HOME_ROOT/MODEL" ] && [ "$(head -1 "$HOME_ROOT/MODEL")" != "$IDENT" ]; then
  echo "eval_final: $HOME_ROOT holds runs of '$(head -1 "$HOME_ROOT/MODEL")', not '$IDENT'"
  exit 2
fi
echo "$IDENT" > "$HOME_ROOT/MODEL"
# Same for the sampling protocol: a run never resumes under other settings.
if [ "$GRADE_ONLY" = 1 ]; then
  PROTO="grade_only=1 published_source=${PUBLISHED_SOURCE:-manual}"
else
  PROTO="temperature=$PROFILE_TEMPERATURE top_p=${PROFILE_TOP_P:-} top_k=${PROFILE_TOP_K:-} min_p=${PROFILE_MIN_P:-} presence_penalty=${PROFILE_PRESENCE_PENALTY:-} max_tokens=${GEN_MAX_TOKENS:-none} gen_set=${GEN_SET:-}"
fi
if [ -s "$HOME_ROOT/PROTOCOL" ] && [ "$(cat "$HOME_ROOT/PROTOCOL")" != "$PROTO" ]; then
  echo "eval_final: $HOME_ROOT was run with '$(cat "$HOME_ROOT/PROTOCOL")', not '$PROTO' (new label or delete it)"
  exit 2
fi
echo "$PROTO" > "$HOME_ROOT/PROTOCOL"

echo "eval_final: label=$MODEL_LABEL profile=$PROFILE_NAME model=$MODEL tp=$TP gpus=${GPUS[*]}" \
  "benches=[$BENCHES] conc=$CONC limit=${LIMIT:-all} $PROTO code=${CODE_REV:-?}"

# What this task owns on home: its benches, its logs, a smoke's own sets. Only
# these are copied either way, so parallel tasks of one label never overwrite
# each other's newer files with stale copies.
OWN=($BENCHES "logs${BENCH_TAG:+/$BENCH_TAG}" ${LIMIT:+sets})
# Resume: what earlier attempts finished (gen shards, grade caches, results).
for p in "${OWN[@]}"; do
  [ -d "$HOME_ROOT/$p" ] || continue
  mkdir -p "$OUT/$p"
  timeout -s KILL 900 rsync -a "$HOME_ROOT/$p"/ "$OUT/$p"/ 2>/dev/null || true
done

. "${MAS_ENV_SH:-$SRC/jobs/sft/_mas_env.sh}"   # venv + mas-deepr clone + start_mcp
PY=${PY:-$UV_PROJECT_ENVIRONMENT/bin/python}
ELOG=$LOGS EVAL_WORKER=final
. "$SRC/jobs/sft/eval_lib.sh"   # serve, stop_server, ensure_mcp, run_gen, eval_stop
rm -f "$EVAL_STOP_FILE"

mirror() {  # node-local -> Eden home (never fatal: a hung OST must not kill us)
  local p
  for p in "${OWN[@]}"; do
    [ -d "$OUT/$p" ] || continue
    mkdir -p "$HOME_ROOT/$p" && timeout -s KILL 600 rsync -a --exclude DONE "$OUT/$p"/ "$HOME_ROOT/$p"/ \
      || echo "eval_final: mirror warning $p (non-fatal)"
  done
}
PIDS=()
MIRROR_PID=""
POLICY_PID=""
JUDGE_PID=""
cleanup() {
  [ -n "$MIRROR_PID" ] && kill "$MIRROR_PID" 2>/dev/null
  cleanup_pids "${PIDS[@]}" ${POLICY_PID:+"$POLICY_PID"} ${JUDGE_PID:+"$JUDGE_PID"}
  mirror
}
trap cleanup EXIT
trap eval_stop USR1 TERM   # stop file + USR1 to the running generate / grade
( while sleep "$MIRROR_EVERY_S"; do mirror; done ) & MIRROR_PID=$!

left_s() {  # seconds until the worker job ends (TASK_DEADLINE), else large
  [ -n "${TASK_DEADLINE:-}" ] && echo $(( TASK_DEADLINE - $(date +%s) )) || echo 999999
}

# -- 0. sets ---------------------------------------------------------------------
if [ -z "${EVAL_SETS_DIR:-}" ] && [ ! -s "$SETS_DIR/manifest.json" ]; then
  echo "eval_final: building the final sets (pinned checksums)"
  (cd "$REPO" && "$PY" -m mas_deepr_eden.sft.eval_final build-sets \
    --benchmarks-dir runs/data/benchmarks --out-dir runs/data/eval_final \
    --tracking-dir runs/data/eval) || exit 1
fi
case " $BENCHES " in *" sqav2 "*)   # gated rubric file (runs/data/benchmarks/sqav2)
  umask 077   # dataset terms: no redistribution -> set, answers, judge logs private
  [ -s "$SETS_DIR/sqav2.jsonl" ] || [ -n "${EVAL_SETS_DIR:-}" ] || (cd "$REPO" && "$PY" -m mas_deepr_eden.sft.eval_final \
    build-sqav2 --out-dir runs/data/eval_final) || exit 1 ;;
esac
if [ -n "${LIMIT:-}" ]; then   # smoke: the first LIMIT questions, own sets dir
  mkdir -p "$OUT/sets"
  for b in $BENCHES; do head -n "$LIMIT" "$SETS_DIR/$b.jsonl" > "$OUT/sets/$b.jsonl"; done
  SETS_DIR=$OUT/sets
fi
"$PY" -m mas_deepr_eden.sft.preflight --out "$LOGS/preflight.jsonl" files \
  $(for b in $BENCHES; do echo "$SETS_DIR/$b.jsonl"; done) \
  "$SRC/sft/configs/eval_gen.yaml" "$SRC/sft/configs/eval_ckpt.yaml" || exit 1

failed=0
# -- 1. policy phase (or published-answers conversion in GRADE_ONLY=1) -----------
if [ "$GRADE_ONLY" = 1 ]; then
  if [ "$PUBLISHED_SOURCE" = drtulu ]; then
    for b in $BENCHES; do
      stopping && break
      [ -f "$OUT/$b/gen/GEN_DONE" ] && continue
      elog "$b: converting DR-Tulu published answers -> $OUT/$b/gen"
      conv_extra=()
      [ -n "${DRTULU_SOURCE_DIR:-}" ] && conv_extra+=(--source-dir "$DRTULU_SOURCE_DIR")
      [ -n "${LIMIT:-}" ] && conv_extra+=(--allow-subset)
      [ "${DRTULU_NO_VERIFY:-0}" = 1 ] && conv_extra+=(--no-verify)
      "$PY" -m mas_deepr_eden.sft.drtulu_published convert \
        --bench "$b" --sets-dir "$SETS_DIR" --bench-dir "$OUT/$b" \
        "${conv_extra[@]}" >> "$LOGS/convert-$b.log" 2>&1
      rc=$?
      if [ "$rc" -ne 0 ]; then
        elog "$b: drtulu convert failed (rc=$rc):"
        tail -10 "$LOGS/convert-$b.log"
        failed=1
        break
      fi
      mirror
    done
  else
    for b in $BENCHES; do
      if [ ! -f "$OUT/$b/gen/GEN_DONE" ]; then
        elog "$b: GRADE_ONLY=1 requires existing $OUT/$b/gen/GEN_DONE"
        failed=1
      fi
    done
  fi
else
  need_gen=()
  for b in $BENCHES; do [ -f "$OUT/$b/gen/GEN_DONE" ] || need_gen+=("$b"); done
  if [ ${#need_gen[@]} -gt 0 ]; then
    think_bool=$PROFILE_THINKING_BOOL; disable_bool=$PROFILE_DISABLE_THINKING_BOOL
    serve_extra=(); preflight_extra=()
    [ -n "$PROFILE_REASONING_PARSER" ] && serve_extra+=(--reasoning-parser "$PROFILE_REASONING_PARSER")
    if [ -n "$PROFILE_CHAT_TEMPLATE" ]; then
      tpl=$PROFILE_CHAT_TEMPLATE; [[ "$tpl" = /* ]] || tpl=$SRC/$tpl
      serve_extra+=(--chat-template "$tpl")
    fi
    [ "$TP" -gt 1 ] && serve_extra+=(--tensor-parallel-size "$TP")
    [ "$think_bool" = true ] && preflight_extra+=(--thinking)
    [ "$disable_bool" = true ] && preflight_extra+=(--disable-thinking)
    policy_gpus=$(IFS=,; echo "${GPUS[*]:0:$TP}")
    elog "policy: serving $MODEL on gpus $policy_gpus (gen: ${need_gen[*]})"
    serve policy "$MODEL" "$policy_gpus" "${SERVE_TIMEOUT:-2400}" --served-model-name policy \
      --max-model-len "$PROFILE_MAX_MODEL_LEN" --gpu-memory-utilization "$PROFILE_GPU_MEM_UTIL" \
      --enable-auto-tool-choice --tool-call-parser "$PROFILE_TOOL_PARSER" "${serve_extra[@]}" \
      || exit 1
    POLICY_PID=$SERVE_PID; POLICY_URL=$SERVE_URL
    "$PY" -m mas_deepr_eden.sft.preflight --out "$LOGS/preflight.jsonl" chat \
      --url "$POLICY_URL" --model policy --tools "${preflight_extra[@]}" || exit 1
    ensure_mcp || { elog "MCP tools not working -> stop before any question"; exit 1; }
    gen_extra=(--set thinking="$think_bool" --set disable_thinking_in_request="$disable_bool"
               --set temperature="$PROFILE_TEMPERATURE" --set concurrency="$CONC")
    [ -n "$PROFILE_TOP_P" ] && gen_extra+=(--set top_p="$PROFILE_TOP_P")
    [ -n "${GEN_MAX_TOKENS:-}" ] && gen_extra+=(--set max_tokens="$GEN_MAX_TOKENS")
    [ -n "${PROFILE_TOP_K:-}" ] && gen_extra+=(--set top_k="$PROFILE_TOP_K")
    [ -n "${PROFILE_MIN_P:-}" ] && gen_extra+=(--set min_p="$PROFILE_MIN_P")
    [ -n "${PROFILE_PRESENCE_PENALTY:-}" ] && gen_extra+=(--set presence_penalty="$PROFILE_PRESENCE_PENALTY")
    for w in ${GEN_SET:-}; do gen_extra+=(--set "$w"); done
    for b in "${need_gen[@]}"; do
      stopping && break
      ensure_mcp || { elog "$b: MCP tools down"; failed=1; break; }
      elog "$b: generating ($(wc -l < "$SETS_DIR/$b.jsonl") questions)"
      mkdir -p "$OUT/$b/gen"
      OBS_WANDB=0 run_gen --config "$SRC/sft/configs/eval_gen.yaml" \
        --set prompts="$SETS_DIR/$b.jsonl" --set out_dir="$OUT/$b/gen" \
        --set teacher_base_urls="$POLICY_URL" --set mcp_server_url="$MCP_URL" \
        --set run_id="final-$MODEL_LABEL-$b" "${gen_extra[@]}" >> "$LOGS/gen-$b.log" 2>&1
      rc=$?
      elog "$b: generate rc=$rc ($(wc -l < "$OUT/$b/gen/done.jsonl" 2>/dev/null || echo 0) done," \
        "$(wc -l < "$OUT/$b/gen/failed.jsonl" 2>/dev/null || echo 0) failed)"
      case $rc in
        0) printf '%s\n' "$MODEL" "$PROFILE_NAME" "$(date +%FT%T)" > "$OUT/$b/gen/GEN_DONE" ;;
        3) break ;;                                   # stopped: resume next time
        *) tail -5 "$LOGS/gen-$b.log"; failed=1; break ;;   # 2 = policy down
      esac
      mirror
    done
    stop_server "$POLICY_PID"; POLICY_PID=""
    stop_server "${MCP_PID:-}"
    mirror
  fi
fi

# -- 2. judge phase --------------------------------------------------------------
need_grade=()
for b in $BENCHES; do
  [ -f "$OUT/$b/gen/GEN_DONE" ] && [ ! -s "$OUT/$b/results.json" ] && need_grade+=("$b")
done
if [ ${#need_grade[@]} -gt 0 ] && ! stopping; then
  cached=$JUDGE_HF_HOME/hub/models--${JUDGE_MODEL/\//--}
  free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
  if [ "$(left_s)" -lt "$MIN_JUDGE_LEFT_S" ]; then
    elog "judge: only $(left_s) s left -> grading next time"
  elif [ ! -d "$cached/snapshots" ] && [ "$free_gb" -lt "${JUDGE_MIN_FREE_GB:-80}" ]; then
    elog "judge: weights not on this node and /tmp has ${free_gb} GB -> no grading"; failed=1
  else
    attn=$(cat "$REPO/runs/vllm_backend_gptoss" 2>/dev/null)
    [ -n "$attn" ] && [ "$attn" != default ] && attn="--attention-backend $attn" || attn=""
    elog "judge: serving $JUDGE_MODEL on gpu ${GPUS[0]} (grade: ${need_grade[*]})"
    # shellcheck disable=SC2086
    if HF_HOME=$JUDGE_HF_HOME serve judge "$JUDGE_MODEL" "${GPUS[0]}" 3600 \
        --max-model-len 65536 --gpu-memory-utilization 0.92 $attn; then
      JUDGE_PID=$SERVE_PID; JUDGE_URL=$SERVE_URL
      if "$PY" -m mas_deepr_eden.sft.preflight --out "$LOGS/preflight.jsonl" chat \
          --url "$JUDGE_URL" --model "$JUDGE_MODEL"; then
        for b in "${need_grade[@]}"; do
          stopping && break
          elog "$b: grading"
          extra=(); [ -n "${LIMIT:-}" ] || [ "${EVAL_WANDB:-1}" = 0 ] || extra+=(--wandb)
          "$PY" -m mas_deepr_eden.sft.eval_final grade --bench "$b" --bench-dir "$OUT/$b" \
            --sets-dir "$SETS_DIR" --eval-config "$SRC/sft/configs/eval_ckpt.yaml" \
            --judge judge_base_url="$JUDGE_URL" --judge judge_model="$JUDGE_MODEL" \
            --judge judge_self_hosted=true --model-label "$MODEL_LABEL" \
            --model-id "$MODEL" --profile "$PROFILE_NAME" --concurrency "$JUDGE_CONC" \
            "${extra[@]}" >> "$LOGS/grade-$b.log" 2>&1 &
          gpid=$!; echo "$gpid" > "$LOCAL/gen-grade.pid"
          while true; do wait "$gpid"; rc=$?; kill -0 "$gpid" 2>/dev/null || break; done
          rm -f "$LOCAL/gen-grade.pid"
          tail -2 "$LOGS/grade-$b.log"
          case $rc in
            0) elog "$b: graded" ;;
            3) elog "$b: grading stopped (resumes from grades.cache.jsonl)"; break ;;
            2|4) if [ "$GRADE_ONLY" = 1 ]; then
                   elog "$b: saved/published answers unusable (rc=$rc, GRADE_ONLY=1 -> kept)"
                 else
                   bad=gen.bad-$(date +%s)   # home too, else the next attempt re-seeds it
                   elog "$b: generation unusable (rc=$rc) -> $b/$bad, regenerate next time"
                   mv "$OUT/$b/gen" "$OUT/$b/$bad"
                   timeout -s KILL 300 mv "$HOME_ROOT/$b/gen" "$HOME_ROOT/$b/$bad" 2>/dev/null
                 fi
                 failed=1 ;;
            *) elog "$b: grading failed rc=$rc"; failed=1 ;;
          esac
          mirror
        done
      else
        failed=1
      fi
      stop_server "$JUDGE_PID"; JUDGE_PID=""
    else
      failed=1
    fi
  fi
fi

# -- 2b. judge agreement for DR-Tulu published answers (CPU, after judge stop) --
if [ "$PUBLISHED_SOURCE" = drtulu ] && ! stopping; then
  for b in $BENCHES; do
    case "$b" in healthbench|research_qa|simpleqa) ;; *) continue ;; esac
    [ -s "$OUT/$b/per_question.jsonl" ] && [ ! -s "$OUT/$b/judge_agreement.json" ] || continue
    elog "$b: computing judge agreement vs published DR-Tulu eval_results"
    agree_extra=()
    [ -n "${DRTULU_SOURCE_DIR:-}" ] && agree_extra+=(--source-dir "$DRTULU_SOURCE_DIR")
    [ -n "${LIMIT:-}" ] && agree_extra+=(--allow-partial)
    [ "${DRTULU_NO_VERIFY:-0}" = 1 ] && agree_extra+=(--no-verify)
    if ! "$PY" -m mas_deepr_eden.sft.drtulu_published agreement \
        --bench "$b" --bench-dir "$OUT/$b" "${agree_extra[@]}" \
        >> "$LOGS/agreement-$b.log" 2>&1; then
      elog "$b: judge agreement failed (see agreement-$b.log)"
      tail -5 "$LOGS/agreement-$b.log"
      failed=1
    fi
  done
fi

# -- 3. results ------------------------------------------------------------------
mirror
missing=()
for b in $BENCHES; do
  [ -s "$HOME_ROOT/$b/results.json" ] || { missing+=("$b"); continue; }
  if [ "$PUBLISHED_SOURCE" = drtulu ]; then
    case "$b" in
      healthbench|research_qa|simpleqa)
        [ -s "$HOME_ROOT/$b/judge_agreement.json" ] || missing+=("$b:agreement") ;;
    esac
  fi
done
[ -n "${EVAL_HOME_DIR:-}" ] || (cd "$REPO" && "$PY" -m mas_deepr_eden.sft.eval_final summary --root runs/eval_final) \
  > /dev/null 2>&1 || echo "eval_final: summary warning"
if [ ${#missing[@]} -eq 0 ] && [ "$failed" -eq 0 ] && [ -z "${LIMIT:-}" ]; then
  label_missing=()
  for b in $LABEL_BENCHES; do
    [ -s "$HOME_ROOT/$b/results.json" ] || { label_missing+=("$b"); continue; }
    if [ "$PUBLISHED_SOURCE" = drtulu ]; then
      case "$b" in
        healthbench|research_qa|simpleqa)
          [ -s "$HOME_ROOT/$b/judge_agreement.json" ] || label_missing+=("$b:agreement") ;;
      esac
    fi
  done
  if [ ${#label_missing[@]} -gt 0 ]; then
    elog "benches [$BENCHES] complete; $MODEL_LABEL still needs ${label_missing[*]} (other tasks)"
    exit 0
  fi
  touch "$HOME_ROOT/DONE"
  if [ -z "${EVAL_HOME_DIR:-}" ] && [ -n "${HF_BACKUP_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
    timeout -s KILL 900 "$PY" -m mas_deepr_eden.sft.hf_backup --dir "$HOME_ROOT" \
      --repo "$HF_BACKUP_REPO" --path-in-repo "eval_final/$MODEL_LABEL" \
      --allow '*/results.json' '*/per_question.jsonl' '*/judge_agreement.json' '*DONE' \
      || echo "eval_final: HF backup warning (non-fatal)"
  fi
  elog "DONE: $HOME_ROOT ($(grep -c . "$REPO/runs/eval_final/RESULTS.tsv" 2>/dev/null) rows in RESULTS.tsv)"
  exit 0
fi
if [ ${#missing[@]} -eq 0 ] && [ "$failed" -eq 0 ]; then elog "smoke complete (LIMIT=$LIMIT)"; touch "$HOME_ROOT/DONE"; exit 0; fi
elog "not complete: missing results for ${missing[*]} (failed=$failed, stop=$(stopping && echo yes || echo no))"
[ "$failed" -eq 0 ] && exit 75
exit 1
