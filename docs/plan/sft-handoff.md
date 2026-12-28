# SFT handoff: decisions + state (2026-12-24)

Branch `sft-train-eval` (pushed to GitHub). Plan file:
`~/.claude/plans/my-goal-for-now-luminous-stallman-of-cdb81952-afd6-40df-898c-139d36b8420c.md`.
Runbook: `docs/plan/sft-train-runbook.md`.

## 2026-12-28: user decisions (binding; full list in Claude memory user-decisions-1228)

SFT data:
- Filter = step drop (`sft/configs/filter.yaml` `step_drop: true`): a flagged row is dropped alone, plus a Manager/Synthesizer row repeating its unsupported number/URL; a question stays with >= 1 clean Browser row. False hits fixed (digits glued or inside ids, DOIs the evidence shows). Stats report `kept_questions` and `kept_with_answer(_by_kind)` (questions keeping the Synthesizer answer). Old-policy filter output is re-filtered from the score cache (`data_ready --filter-policy step_drop`).
- +1,503 long-form rest questions (`runs/data/prompts_think_restlong.jsonl`, task `gen-8b-think-restlong`, stud-2, after the teacher HealthBench eval). Declared in `runs/gen/v3-think/extra_candidates.txt`; each main filter attempt takes them if their generation is complete, pinned in `extra_sets.txt` when the filter finishes; else SFT starts without them. Their score cache seeds the main filter.
- 5 epochs, exports epoch 1, 3 + final. After the tracking eval, `select_final.py` writes `runs/sft/qwen3-8b-think/FINAL_MODEL` (better of epoch 3 / final; tie -> final; `FINAL_MODEL.json` has the scores), which starts the 5 final SFT evals.

GRPO (branch `night/grpo-runner`; stage 1 queued only after PR #13 is merged):
- Stage 1: 100 steps, T 1.0, top_p 1.0, W&B on. Stage 2: the rest of the time (600 steps set), judge gemini-3.1-flash-lite (Gemini OpenAI-compatible endpoint, `GEMINI_API_KEY`; $0.25/$1.50 per 1M), judge spend cap $50 (ledger `runs/grpo/<run>/judge_cost.json`; at the cap the run finishes at that step). Rubric writing verified with a real call (`tools/grpo/judge_probe.py`).
- Tasks: `grpo-stage1/2-8b-think`, `track-eval-grpo-stage1/2-8b-think`, `eval-final-grpo-8b-think-{frames,rqa,hb,sqa,sqav2}`.

Evals: the DR-Tulu-8B row (their published answers graded with our judge) is built by Gemini on branch `agy/drtulu-row`, not here.

Other: skip folding test, commercial baselines, DSPy. Never add or change worker jobs without asking. Idle workers hold 3 h while a task for them waits on a prerequisite (`IDLE_HOLD_MIN=180`).

Tracking evals (user 2026-12-28, replaces in-domain 200 + FRAMES/RQA 100): the five final benchmarks, 100 questions each (FRAMES/ResearchQA = the old tracking ids, HealthBench/SimpleQA = first 100 of DR-Tulu's seed-42 order, SQAv2 all 100), final protocol + gpt-oss judge. `jobs/sft/track_final.sh` runs `eval_final.sh` per export (`EVAL_HOME_DIR=evals/step-N/track`, one per GPU), sets in `runs/data/eval_final/track` (0600), `evals/TRACKING.tsv` + W&B `track/*`; base/teacher rows from their full final results on the same ids. Tasks: `track-eval-sft-8b-think-e1`/`-e3` (W1, while training: `TRACK_ONLY=epoch-N`, done `evals/TRACKED-epoch-N`), `track-eval-sft-8b-think` (W2, after TRAIN_DONE, `SELECT_FINAL=1`: FINAL_MODEL = better mean of the 5), `track-eval-grpo-stage1/2-8b-think`.

Parked workers (user OK 2026-12-28): pending `wk-*` jobs not needed soon have nice 150000 (queue age keeps growing). The keeper (`ARM_ENABLE=1` in `runs/queue/config.env`) sets nice 0 just in time: SFT/GRPO continuity (< 3 h left in the job running it), W4 when `runs/sft/qwen3-8b-think/TRAIN_DONE` exists (2-node GRPO only after SFT), W1 for ready final/tracking evals (prio >= 60, max 2). A job that starts while the SFT/GRPO task still runs elsewhere waits as standby (no idle exit) and takes it over at the other job's end. Dry run: `python3 -I src/mas_deepr_eden/queue/keeper.py arm-plan` (login node). By hand: `scontrol update jobid=X nice=0`.

## 2026-12-27: switch to 8B thinking (4B dropped, user decision)
- Model: **Qwen3-8B, thinking** (profile `qwen3-8b-think`, LF template `qwen3`, cutoff 20480). Same recipe (lr 4e-5, batch 512 rows, A/B z3/z2), **5 epochs, pick epoch 3 vs 5** (exports 1, 3, final). The 4B checkpoint and the 4B HF weights were deleted; the 4B step-0/step-80 evals are kept.
- Data: pool = **every question the 4B run trained + validated on** (7,076 = v2-kept 7,190 minus the in-domain 200 and the 9 near-duplicates; `think_pool --all-kept`; ids checked equal to `runs/data/sft` records). Teacher **Qwen3-235B-A22B-Thinking-2507 AWQ** (TP=2): its native `reasoning_content` is kept per assistant turn and exported as `<think>…</think>` before every tool call and every final answer, in every role (Manager, Browser, Synthesizer). Generation round-trips earlier turns' reasoning to the teacher, so the context matches training. DR-Tulu has the same placement (think before each tool call and before the answer); its think text is written by GPT-5 as visible output (its system prompt asks for `<think>` tags).
- **Gate B is automatic** (user, 2026-12-27): `sft/think_gate.py`, run by `gen_task.sh` before any teacher GPU time, on the teacher probe report (`runs/probes/teacher-think/probe_report.json`). Thresholds: probe ≥40 done and ≤10% failed, valid tool calls ≥95%, thinking present ≥90% of turns, filter yield ≥0.45, ≤10% rows over the cutoff, ≥60 q/h. Pass → `APPROVED` (JSON, with the projected generation hours) and generation starts in the same slot; fail → `GATE_FAILED.json`, task parked. Override: `touch APPROVED` + `qctl release gen-8b-think`; `touch VETO` blocks.
- **Rest of v2 (user, 2026-12-27: eventually all 14,720):** `runs/data/prompts_think_rest.jsonl` = the 7,434 questions v2 rejected (`think_pool --all-hard`; with the main pool = all 14,510 v2 questions except the 209 held out). Board task `gen-8b-think-rest` is a W2 **filler**: it runs only in slots with nothing regular to do and yields to regular tasks; own dirs (`runs/gen/v3-think-rest`, `runs/data/sft-8b-think-rest`). SFT starts on the 7,076-question data; the rest is for a later round if time allows.
- Teacher row of the final benchmarks = **Qwen3-235B-Thinking** (user, 2026-12-27; tasks `eval-final-teacher-235b-think-{frames,rqa,hb,sqa}`, W2 fillers before the gen backlog). The Instruct teacher's node copy on stud-2 was deleted (job 2081452). Board: `probe-8b-think` priority 50, so the full base-8B thinking eval (3,600 q) runs first in W1 slots. Final evals are one task per benchmark (`eval-final-<model>-{frames,rqa,hb,sqa}`, env BENCHES): parallel jobs, each copies only its own bench + logs/<bench> to/from home; label DONE when all four have results.json.
- The teacher probe runs on the first 50 pool questions (`runs/data/probe_teacher50.jsonl`; board-only env edit of the other agent's `probe-teacher-think` task).
- Queued 4B jobs 2075930 / 2076447-49 were **adopted** as board workers (`jobs/worker/adopt.sh`; queue age kept). Bug found 2026-12-27: tasks source `_common.sh` with the same job id, so the override re-entered a worker inside every task (2075930: probe never ran, 3 GPU-h lost). Fixed: the override returns when `TASK_ID`/`WK_ADOPTED` is set, and the `_common.sh` hook skips overrides in tasks (`tests/jobs/test_adopt.py`).

## Goal
Full SFT of **Qwen3-4B-Instruct-2507** (template `qwen3_nothink`) on teacher trajectories from the
mas-deepr multi-agent system (Manager → Browser → Synthesizer, hermes tool calls, MCP tools,
`wiki_paper` scope, `folding` memory). Result = init for GRPO.

## SFT recipe (DR-Tulu, `sft/configs/qwen3-4b-sft.yaml`)
- Settings: lr 4e-5, cosine schedule, warmup 0.1 (transformers 5 key: `warmup_steps: 0.1`), 5 epochs; global batch **512 rows** = 1 per device × GA 256 × 2 GPUs (user decision 2026-12-24: ~4 role rows per trajectory, so 512 rows ≈ DR-Tulu's 128 trajectories per update and their ~400-510 updates).
- Data handling: cutoff 16384, no packing; records longer than the cutoff are **dropped, not truncated**.
- Optimizer: wd 0, grad-norm 1.0, adamw_torch, seed 42, bf16, fp32 gradient accumulation (`data_types.grad_accum_dtype`). ZeRO stage: **A/B in the first job** (z3/z2/z1, user decision 2026-12-24), `sft/configs/ds_z{1,2,3}.json`; ZeRO-1 communicates once per optimizer step (PCIe, no NVLink). Pinned torch 2.15.0 + DeepSpeed 0.20.0 (the working memory probe 1984209; LF lists DeepSpeed <=0.18.4, never run with this torch).
- Pins: LLaMA-Factory **885a4ca** + transformers 5.17. Loss masking: upstream LF masks `observation` turns, equivalent to DR-Tulu's span masking (verified, ledger P1).
- Deviations from DR-Tulu (documented):
  - 4B no-think instead of 8B thinking: the teacher, Qwen3-235B-A22B-Instruct-2507 AWQ, emits no think blocks.
  - Liger + sdpa: no FA2 on sm_120.
  - transformers 5 token-averaged loss.
  - Validation loss per role during training: DR-Tulu had no evaluation during training.
- Hyperparameters: DR-Tulu values. **No separate pilot** (user decision 2026-12-24): the first job checks itself (A/B speed + memory + losses, resume test, NaN guard, status/progress files); cancel and fix if anything is off. Fallback lr 1e-5.

## Evaluation (user decision 2026-12-21)
- **During training:** only in-trainer validation loss per role (`eval_dataset` = `mas_deepr_sft_val_{manager,browser,synthesizer}`, `eval_on_each_dataset`, `eval_steps` = `save_steps`).
- **Checkpoint evals** (`jobs/sft/eval_all.sbatch`, also run by the training copies after `TRAIN_DONE`; replaces `eval_watch.sh` + `eval_ckpt.sbatch` + `grade_evals.sbatch`):
  - What: base model (step-0) + checkpoints at epochs 1 and 3 (`EXPORT_EPOCHS`) + final.
  - Sets: in-domain 200 (held out of training) + fixed **test-benchmark subsets** (FRAMES 100, ResearchQA 100; `EVAL_SETS`), DR-Tulu style. Metric `progress/*`. Also used to choose epoch 3 vs 5 (user, 2026-12-26).
  - Base model step 0 runs now (job 2075930, `evals/step-0/MODEL_ID`); its probe is added once the validation records exist; its W&B points are sent once the training run exists.
  - **Final model = better of epoch 3 / epoch 5** on in-domain 200 + FRAMES 100 + ResearchQA 100 (user, 2026-12-26). Full benchmarks keep those questions (stated as a limitation). No FRAMES dev split.
- Final (user, 2026-12-26): FRAMES 824 + ResearchQA 776 + HealthBench with DR-Tulu's protocol (oss_eval 5,000 ->
  random 1,000, Python `random.Random(0).sample`, as in dr-tulu `healthbench_eval.py`), our judge (gpt-oss-120b; no
  OpenAI judge for now), single runs without intervals (like DR-Tulu), per-question scores saved. Models: base, SFT,
  GRPO, teacher. + SimpleQA (user 2026-12-26; never trained on; 2Wiki excluded because we train on it): DR-Tulu-like
  1,000 random of 4,326 (`random.Random(0).sample`), simple-evals grader (CORRECT/INCORRECT/NOT_ATTEMPTED), metric =
  correct / all. Contamination of the whole prompt pool vs SimpleQA 4,326 and HealthBench 5,000: 0 exact, 0 near
  (`runs/data/benchmarks/leakage-pool-vs-simpleqa-healthbench/`).
  + SQAv2 / AstaBench ScholarQA-CS2 (user 2026-12-26, adapter LATER): test split (~100 Qs, DR-Tulu App. H.3),
  `inspect eval astabench/sqa -T split=test -T with_search_tools=False -T simplified_eval=true -T assess_jointly=true
  -T sentence_wise_cit_eval=false -T all_at_once=true -T scorer_model=<judge>` (astabench==0.3.1, as dr-tulu
  sqa_eval). TODO: adapter our answer + browser snippets -> {"sections":[{title,text with [id], citations:[{id,
  snippets,title}]}]} (cf. dr-tulu convert_to_asta_format.py); judge = local gpt-oss-120b via inspect
  OpenAI-compatible endpoint (needs JSON-schema output; untested); gated HF `allenai/asta-bench` (user accepts
  license; no training on test); decontaminate SQA test questions vs pool.
  Copies 2076447-49: unpinned after 2070934 ends
  (`runs/ops/unpin-copies.sh`); run lock + node-switch restore in train_lib (harness 12, 13).
  Per-checkpoint evals are tracking only (since 2026-12-28: final-benchmark subsets 5 x 100, see top). Mid-training eval
  in 2070934 = the epoch-1 checkpoint (step 80; `jobs/sft/ops/epoch1-stop-2070934.sh`).

## Data generation
- Pipeline: `jobs/sft/generate.sbatch` → `runs/gen/v2` (raw, resumable via `done.jsonl`) → filter (`sft/filter.py`, gpt-oss-120b judge) → export (`sft/export_llamafactory.py`: 5% validation split by question, per-role validation sets, `dataset_stats.json`, eval questions excluded) → train.
- Progress: **7,810 / 14,720 questions done.** Job **2070934** is queued and resumes the rest (about 16 h at about 430 q/h).
- Finding: Browser makes few tool calls (p50 1, mean 1.4 vs DR-Tulu about 3.6). This may weaken the data; check after filtering.

## Eden facts + storage architecture (after the Lustre outage 2026-12-20..22)
- **Lustre home is flaky until the January migration.** Home's default pool is HDD = OST 200-203 (OST 200 failing). The SSD pool (OST 0-7) is healthy.
  - `lfs setstripe -p SSD -c 1` is set on `~/mas-deepr-eden` dirs, and data was re-copied to SSD.
  - The quota is 200 GB / 200k files for all pools together.
- Node-local `/tmp` (about 450 GB per node) persists between jobs unless the node reboots.
- **Jobs avoid home:**
  - `CODE_REV=<branch>` clones code (and LLaMA-Factory) from GitHub to node `/tmp`.
  - Generation writes to node-local `/tmp/$USER-<job>/out` and mirrors to home every 10 min. The mirror has a timeout; `done.jsonl` is copied last, counted lines only.
  - Teacher and judge weights live on node `/tmp/$USER-hf` (gpt-oss-120b and Qwen3-8B deleted from `~/hf`).
- **Submit from the Mac** (script via stdin, no home read for the script):
  `ssh eden 'cd ~/mas-deepr-eden && CODE_REV=sft-train-eval [VARS] sbatch --parsable' < jobs/sft/<job>.sbatch`
- **Training storage** (`train_sft.sbatch`, `RUN=<name>`):
  - Full ZeRO-3 checkpoints (56 GB) on node `/tmp/$USER-sft/<run>`.
  - The latest is copied to home `runs/sft/<run>/resume/` (copy-then-delete, peak 112 GB).
  - Eval weights (8 GB) go to `runs/sft/<run>/evals/step-N` + private HF model repo `razantsaumaksim/sft-<run>`.
  - Resume: `sbatch -w <same node>` for the node copy; otherwise the job restores the home copy.
- **Backups:**
  - HF private dataset `razantsaumaksim/mas-deepr-eden-runs`: generation pushes every 30 min. `HF_TOKEN` + `HF_BACKUP_REPO` are in Eden `.env`. HF free plan = 100 GB private.
  - Mac `~/eden-backups/mas-deepr-eden/` (`jobs/backup_runs.sh`; `JOB=<id>` pulls a running job's node-local out via `srun --jobid --overlap`).
  - Direct ssh to compute nodes is refused.
- Cluster: stud-2/3 have 2× RTX PRO 6000 96 GB each. stud-1 is CPU only (drained 2026-12-22). 1-day job limit. Never use the 08-dyp account. The other users' 1-GPU jobs are ahead in the queue.

## Review fixes (2026-12-22, commit c9ba877)
- LF clean 885a4ca + HF `gradient_checkpointing: true` crashed (`every_n_layers`): key removed, LF enables GC itself.
- Export: train part in hash order of question, so a pilot `max_samples` prefix mixes sources (generation order is source blocks).
- Graded evals: failed/unrun long-form questions count 0 (were skipped). Grade only steps with `metrics.json`; eval job does not score after a failed generate.
- `train_sft.sbatch`: training in its own process group; USR1 waits for a running save (<=10 min), stops the whole group; incomplete `checkpoint-*` (no `trainer_state.json`) dropped at start; restore via hidden dir; `latest()` used a broken sort.
- Node-local `HF_DATASETS_CACHE` and mas-deepr clone; grade job submitted with singleton; smoke/mem_probe disable eval (`eval_strategy='"no"'`: bare `no` is YAML false).
- Eden HDD pool: `setstripe -p SSD` had been set only on top dirs; old subdirs (`jobs/sft`, `src`, `sft/configs`, ...) kept HDD and their files sat on OST 200-203. Reads hung even with the OST shown FULL (OST 201 EVICTED). All dirs under `~/mas-deepr-eden` and `~/hf` now default SSD; the 299 HDD files were moved (rename only) to `~/hdd-quarantine/` and restored from git + the Mac backup. Old probe/pilot outputs under `runs/gen` still sit on HDD (unused).

## 2026-12-24: queue-safe pipeline
- 2,986 more files on the HDD pool (uv, Qwen3-4B/0.6B weights, Chromium + libs, `~/mas-deepr`) moved to SSD with `lfs migrate` (read-only files: chmod, migrate, restore); weights verified against HF checksums.
- Jobs read their logic at start; `runs/overrides/<job id>.env` changes a queued job (no resubmit: a resubmit or hold resets queue age; held/dependent jobs gain none).
- Data safety: resumable filter (score cache), dead-judge guards (filter, grade), filter stats carry the kept file's sha256, export provenance (`inputs`, `exclude_files`), `data_ready.py` stage check.
- Training (`train_lib.sh`): data stage (export / filter / generation fallback), frozen env, plan, ZeRO A/B, resume test, watcher (status, progress, NaN guard), evals after `TRAIN_DONE`. Eval (`eval_lib.sh`): per-GPU workers, step locks, preflight, transport-failure guard, judge phase, `SUMMARY.tsv`.
- Verified: pytest; bash harnesses with stubs on the Eden login node; CPU check job 2075924 on stud-1 (real venv, real MCP tools incl. Chromium fetch).

## Queue (2026-12-24)
| Job | What |
|---|---|
| 2070934 | Generation, then (override) judge + filter + export with in-domain exclusion |
| 2070940 | Smoke: 0.6B, 1 GPU, runs the NEW training logic via its override (A/B, resume test, export) |
| 2075930 | Base model eval (step 0): 400 questions + judge grading |
| (chain) | `chain_train.sh 2070934`: 3 training copies pinned to the generation node once it starts |

## Next
1. ~~Smoke 2070940~~ done 2026-12-26 (0.6B, 1 GPU, 11 min): env freeze, plan, ZeRO A/B (z3 4.9k, z2 5.5k, z1 6.3k tokens/s, losses agree -> z1), per-role val loss falling, export + HF push, TRAIN_DONE. Gaps fixed in f536757: watcher stopped before cleanup (copy race), val losses in status/progress, resume-test skip logged (0.6B saved every ~38 s < 60 s quiet rule; 4B saves every ~30 min).
2. Generation 2070934 → filter → export (`runs/data/sft/dataset_stats.json`).
3. Copies train (check the first job's `zero_ab.json`, `resume_test.json`, `progress.tsv`, first val losses).
4. Evals (`evals/SUMMARY.tsv`), then final benchmarks.
5. Add ledger rows (`docs/thesis/ledger.md`).
