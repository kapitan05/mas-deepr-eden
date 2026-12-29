# SFT training runbook (DR-Tulu recipe, Qwen3-4B-Instruct-2507)

All commands run from `~/mas-deepr-eden` on Eden. Sync code with rsync; the Eden copy is not a git repo.

## Recipe and deviations
`sft/configs/qwen3-4b-sft.yaml` follows DR-Tulu (`rlresearch/dr-tulu` `qwen3-8B-sft-final.yaml` and the DR-Tulu-SFT-8B `trainer_state`):

| Setting | Value |
|---|---|
| Learning rate | 4e-5, cosine, warmup 0.1 |
| Epochs | 5 |
| Global batch | 512 rows (1 × 256 grad accum × 2 GPUs), see below |
| `cutoff_len` | 16384, no packing |
| Weight decay | 0 |
| Grad clip | 1.0 |
| Optimizer / seed | adamw_torch, seed 42 |
| Parallelism / precision | ZeRO 1, 2 or 3 (A/B in the first job), bf16, fp32 gradient accumulation |

Deviations from DR-Tulu:
- **Batch in rows, not trajectories (decision 2026-12-24):** each trajectory becomes ~4 role rows (manager, browsers, synthesizer). 512 rows ≈ 123 trajectories per update and ~400 updates over 5 epochs, close to DR-Tulu's 128 trajectories and ~510 updates; 128 rows would have meant ~4× their number of updates at the same learning rate.
- **ZeRO stage chosen per run** by an A/B in the first training job (same math up to rounding; see "Pipeline"). Gradients accumulate in fp32 for every stage (DeepSpeed's default accumulates in bf16, which loses precision over 256 micro-batches). Pinned torch 2.15.0 + DeepSpeed 0.20.0: the stack of the working memory probe 1984209 (LLaMA-Factory lists DeepSpeed <=0.18.4, which never ran with this torch).
- **Base model:** 4B Instruct-2507, no thinking. The teacher data has no thinking blocks.
- **Tool-output masking:** upstream LLaMA-Factory masks observations. DR-Tulu's fork masks `<tool_output>` spans instead; the effect is the same (ledger P1).
- **Kernels:** Liger + sdpa.
- **Gradient checkpointing:** on through LLaMA-Factory (its default). The HF key `gradient_checkpointing: true` must stay out of the YAML: with transformers 5.17 it crashes clean LF 885a4ca (`every_n_layers` TypeError).
- **Loss averaging:** transformers 5 averages the loss over tokens across devices.
- **Evaluation during training:** eval loss per role, and every checkpoint is evaluated. DR-Tulu saved no checkpoints and had no eval at all.

## Pipeline (2026-12-24: every job does the next thing the run needs)
Logic lives in `jobs/sft/*_lib.sh` and Python, read when a job **starts**: a queued job runs the code that is on Eden (and on the `sft-train-eval` branch) at its start, not at its submission. Per-job settings for an already queued job: `runs/overrides/<job id>.env` (plain `export VAR=value`; printed in the job log, so no secrets).

1. **Generation** (`jobs/sft/generate.sbatch`, job 2070934 with `FILTER=1` from its override): the remaining questions, then the judge (gpt-oss-120b) + filter (resumable: `filtered.cache.jsonl`), then the export to `runs/data/sft` with the in-domain eval questions left out.
2. **Training copies** (`jobs/sft/chain_train.sh <gen job>` on the login node): when generation starts, it queues 3 identical `train_sft.sbatch` jobs pinned to its node (no dependency, so they gain queue age meanwhile). Each copy (`jobs/sft/train_lib.sh`):
   - stops at once if `TRAIN_FAILED` exists (needs a fix; delete the file after fixing);
   - data: `data_ready.py` decides: export, judge + filter, or (generation incomplete) runs generation itself (`GEN_FALLBACK=1`);
   - LLaMA-Factory venv; the first job freezes the package versions (`lf-constraints.txt`), later jobs install exactly those;
   - first job only: plan (save every ~1/4 epoch, val loss every ~1/2, from the row count) and **ZeRO A/B**: z3, z2, z1 for 4 steps on the 32 longest + 32 random rows. The fastest one that exits cleanly, saves a checkpoint, stays under 88 GB and matches z3's losses (step 1 within 2%, later 5%) is used for the whole run; z3 unless another is ≥10% faster. Result: `zero_ab.json`, `zero.env`;
   - training from the newest complete checkpoint (explicit `resume_from_checkpoint`). First job only: **resume test** — stop right after the first checkpoint, resume, compare loss and learning rate at the same step (`resume_test.json`; a failure writes `RESUME_FAILED`, training goes on);
   - watcher every minute: `status.json`, `progress.tsv` (every 10 min), NaN/inf loss → stop + `TRAIN_FAILED`, eval exports, home copy of the checkpoint (every 2 h);
   - after `TRAIN_DONE`: evals of all checkpoints on both GPUs, while ≥2 h are left.
3. **Evals** (`jobs/sft/eval_all.sbatch <run dir>`, 1 GPU, also run by the copies): every `evals/step-N` with `READY` (exported) or `MODEL_ID` (HF id: the base model as step 0, job 2075930). Per step: vLLM, preflight (chat + tools), next-turn probe on validation records (added later if the records did not exist yet), agentic eval sets (in-domain 200, FRAMES 100, ResearchQA 100; resumable), score → `metrics.json`; then the judge grades → `graded.json`. Never scored: an incomplete run, or one where >25% of tool calls failed in transport (`metrics.suspect.json`, exit 2). A dead judge writes no `graded.json`. Per-step locks: several eval jobs can run at once. W&B points for steps scored before the training run existed are sent later (`eval_ckpt log`).
4. **Final model = the better of epoch 3 and epoch 5 (final)** — user decision 2026-12-26, replaces "last step". Compared on all three eval sets: in-domain 200 + FRAMES 100 + ResearchQA 100. The full benchmarks are reported on the complete sets, including those 200 test questions (user decision). Thesis limitation to state: the choice between two candidates used 200 test questions that are also in the reported full-benchmark numbers (small optimistic bias; ~±5 points noise per 100-question set, so near-ties go to the final step). Then the full benchmarks for the chosen model, the base model and the teacher.

### Watching (login node, no ssh to compute nodes)
- `tail runs/sft/<run>/events.log` — every milestone of every job (A/B result, resume test, exports, home copies, stops).
- `cat runs/sft/<run>/status.json`; `column -t runs/sft/<run>/progress.tsv` — step, loss, lr, tokens/s, s/step, ETA, per-role validation loss (`val_losses`, from `trainer_state.json`: LLaMA-Factory writes no per-dataset eval loss to `trainer_log.jsonl`), GPU memory.
- `column -t runs/sft/<run>/evals/SUMMARY.tsv` — one row per checkpoint (state + headline numbers); `logs/eval-<job>/` per-step logs; `<step>/preflight.jsonl`.
- Markers: `TRAIN_DONE`, `TRAIN_FAILED` (blocks all copies), `RESUME_FAILED`.

### Verification before GPU time
- `uv run pytest tests/` (Mac) — Python units + `tests/jobs` harnesses (skipped on macOS bash 3.2).
- `bash tests/jobs/eval_lib_harness.sh`, `bash tests/jobs/train_lib_harness.sh` on the Eden login node (bash 5; stubs for vLLM, LLaMA-Factory, MCP; no GPU).
- `sbatch -w stud-1 jobs/sft/cpu_check.sbatch` (CPU node: real venv, real MCP tools incl. Chromium fetch, data status).
- Smoke on GPU: 2070940 (0.6B, 1 GPU) runs the new training logic through its override.

### Smoke (0.6B, 1 GPU, ~1 h)
```
RUN=smoke-v2 DATA_DIR=runs/data/sft-smoke DATA_CHECK=0 SAVE_STEPS=10 EVAL_STEPS=10 EXPORT_EPOCHS=0 \
  EVAL_AFTER=0 GEN_FALLBACK=0 AB_GA=4 CODE_REV=sft-train-eval \
  EXTRA_ARGS="model_name_or_path=Qwen/Qwen3-0.6B max_steps=30 gradient_accumulation_steps=4" \
  sbatch --gres=gpu:rtx6000:1 -c 16 --mem=128G -t 01:30:00 jobs/sft/train_sft.sbatch
```
Plumbing only: Qwen3-0.6B's chat template thinks by default, so its numbers mean nothing.

## Where things are
- **Training:** W&B run `<run>` (id in `runs/sft/<run>/wandb_run.json`). It logs config, git revisions, versions, `data/*` stats, a dataset artifact reference, and `data/samples_trained_green` (trained spans highlighted).
- **Evals:** W&B run `<run>-eval`, x-axis `train/global_step`:
  - `probe/<role>/*`: next-turn validity;
  - `eval/<set>/*`: no judge;
  - `graded/<set>/*`: judge;
  - `progress/*`: test-subset progress (also used to choose epoch 3 vs 5, see step 4).
- **Per checkpoint:** `runs/sft/<run>/evals/step-N/` holds `probe.json`, `gen/<set>/` (records, exchanges), `metrics.json` and `graded.json`.
  - All exported eval weights are `KEEP`-marked (3 × 8 GB).
- **Run history:** `runs/sft/<run>/events.log`; decisions `zero_ab.json`, `train_plan.env`, `lf-constraints.txt`; `resume_test.json`.
- **Storage:** one full checkpoint is about 56-64 GB (`save_total_limit: 1`); each eval copy is about 8 GB. See the storage section for the home quota.

## Storage (since the 2026-12-20 Lustre outage)
- Full checkpoints (~56 GB) live on the training node's disk (`/tmp/$USER-sft/<run>`); the newest is copied to `runs/sft/<run>/resume/` on home at most every `MIRROR_EVERY_S` (2 h). The old copy is deleted only after the new one is complete, so home peaks at 2 checkpoints (~112-128 GB) during a copy. Before the full run, home needs that plus 3 × 8 GB eval weights and the data: run the `~/hf` cleanup (gpt-oss-120b, Qwen3-8B) first. A copy that hits the quota fails safely (older copy kept), but other writes to home fail meanwhile. Copies pinned to one node resume from the node copy; any other node restores from home.
- Eval weights (8 GB each: epochs in `EXPORT_EPOCHS` + final) go to `runs/sft/<run>/evals/` and to the private HF model repo `HF_MODEL_REPO` (default `<hf user>/sft-<run>`; HF free plan = 100 GB private).
- Project folders use the Lustre SSD pool (`lfs setstripe -p SSD`); the HDD pool (OST 200-203) is the one that hung. New files inherit the SSD pool; files written before the switch stay on the HDD pool until rewritten (`lfs find <dir> --ost 200 -type f`).
- `HF_DATASETS_CACHE` is node-local (`$LOCAL/hf-datasets`, `_common.sh`): arrow caches and `.filelock` files never touch Lustre.
- `llamafactory-cli` overrides are parsed by OmegaConf as YAML: a bare `no`/`yes`/`on`/`off` becomes a boolean. Quote it: `eval_strategy='"no"'`.
