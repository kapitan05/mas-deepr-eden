# SFT handoff: decisions + state (2026-12-22)

Branch `sft-train-eval` (pushed to GitHub, last commit d8e8601). Plan file:
`~/.claude/plans/my-goal-for-now-luminous-stallman-of-cdb81952-afd6-40df-898c-139d36b8420c.md`.
Runbook: `docs/plan/sft-train-runbook.md`.

## Goal
Full SFT of **Qwen3-4B-Instruct-2507** (template `qwen3_nothink`) on teacher trajectories from the
mas-deepr multi-agent system (Manager → Browser → Synthesizer, hermes tool calls, MCP tools,
`wiki_paper` scope, `folding` memory). Result = init for GRPO.

## SFT recipe (DR-Tulu, `sft/configs/qwen3-4b-sft.yaml`)
- Settings: lr 4e-5, cosine schedule, warmup 0.1 (transformers 5 key: `warmup_steps: 0.1`), 5 epochs; global batch 128 = 1 per device × GA 64 × 2 GPUs.
- Data handling: cutoff 16384, no packing; records longer than the cutoff are **dropped, not truncated**.
- Optimizer: wd 0, grad-norm 1.0, adamw_torch, seed 42, bf16, ZeRO-3 (`sft/configs/ds_z3.json`).
- Pins: LLaMA-Factory **885a4ca** + transformers 5.17. Loss masking: upstream LF masks `observation` turns, equivalent to DR-Tulu's span masking (verified, ledger P1).
- Deviations from DR-Tulu (documented):
  - 4B no-think instead of 8B thinking: the teacher, Qwen3-235B-A22B-Instruct-2507 AWQ, emits no think blocks.
  - Liger + sdpa: no FA2 on sm_120.
  - transformers 5 token-averaged loss.
  - Validation loss per role during training: DR-Tulu had no evaluation during training.
- Hyperparameters: DR-Tulu values, checked by a **pilot** (1 epoch, about 2k questions). Fallback lr 1e-5.

## Evaluation (user decision 2026-12-21)
- **During training:** only in-trainer validation loss per role (`eval_dataset` = `mas_deepr_sft_val_{manager,browser,synthesizer}`, `eval_on_each_dataset`, `eval_steps` = `save_steps`).
- **After training only** (`jobs/sft/eval_watch.sh` on the login node waits for `TRAIN_DONE`):
  - What: base model (step-0) + checkpoints at epochs 1 and 3 (`EXPORT_EPOCHS`) + final.
  - Sets: fixed **test-benchmark subsets** (FRAMES 100, ResearchQA 100; `eval_ckpt.sbatch` `SETS`), DR-Tulu style. They only show progress; checkpoints are **never selected** on them. Metric `progress/*`.
  - **Final model = last step.** No FRAMES dev split. The in-domain 200 set (`runs/data/eval/indomain.jsonl`, held out of training) is optional.
- Final: full benchmarks for the final model, base, and teacher.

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

## Queue (2026-12-22)
| Job | What |
|---|---|
| 2070934 | Generation |
| 2070940 | Smoke train (new script): 0.6B, 30 steps, `EXPORT_EPOCHS=0`; tests GC fix, W&B, per-role validation loss, mid-run + final export, resume copy, HF push |
| 2070938 | Eden cleanup |
| 2070935 | Old du job stuck COMPLETING on stud-2 (needs admins) |

## Next
1. Smoke checks.
2. Generation finishes → filter → export.
3. Pilot (`RUN=pilot`, measure tokens/s, steps/epoch → `SAVE_STEPS`; check resume).
4. Full run + `eval_watch.sh`.
5. Final benchmarks.
6. Add ledger rows (`docs/thesis/ledger.md`).
