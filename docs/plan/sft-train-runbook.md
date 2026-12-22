# SFT training runbook (DR-Tulu recipe, Qwen3-4B-Instruct-2507)

All commands run from `~/mas-deepr-eden` on Eden. Sync code with rsync; the Eden copy is not a git repo.

## Recipe and deviations
`sft/configs/qwen3-4b-sft.yaml` follows DR-Tulu (`rlresearch/dr-tulu` `qwen3-8B-sft-final.yaml` and the DR-Tulu-SFT-8B `trainer_state`):

| Setting | Value |
|---|---|
| Learning rate | 4e-5, cosine, warmup 0.1 |
| Epochs | 5 |
| Global batch | 128 (1 × 64 grad accum × 2 GPUs) |
| `cutoff_len` | 16384, no packing |
| Weight decay | 0 |
| Grad clip | 1.0 |
| Optimizer / seed | adamw_torch, seed 42 |
| Parallelism / precision | ZeRO-3, bf16 |

Deviations from DR-Tulu:
- **Base model:** 4B Instruct-2507, no thinking. The teacher data has no thinking blocks.
- **Tool-output masking:** upstream LLaMA-Factory masks observations. DR-Tulu's fork masks `<tool_output>` spans instead; the effect is the same (ledger P1).
- **Kernels:** Liger + sdpa.
- **Gradient checkpointing:** on through LLaMA-Factory (its default). The HF key `gradient_checkpointing: true` must stay out of the YAML: with transformers 5.17 it crashes clean LF 885a4ca (`every_n_layers` TypeError).
- **Loss averaging:** transformers 5 averages the loss over tokens across devices.
- **Evaluation during training:** eval loss per role, and every checkpoint is evaluated. DR-Tulu saved no checkpoints and had no eval at all.

## Steps
1. **Data.** Generate with `jobs/sft/generate.sbatch`, then filter (gpt-oss-120b judge).
2. **Eval sets + export:**
   `sbatch jobs/sft/prep_eval.sbatch`
   - Defaults: records `runs/gen/v2/filtered.jsonl` → `runs/data/sft`.
   - Builds `runs/data/eval/{indomain,frames,research_qa}.jsonl`. The in-domain set is the held-out validation questions; they are excluded from training.
   - Writes `mas_deepr_sft`, `_val`, and `_val_{manager,browser,synthesizer}` (at most 300 each), plus `dataset_stats.json`.
   - The train part is in stable hash order of question (generation writes source by source; `max_samples` takes the first rows unshuffled), so a `max_samples` prefix is a random sample of whole questions.
3. **Baseline (step 0):** not run by hand. `eval_watch.sh` evaluates the base model as step 0 after `TRAIN_DONE`, when `wandb_run.json` exists (a manual run before training logs nothing to W&B).
4. **Smoke** (0.6B, 1 GPU, about 1 h):
   ```
   DATA_DIR=runs/data/sft-smoke RUN=smoke SAVE_STEPS=10 NPROC=1 EXPORT_EPOCHS=0 \
     EXTRA_ARGS="model_name_or_path=Qwen/Qwen3-0.6B max_steps=30 gradient_accumulation_steps=4" \
     sbatch --gres=gpu:rtx6000:1 -t 01:30:00 jobs/sft/train_sft.sbatch
   ```
   - `EXPORT_EPOCHS=0`: 30 steps is epoch ~0.01, so with the default (1 3) only the final step-30 is exported. With 0 the watcher also exports the first checkpoint it sees (step 10 or 20: rotation is fast at 0.6B).
   - Then evaluate one exported step (`ls runs/sft/smoke/evals`) with the smoke val records:
     `DATA_DIR=runs/data/sft-smoke SETS=frames sbatch jobs/sft/eval_ckpt.sbatch runs/sft/smoke/evals/step-30 runs/sft/smoke`
   - Plumbing only: Qwen3-0.6B's chat template thinks by default (the 4B Instruct-2507 has no thinking), so its eval numbers mean nothing.
5. **Pilot** (1 epoch, about 2k questions):
   `RUN=pilot SAVE_STEPS=<~steps/epoch/2> EXTRA_ARGS="num_train_epochs=1 max_samples=9000" sbatch jobs/sft/train_sft.sbatch`
   - Needs an export made by the current code (question-shuffled train part); an older export is in source blocks and the first 9000 rows are almost all 2Wiki.
   - Read the tokens/s, steps/epoch and peak memory.
   - Check that the per-role eval loss is logged in W&B.
   - Test resume: `scancel --signal=USR1 -b <job>` after a save (the pre-timeout path: waits for a running save, stops the whole process group), then resubmit with `-w <node>`.
   - **Go if** val loss (per role) falls and tool-call validity on the probe is at least the step-0 value, with no rise in invented tools or leaks. Otherwise compare lr 1e-5.
6. **Full run:** `sbatch jobs/sft/train_sft.sbatch`. Chain with `sbatch --dependency=afterany:<id> jobs/sft/train_sft.sbatch`.
   - Login node: `nohup jobs/sft/eval_watch.sh runs/sft/qwen3-4b > logs/eval-watch.log 2>&1 &`
   - During training: only the in-trainer val loss per role (overfitting check). Nothing else uses the GPUs.
   - The train job exports eval weights at epochs `EXPORT_EPOCHS` (default 1 and 3) plus the final model.
   - After `TRAIN_DONE`, the watcher evaluates step 0 (base) and those 3 checkpoints, one at a time, then submits one judge grading job.
7. **Final model = last step** (DR-Tulu: no checkpoint selection, so no choosing on test data).
   - Evals use fixed test-benchmark subsets (FRAMES 100, ResearchQA 100), same questions each time, as in DR-Tulu's ablations. `progress/graded` = mean of FRAMES accuracy and ResearchQA rubric score; it only shows that SFT improves.
   - Then run the full benchmarks for the final model, the base model and the teacher.

## Where things are
- **Training:** W&B run `<run>` (id in `runs/sft/<run>/wandb_run.json`). It logs config, git revisions, versions, `data/*` stats, a dataset artifact reference, and `data/samples_trained_green` (trained spans highlighted).
- **Evals:** W&B run `<run>-eval`, x-axis `train/global_step`:
  - `probe/<role>/*`: next-turn validity;
  - `eval/<set>/*`: no judge;
  - `graded/<set>/*`: judge;
  - `progress/*`: test-subset progress (not used for selection).
- **Per checkpoint:** `runs/sft/<run>/evals/step-N/` holds `probe.json`, `gen/<set>/` (records, exchanges), `metrics.json` and `graded.json`.
  - All exported eval weights are `KEEP`-marked (3 × 8 GB).
- **Storage:** one full ZeRO-3 checkpoint is about 56-64 GB (`save_total_limit: 1`); each eval copy is about 8 GB. See the storage section for the home quota.

## Storage (since the 2026-12-20 Lustre outage)
- Full ZeRO-3 checkpoints (~56 GB) live on the training node's disk (`/tmp/$USER-sft/<run>`); only the latest is copied to `runs/sft/<run>/resume/` on home. The old copy is deleted only after the new one is complete, so home peaks at 2 checkpoints (~112-128 GB) during a copy. Before the full run, home needs that plus 3 × 8 GB eval weights and the data: run the `~/hf` cleanup (gpt-oss-120b, Qwen3-8B) first. A copy that hits the quota fails safely (older copy kept), but other writes to home fail meanwhile. Resubmit with `-w <node>` to resume from the node copy; any other node restores from home.
- Eval weights (8 GB each: epochs in `EXPORT_EPOCHS` + final) go to `runs/sft/<run>/evals/` and to the private HF model repo `HF_MODEL_REPO` (default `<hf user>/sft-<run>`; HF free plan = 100 GB private).
- Project folders use the Lustre SSD pool (`lfs setstripe -p SSD`); the HDD pool (OST 200-203) is the one that hung. New files inherit the SSD pool; files written before the switch stay on the HDD pool until rewritten (`lfs find <dir> --ost 200 -type f`).
- `HF_DATASETS_CACHE` is node-local (`$LOCAL/hf-datasets`, `_common.sh`): arrow caches and `.filelock` files never touch Lustre.
- `llamafactory-cli` overrides are parsed by OmegaConf as YAML: a bare `no`/`yes`/`on`/`off` becomes a boolean. Quote it: `eval_strategy='"no"'`.
