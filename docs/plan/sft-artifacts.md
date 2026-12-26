# SFT artifacts: where every result lives

Three copies of everything that matters:

- **Eden:** the working copy, `~/mas-deepr-eden`. Home is Lustre: fast, but it has failed twice.
- **HF dataset:** private, `razantsaumaksim/mas-deepr-eden-runs`. `jobs/sft/backup_artifacts.sh` pushes to it at the end of every training/eval job, and by hand.
- **Mac snapshot:** `jobs/backup_runs.sh`, everything except weights.

Model weights live in the HF model repos (`sft-<run>`, one revision per exported step) and on Eden under `runs/sft/<run>/evals/step-N/`. W&B holds the curves. The files hold the numbers to cite.

## Data: generation → filter → training set

| What | Eden (`~/mas-deepr-eden/…`) | HF dataset path | Thesis use |
|---|---|---|---|
| Question pool (14.7k, 5 sources) | `runs/data/prompts_v2.jsonl` | (in git history / Mac) | data section: sources, sizes |
| Teacher trajectories (Qwen3-235B, raw) | `runs/gen/v2/records-*.jsonl`, `done.jsonl` | `gen/v2/` | what the teacher did |
| Teacher token/latency telemetry | `runs/gen/v2/telemetry/llm_calls.jsonl` | `gen/v2/telemetry/` | generation cost |
| Judge calls (filter) | `runs/gen/v2/telemetry/judge_calls.jsonl` | `gen/v2/telemetry/` | filter cost |
| Filter: kept records | `runs/gen/v2/filtered.jsonl` | `gen/v2/` | the SFT corpus |
| Filter: why each trajectory was kept/dropped | `runs/gen/v2/filtered.verdicts.jsonl` | `gen/v2/` | rejection analysis |
| Filter: counts, yields, hashes | `runs/gen/v2/filtered.stats.json` | `gen/v2/` | funnel table |
| **Filter report** (reasons × source, score histograms, examples per reason) | `runs/gen/v2/report/filter_report.md` (+ `.json`) | `gen/v2/report/` | data quality chapter |
| **Audit sheet** (60 kept + 60 rejected, seeded; label columns empty) | `runs/gen/v2/report/audit_sheet.csv` | `gen/v2/report/` | manual filter precision |
| **Review page** (full traces of the audit sample, offline HTML) | `runs/gen/v2/report/review.html` | `gen/v2/report/` | reading examples |
| Raw (unfiltered) export | `runs/data/sft-raw/` | `data/sft-raw/` (stats only) | raw vs. filtered |
| Training set (LLaMA-Factory) + val splits | `runs/data/sft/` | `data/sft/` | what trained |
| Training-set stats (rows, tokens per role, hashes, exclusions) | `runs/data/sft/dataset_stats.json` | `data/sft/` | data table |
| **Contamination check** (train vs. in-domain, full FRAMES 824, full ResearchQA 776) | `runs/data/sft/report/leakage.md` (+ `.json`) | `data/sft/report/` | contamination statement |
| Eval question sets | `runs/data/eval/{indomain,frames,research_qa}.jsonl` | `data/eval/` | eval protocol |
| Training questions dropped as near-copies of eval questions | `runs/data/eval/train_exclude_neardup.jsonl` | `data/eval/` | contamination statement |

Regenerate the reports with `python -m mas_deepr_eden.sft.data_report filter|leakage …`. The commands are in the module docstring. Output is deterministic for a given seed.

## Training: `runs/sft/<run>/` (run = `qwen3-4b`)

| What | File | Thesis use |
|---|---|---|
| Milestones (start/stop, ZeRO choice, resume, exports, evals) | `events.log` | run narrative |
| Live state (step, epoch, loss, val loss per role, tokens/s, ETA, GPU mem) | `status.json`, `progress.tsv` | training curves (TSV → plot) |
| Every logged step (LLaMA-Factory) | `trainer_log.jsonl` | loss curves |
| ZeRO-1/2/3 speed and memory test | `zero_ab.json` (+ per-stage logs `zero_ab/`), `zero.env` | engineering section |
| Save → stop → resume test | `resume_test.json` | reproducibility |
| Exact environment (pinned LLaMA-Factory/torch/DeepSpeed versions, plan: steps, batch, epochs) | `lf-constraints.txt`, `train_plan.env` | reproducibility |
| Final trainer state (all logged steps + val losses) | `trainer_state.json` | curves |
| W&B run ids | `wandb_run.json`, `wandb.env` | link to curves |
| Exported weights | `evals/step-N/` (`KEEP` = epoch/final/mid), HF `sft-<run>` revision `step-N` | models |

## Evaluation: `runs/sft/<run>/evals/step-N/` (step-0 = base model)

| What | File | Thesis use |
|---|---|---|
| Agent trajectories on in-domain 200, FRAMES 100, ResearchQA 100 | `gen/<set>/` (+ `telemetry/`) | qualitative examples |
| Preflight (chat + tool calls work) | `preflight.jsonl` | eval validity |
| Automatic metrics (EM/F1, citations, tool use, structure) | `metrics.json` | results tables |
| Judge-graded metrics (rubrics, long answers) | `graded.json` | results tables |
| Next-turn probe on validation rows (tool-call validity per role) | `probe.json` | behavior change |
| One row per checkpoint | `runs/sft/<run>/evals/SUMMARY.tsv` | main comparison table |

## W&B (`mas-deepr-eden` project)

- **Curves:** `train/*` (loss, lr, grad norm, tokens/s), `eval/mas_deepr_sft_val_*_loss` (validation loss per role), and `eval/*`, `graded/*`, `probe/*` against `train/global_step`.
- **Single numbers:** `data/*`, `llm/*`, `judge/*`, `by_source/*`, `filtered.stats/*`, and the HF `train_runtime` etc. are one value per run (run summary), not curves.
  - Line-chart panels for them show "no data".
  - To read them: the Runs table (columns), a run's Overview page, or a bar-chart panel.
- **Tables:** `data/samples_trained_green` (loss mask by eye), `llm_table`, `source_table`, `trace_table`.

## Logs

- Every Slurm job: `logs/<name>-<jobid>.out`.
- vLLM, MCP and eval sub-logs: `logs/…-<jobid>.log`, `logs/eval-<jobid>/`.
- HF path: `logs/`.
- One-off in-allocation steps of job 2070934: `jobs/sft/ops/` (scripts, in git) + `logs/sft-*-2070934*.out`.
