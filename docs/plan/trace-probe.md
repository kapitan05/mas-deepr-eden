# Trace-health probe before SFT/GRPO recipe (v2 sources, teacher A/B)

## Context
Before full SFT generation, prove the system produces clean traces (valid tool calls, few tool errors, no context overflow, final answers present) on every v2 training source, and make each flaw visible per trace in W&B/Weave. Last real run (ctx-test, Dec 3, old pin) had 31% invented Browser tool calls (gpt-oss `web_search` etc.), 29% S2 errors, 11/20 yield. Since then: pin = mas-deepr PR #47 (context guard, S2 retry + OpenAlex fallback), assemble/filter fixes — but no fresh generation has measured them (ledger Y1, O2, G5 open). User choices: v2 sources only, teacher A/B from start, 10 q/source.

## Step 1 — v2 prompt pool (Stage 1 of `docs/plan/data-pipeline-v2.md`)
`src/mas_deepr_eden/data/prompt_pool.py`, `data/drtulu_sft.py`:
- DR-Tulu: keep only `drtulu_source in {openscholar, popqa_tydiqa_en}`, drop non-English (whitelist + lang check).
- MuSiQue: train only, answerable, 3-4 hop only (id prefix `3hop`/`4hop`); reuse `mas_deepr.data.train_pool.load_musique`.
- New loaders in `src/mas_deepr_eden/data/` (not in teammate repo): `twowiki.py` (2WikiMultiHopQA train), `bioasq.py` (factoid/list/yesno → short, summary → long). HF mirror IDs verified at implementation (BioASQ official needs registration; pick a public mirror, record which in ledger).
- `PromptItem.source` values: `drtulu_openscholar`, `drtulu_popqa`, `musique`, `2wiki`, `bioasq` (sub-source stays in metadata).
- Keep RL hold-out + `decontam.py` rerun on new sources (FRAMES/ResearchQA/HealthBench etc.).
- New CLI flag `--per-source N` → stratified probe file. Output `runs/data/probe50.jsonl` (10 × 5). Tests in `tests/` for filters + stratification.

## Step 2 — teacher arms
`jobs/sft/generate.sbatch`: parametrize hard-coded bits: `TEACHER_FAMILY` (gpt-oss|qwen3), `TOOL_PARSER` (openai|hermes), `TP` (1 → 2 replicas, 2 → 1 replica TP=2), `MAX_LEN`. Pass `--set teacher_family=`.
- Arm A: `openai/gpt-oss-120b`, parser openai, 2 replicas (unchanged).
- Arm B: Qwen3-235B-A22B-Instruct-2507, 4-bit (AWQ/GPTQ ~120 GB) TP=2 on 2×96 GB, parser hermes. Hermes format = student format. Checkpoint chosen + smoke-served first (1 short job); fallback if it won't fit: Qwen3-235B via W&B Inference API (model registry entry, `self_hosted=False`).
- Same fixed judge for both arms, different from both teachers: `gpt-oss-20b-wandb` (already registered) — fair A/B, v2 "judge ≠ teacher".
- Both arms run concurrently as two jobs (stud-2/stud-3), `exchanges_path` set, `OBS_TRACE_SAMPLE=1.0`, `samples_per_question: 1`, CONC 16. New `jobs/verify/probe.sh` + `probe.yaml` (copy of `gen_proof.*` pattern), outputs `runs/gen/probe-{gptoss,qwen}`. Expected ~1 h each.

## Step 3 — per-source/per-trace observability
`src/mas_deepr_eden/obs/summarize.py`:
- `--prompts FILE` → join records/exchanges by question id → every existing metric also `by_source` (summary.json + W&B `source_table`).
- New W&B `trace_table`, one row per trajectory: source, teacher, n tool calls, invalid/unoffered calls (names), tool errors by kind, max per-request ctx tokens, finish reasons, final-turn leak, answer present, filter verdict + reject reasons, judge score, Weave trace link/id. Sortable in W&B to jump to bad traces.
- Fold in `jobs/diag/inspect_gen.py` checks not yet in summarize (ctx >24k/28k share, failed-looking tool results, fetch result size → fix-plan #11 boilerplate).
- Fix ledger O2 (tool calls shown twice in Weave) only if cheap; else note.

## Step 4 — clean-trace gates (per source × teacher)
| metric | gate |
|---|---|
| invalid/unoffered tool calls (Browser) | < 2% calls |
| unrecovered tool errors | < 5% calls |
| finish_reason=length / ctx overflow | 0 |
| final_turn_leaks | < 5% |
| browser_no_tool_calls | < 5% |
| filter yield (trajectory) | ≥ 60% |
| answer correct (short: EM / F1>0.9 / judge-same) | reported, informs source mix |

Filter: implement v2 Stage 3 short rule (EM, F1>0.9, else judge "semantically identical") and long rule (judge: answers question AND cites sources) in `sft/filter.py` + `sft/configs/filter.yaml`; pairwise pick skipped (1 sample/q).

## Step 5 — iterate
Inspect worst traces in W&B/Weave with user, fix root causes (likely: gpt-oss invented tools, fetch_page boilerplate fix-plan #11, S2/OpenAlex errors), rerun failing arm/source only. Pick teacher by gates + yield + correctness. Each claim → `docs/thesis/ledger.md` row (command, result, verdict); update stale `docs/thesis/README.md` status table. Then hand off to full generation (separate OK, per memory).

## Step 6 — context-window analysis (sets SFT cutoff + GRPO max len)
Goal: pick one consistent max context for SFT `cutoff_len`, export/filter drop limit, GRPO vLLM `--max-model-len` + per-request completion, and the runtime context guard — so the student never sees at test time a length it never trained on.

Known today:
- Ledger C1 (ctx-test, old pin, gpt-oss tokenizer, 57 Browser convs): Browser final request p50 4.3k / p90 10.6k / max 21.1k; Synthesizer max 7.2k; Manager max 349. >8k: 13/57, >16k: 2/57.
- G2 GRPO (Qwen3-4B base, few tool calls): max prompt 9.5k, learner already 81 GiB → memory, not vLLM, is the GRPO limit.
- Current knobs (inconsistent): SFT `cutoff_len` 24576 (`sft/configs/qwen3-4b-sft.yaml`), export `--max-tokens 24576`, filter `too_many_tokens` 24000, GRPO `MAX_LEN` 24576 (`jobs/grpo/run.sh:9`), `max_completion_length` 2048 per request (`mas_grpo.py:202`), mas-deepr guard window 32768 − headroom 4096 = 28.7k prompt allowed. → guard permits 24.5k–28.7k prompts that SFT drops and GRPO vLLM rejects.
- Length drivers: `fetch_max_chars` 8000 (~2k tok/fetch), `max_tool_calls_per_query` 8, folding memory, finding cap 3000, prefix cap 6000.
- DR-Tulu: SFT 16k cutoff, single-agent (whole trajectory = one sequence; ours = per-role conversation, so not 1:1). RL max prompt/response lengths: read from paper/config, don't assume.

Analysis (new `jobs/verify/context_report.py`, run on probe exchanges, both arms):
1. Re-tokenize every SFT row with the **student** tokenizer + Qwen3 chat template incl. tool schemas (= what LLaMA-Factory sees; C1 used teacher tokenizer).
2. Per role × source × teacher: final-conversation length p50/p90/p99/max; per-request prompt length; completion length per turn (vs 2048 GRPO cap; count `finish_reason=length`); tokens by component (system+tools, tool results, assistant, folded memory).
3. Share of rows lost at 8k/12k/16k/20k/24k/28k (SFT) and share of rollouts truncated (GRPO).
4. DR-Tulu reference: p50/p90/p99 of `tokenized_length` over the 2 kept sub-sources (`rl-research/dr-tulu-sft-data`) + their RL limits from paper → table "ours vs DR-Tulu".
5. Memory side: reuse `jobs/sft/mem_probe.sbatch` (8k/16k/24k) results for SFT; GRPO learner peak vs prompt length from G2 (4B) → max feasible tokens/step.
Decision rule: cutoff = smallest of {8k,12k,16k,20k,24k} keeping ≥98% rows of every source (drop, never truncate — P1), within memory; guard window = cutoff + headroom so runtime prompts ≤ trained length; GRPO `--max-model-len` = cutoff + completion cap; if Browser tail is driven by tool results, shrink `fetch_max_chars` / fix-plan #11 boilerplate instead of raising cutoff. Result → ledger row C2 + update configs in one commit.

## Verification
- Local: `uv run pytest tests/`, `uv run ruff check . --fix && uv run ruff format .`, `uv run mypy .`.
- Local dry: `prompt_pool --per-source 10` counts 10×5, decontam stats clean; `summarize.py` on existing `runs/gen/ctx-test` still works (no regression) and emits by_source.
- Eden: Qwen serve smoke → probe jobs both arms → `summary.json` + W&B run `probe-*` with source/trace tables + Weave traces 100%; gates table pasted into ledger.

## Approvals needed during execution
GPU jobs (serve smoke + 2 probe jobs), W&B Inference judge spend (cents), any mas-deepr (teammate repo) change — none planned.
