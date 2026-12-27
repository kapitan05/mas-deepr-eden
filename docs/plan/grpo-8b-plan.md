# 15-Day Plan: Universal `{4B, 8B} × {thinking, non-thinking}` SFT + Async GRPO

**Created:** 2026-12-26  
**Thesis defense:** **2027-01-14**  
**Hard experiment freeze:** **2027-01-10** (4 days reserved for final tables, figures, cross-judge agreement, thesis text, slides)  
**Infra backbone:** Eden Worker Pool + Task Board ([`docs/plan/eden-pipeline.md`](eden-pipeline.md), `src/mas_deepr_eden/queue/schema.py`)

---

## 1. Locked Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Primary thesis target** | **`Qwen/Qwen3-8B` (thinking mode)** SFT → Async GRPO | Matches DR-Tulu's `<think>...</think>` scratchpad + 8B scale; maximizes multi-hop RL headroom. |
| **4B SFT run (`2070934` + `2076447-49`)** | **Let finish** (~1–1.5 `W2`-days remaining) | Guaranteed completed baseline + 4B vs 8B scaling row; zero sunk-cost loss. |
| **Universal codebase** | One `ModelProfile`-driven stack for `{4B, 8B} × {thinking, non-thinking}` | Avoids code forks; lets us fall back cleanly to `8B-nothink` (reusing existing 34,158 `v2` rows) or `4B-nothink` if thinking regen slips. |
| **GRPO engine bake-off order** | **1. Upstream `open-instruct` HEAD + Ray** → **2. Patched TRL `AsyncGRPOTrainer`** → **3. `veRL`** | All 3 spike scripts built ahead of time and tested live when `W4-1` starts; fastest clean 8B Blackwell (`sm_120`) winner becomes production engine. |
| **GRPO reward judge** | **Gemini Flash API** (user-provided key) | Keeps **both Node A GPUs 100% on policy vLLM (DP=2)** AND eliminates judge circularity against our self-hosted `gpt-oss-120b` eval judge. |
| **Thinking SFT teacher** | **`Qwen3-235B-A22B-Thinking-2507-AWQ` (TP=2)** | Same footprint as Instruct-235B AWQ (~124 GB, node-local `/tmp/$USER-hf`), Hermes-native tool calls + full `<think>` traces. |
| **Hardware** | Eden: `stud-2`, `stud-3` (2 nodes × 2 RTX PRO 6000 Blackwell 96 GB, PCIe no NVLink, 100 Gb/s `eno16905np1` IPv4-only, 200 GB RAM/node, 24h limit). `stud-1` CPU (drained 2026-12-22). | Compute nodes have no `srun`/`sbatch`/inter-node SSH; Home Lustre must use SSD pool (`lfs setstripe -p SSD`), heavy files stay on node `/tmp`. |

---

## 2. 15-Day Parallel Execution Schedule (Dec 26 → Jan 14)

Effective budget across 2 GPU nodes on a shared queue: **~15–20 `W2`-days** (note: `1 W4-day = 2 W2-days`).

| Window | Code / Engineering (Local / Worktree) | Eden `W1` / `W2` Workers | Eden `W4` (2+2) Workers | Exit Gate / Decision |
|---|---|---|---|---|
| **Dec 26–27** *(Days 1–2)* | **Track 0 (Claude Code):** Worker v0 + Task Board + Queue Keeper → submit `2× W4` + `2× W2`.<br>**Milestone 1 (Us):** Universal `ModelProfile` + `<think>` support across `sft/*` and `grpo/bridge.py`.<br>**Milestone 2 (Us):** 2 thinking probe tasks + all 3 GRPO engine spike tasks. | `2070934` finishes 4B SFT Epoch 1 + mid-eval; `2076447-49` continue 4B SFT to completion.<br>`W1`: 4B base (`2075930`) + 4B SFT tracking evals. | `W4-1`, `W4-2` banking SLURM queue age (+298/h). | All Track 1 unit tests green (incl. `Qwen3-8B` thinking prefix continuity); all 3 spike scripts & 2 probe tasks pushed to branch. |
| **Dec 28–30** *(Days 3–5)* | **Milestone 3:** Engine-agnostic GRPO core (`grpo/prompts.py`, `grpo/rewards.py` w/ Gemini Flash evolving rubrics, `grpo/rollout_adapter.py`).<br>**Milestone 4:** `eval_final` benchmark suite (`FRAMES 824`, `RQA 776`, `HealthBench 1k`, `SimpleQA 1k`) + profile support.<br>Live bug-fixes on the fly during spikes. | **4B SFT finishes** (~Dec 28).<br>`W1`: **Base `Qwen3-8B` thinking 50-Q probe** (~1 h).<br>`W2`: **`Qwen3-235B-Thinking-AWQ` 50-Q probe** (~1 h) + Teacher final evals. | **`W4-1` starts:** runs **3-engine GRPO bake-off** on **8B** (`open-instruct` HEAD → patched TRL → `veRL`) + `compare.py` NCCL sync check. | **GATE A (Engine):** Winner picked (`≤78 GB/GPU` on 8B at 16k, `REPLICAS_MATCH`, resumable).<br>**GATE B (Thinking Data):** Decide curated **5k–7k thinking regen** vs **R1-Zero direct GRPO** vs **8B no-think SFT** (existing 34k rows). |
| **Dec 30 – Jan 2** *(Days 5–8)* | Wire winning GRPO engine to Milestone 3 (`rollout_adapter` + `rewards` + resumable checkpoints + per-role W&B diagnostics).<br>Pass verification ladder `B6–B8` (10-step real MAS GRPO smoke). | `W2`: **Curated 5k–7k thinking data gen** (`Qwen3-235B-Thinking-AWQ`, ~1–1.5 `W2`-days → ~3k–4k kept / ~15k–20k role rows) → filter (`gpt-oss-120b`) → export (`template: qwen3`).<br>`W2`: **8B Thinking SFT** (2–3 epochs, ZeRO-3 ~75–80 GB/GPU, ~1–1.5 `W2`-days).<br>`W1`: Final evals on Base 4B, Base 8B-think, SFT 4B. | `W4-1` / `W4-2`: `B6–B8` real MAS GRPO smoke (on 4B-SFT or Base 8B-think while 8B-think SFT trains → zero idle wait!). | **GATE C:** 8B Thinking SFT checkpoint beats Base 8B on tracking sets (`FRAMES 100`, `RQA 100`, `indomain 200`); `B6–B8` smoke green with zero OOM & zero prefix drift. |
| **Jan 2 – Jan 9** *(Days 8–15)* | Monitor per-role GRPO metrics (Browser tool calls/q, `<think>` length, entropy, `frac_zero_std_groups`, staleness, reward curves); tune Stage 1 → Stage 2 transition; build SQAv2 adapter if time permits. | `W1`: Evaluate every exported GRPO checkpoint on tracking sets; start **final benchmarks** on best SFT 8B-think & Teacher.<br>`W1`/`W2`: Independent frontier cross-judge re-grading ([`fix-plan.md`](fix-plan.md) #13). | **`W4-1` + `W4-2` back-to-back (~3–5 `W4`-days):**<br>1. **GRPO Stage 1** (verifiable short-form + format/grounding gates, ~50–100 steps).<br>2. **GRPO Stage 2** (50/50 mixed short + DR-Tulu OpenScholar/ScholarQA **evolving rubrics** w/ Gemini Flash judge, ~150–250 steps). | Best GRPO checkpoint beats SFT on tracking sets & shows higher Browser search depth without format/citation collapse. |
| **Jan 9 – Jan 10** *(Days 15–16 — **FREEZE**)* | **Hard experiment freeze (Jan 10 EOD).** Run `tools/thesis/figures.py`, paired bootstrap CIs (`compare_runs.py --mode paired`), cross-judge agreement (`--mode judges`). | `W1`/`W2`: Finish **all final benchmarks** (`FRAMES 824`, `RQA 776`, `HealthBench 1k`, `SimpleQA 1k`) for Base 8B-think, SFT 8B-think, GRPO 8B-think, Base 4B, SFT 4B, Teacher. | Optional bonus: short 4B GRPO ablation if all 8B final evals are done early. | Complete, audited comparison matrix + `ledger.md` updated with exact SHAs & job IDs. |
| **Jan 11 – Jan 14** *(Writing & Defense)* | Finalize thesis chapters, error analysis, limitations, and defense presentation. | Cluster idle (only emergency re-grades if needed). | Cluster idle. | **Defense on 2027-01-14.** |

---

## 3. Universal `ModelProfile` Design (`{4B, 8B} × {thinking, non-thinking}`)

Every stage loads one profile YAML from `configs/profiles/<profile>.yaml` (matching the `profile` field in `src/mas_deepr_eden/queue/schema.py::TaskSpec`):

| Profile ID | `model_id` | `thinking` | `lf_template` | `max_prompt_len` | `max_completion_len` | vLLM Serve Flags |
|---|---|---:|---|---:|---:|---|
| `qwen3-4b-nothink` | `Qwen/Qwen3-4B-Instruct-2507` | `false` | `qwen3_nothink` | `16384` | `4096` | `--tool-call-parser hermes` |
| `qwen3-8b-nothink` | `Qwen/Qwen3-8B` | `false` | `qwen3_nothink` | `16384` | `4096` | `--tool-call-parser hermes` + request `chat_template_kwargs={"enable_thinking": false}` |
| `qwen3-8b-think` | `Qwen/Qwen3-8B` | `true` | `qwen3` | `20480` | `6144` | `--tool-call-parser hermes --reasoning-parser qwen3` |

*(Teacher profile `qwen3-235b-think`: `QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ` or verified HF AWQ ID, `TP=2`, `--tool-call-parser hermes --reasoning-parser qwen3`, `max_model_len=32768`.)*

---

## 4. Step-by-Step Build Roadmap (Checkboxes for Execution)

> **Git hygiene:** While Track 0 is being finalized on `sft-train-eval`, build Milestones 1–3 in a dedicated git worktree (`feat/universal-think-grpo`) on disjoint files, then merge cleanly into `sft-train-eval` after `ruff` + `mypy` + `pytest` pass.

### Milestone 1 — Universal `{4B, 8B} × {thinking, non-thinking}` Support
*Unblocks BOTH the 8B thinking probes and all 3 GRPO engines.*

- [x] **1.1 Profile loader (`configs/profiles/*.yaml`, `src/mas_deepr_eden/profiles.py`):**
  - Pydantic `ModelProfile` schema + loader (`load_profile(name_or_path)`).
  - Profiles: `qwen3-4b-nothink`, `qwen3-8b-nothink`, `qwen3-8b-think`, `qwen3-235b-think`, `qwen3-235b-nothink`.
- [x] **1.2 Thinking capture in SFT data pipeline (`sft/schema.py`, `sft/recorder.py`, `sft/assemble.py`):**
  - Add optional `reasoning_content: str | None = None` to `ChatMessage`.
  - Capture `message.reasoning_content` from vLLM `--reasoning-parser qwen3` responses (and fallback regex extraction if raw `<think>...</think>` appears in `content`).
  - Guarantee `<think>` / `reasoning_content` is **never leaked into MAF's `content`** (protects Manager sub-question parser, folding memory between Browsers, Synthesizer input, and `FINAL ANSWER:` extraction).
- [x] **1.3 Thinking-aware SFT filter (`sft/filter.py`):**
  - Treat non-empty `reasoning_content` / `<think>` as satisfying pre-tool reasoning (skip `call_reason` retry loop and `call_without_reason` reject in thinking mode).
  - Ensure `hf_token_counter` counts `<think>` tokens accurately under the target profile's tokenizer & template.
- [x] **1.4 Universal LLaMA-Factory export (`sft/export_llamafactory.py`):**
  - Support both `template: qwen3_nothink` and `template: qwen3` (thinking).
  - Embed `<think>...</think>\n` in assistant turns (`gpt` and `function_call`) when exporting for `template: qwen3`.
  - Add unit test + `lf_check` verification with `Qwen/Qwen3-8B` tokenizer confirming:
    - `<think>...</think>` tokens ARE trained (unmasked),
    - `observation` (tool output) tokens stay masked (`-100`),
    - multi-turn tool call rendering matches `apply_chat_template(enable_thinking=True)` byte-for-byte.
- [x] **1.5 Universal `TokenBridgeTransport` (`src/mas_deepr_eden/grpo/bridge.py`, `tests/grpo/test_bridge.py`):**
  - Parameterize `render_prompt(..., enable_thinking=profile.thinking)`.
  - Parse `<think>...</think>` out of sampled text in `build_response()`: strip it from the OpenAI `content` returned to MAF, **while caching `reasoning_content` per assistant turn** inside the rollout context and re-attaching it when rendering subsequent turns of the same Browser conversation.
  - **Acceptance test:** Multi-turn Browser run with `enable_thinking=True` on real `Qwen3-8B` tokenizer achieves **zero prefix drift** (turn 2 prompt_ids strictly prefix-extend turn 1 prompt_ids + output_ids, producing 1 continuous GRPO row per Browser run).
- [x] **1.6 Universal SFT config & serving (`sft/configs/qwen3-8b-*-sft.yaml`, `jobs/sft/train_lib.sh`, `jobs/sft/eval_lib.sh`, `jobs/sft/generate.sbatch`):**
  - Parameterize `MODEL_PROFILE` across `train_lib.sh`, `eval_lib.sh`, and `generate.sbatch` (`--reasoning-parser qwen3` when `thinking=true`; `enable_thinking=false` when `Qwen3-8B` + `thinking=false`).

---

### Milestone 2 — Thinking Probes + All 3 GRPO Engine Spikes
*Ready to drop onto the Eden Task Board the moment `W1`/`W2`/`W4` slots open.*

- [x] **2.1 Base `Qwen3-8B` Thinking Probe (`W1`, ~1 h, `jobs/sft/probe_8b_think.sh`):**
  - Run base `Qwen/Qwen3-8B` (thinking mode) on 50 tracking questions (25 FRAMES + 25 ResearchQA).
  - Report: valid tool-call %, `<think>` token p50/p90/max, context p99/max (vs 16k/20k/24k), Browser tool calls/q, accuracy, R1-Zero feasibility verdict.
- [x] **2.2 Thinking Teacher Probe (`W2`, ~1 h, `jobs/sft/probe_teacher_think.sh`):**
  - Verify HF ID & serve `Qwen3-235B-A22B-Thinking-2507-AWQ` (TP=2, `--reasoning-parser qwen3`) on `probe50.jsonl`.
  - Report: throughput (q/h), yield %, `<think>` length per role, Browser tool calls/q (compare vs 1.5 of Instruct-235B!), context p99/max, filter verdicts.
- [x] **2.3 GRPO Engine Spike 1 — Upstream `open-instruct` HEAD + Ray (`W4`, ~1–2 h, `jobs/grpo/spikes/spike_open_instruct.sh`):**
  - Isolated node-local venv: upstream `open-instruct` HEAD + Ray + Blackwell cu128/cu130 `torch`/`vllm` + `sdpa` (no `flash-attn`) + DeepSpeed ZeRO-3 (**with CPU optimizer offload**).
  - 2-node Ray launch (`ray start --head --node-ip-address=$IP` on Node 0 over `eno16905np1` IPv4, `ray start --address=...` on Node 1 via Lustre `$RDV`).
  - Run 5-step dummy GRPO on **`Qwen/Qwen3-8B`** at 16k synthetic length → measure peak VRAM/GPU, NCCL weight sync time, `compare.py` (`REPLICAS_MATCH`), checkpoint save+resume.
- [x] **2.4 GRPO Engine Spike 2 — Patched TRL `AsyncGRPOTrainer` (`W4`, ~1–2 h, `jobs/grpo/spikes/spike_trl_8b.sh`):**
  - Fix the 92 GB spike from job `2053547`: `per_device_train_batch_size=1` + GA + Liger/chunked logprob loss + `final_turn_keeps_tools=True`.
  - Test **`Qwen/Qwen3-8B`** at 16k with: (a) FSDP2 CPU optimizer offload, (b) 8-bit AdamW, (c) LoRA `r=64` fallback. Verify `compare.py` (`REPLICAS_MATCH`) + checkpoint save+resume.
- [x] **2.5 GRPO Engine Spike 3 — `veRL` + Ray (`W4` & optional 1-node `W2`, ~1–2 h, `jobs/grpo/spikes/spike_verl.sh`):**
  - Isolated node-local venv: `veRL` + Ray + vLLM + FSDP2 CPU offload + `sdpa` (`use_remove_padding=False` unless FA2 built for `sm_120`).
  - Test **`Qwen/Qwen3-8B`** at 16k in (a) 2+2 disaggregated async mode AND (b) 1-node `W2` colocated HybridEngine mode (queue-starvation backup!). Verify `compare.py` + checkpoint save+resume.

**Spike Winner Selection Criteria (Gate A):**
1. Clean `sm_120` install without fragile manual hacks.
2. **8B learner peak VRAM ≤ 78 GB/GPU** at 16k context.
3. Cross-node NCCL weight sync **< 15 s** and passes [`jobs/diag/compare.py`](../../jobs/diag/compare.py) (`REPLICAS_MATCH`).
4. Resumable checkpoint save/load tested cleanly.
5. Straightforward hook for our TRL-free `TokenBridgeTransport`.

---

### Milestone 3 — Engine-Agnostic Multi-Agent GRPO Core
*Built in `src/mas_deepr_eden/grpo/` cleanly decoupled from the trainer engine.*

- [x] **3.1 Disjoint RL Prompt Pool (`src/mas_deepr_eden/grpo/prompts.py`):**
  - Short (~50%): Held-out train split of **MuSiQue (3–4 hop)**, **2WikiMultiHopQA**, **HotpotQA**, **BioASQ** — strictly excluded from SFT pool and decontaminated against FRAMES, ResearchQA, HealthBench, SimpleQA.
  - Long (~50%): **`rl-research/dr-tulu-rl-data`** (**ScholarQA + OpenScholar**, ~1,944 prompts; explicitly exclude SearchArena & FRAMES duplicate #2098 per [`ledger.md`](../thesis/ledger.md) `D4`).
  - Include a 100-question reachability diagnostic script for OpenScholar/ScholarQA under our `wiki_paper` free tools.
- [x] **3.2 Phased Reward Engine (`src/mas_deepr_eden/grpo/rewards.py`):**
  - **Stage 1 (Verifiable Short-Form):**
    - Binary `exact_match` / `F1 > 0.9` (+ optional semantic-equivalence check on near-misses) on `FINAL ANSWER:`.
    - Deterministic zero-cost gates: penalize missing `FINAL ANSWER:`, invalid/unoffered tool calls, raw `<tool_call>` leaks, and uncited/hallucinated URLs (`require_shown_sources` from `sft/filter.py`).
    - No turn-count penalty early (let Browser search depth grow from ~1.5 → 3–4+).
  - **Stage 2 (Mixed 50/50 Short + DR-Tulu Evolving Rubrics via `gpt-6-luna`):**
    - Async OpenAI-compatible judge client (`gpt-6-luna` default w/ `reasoning_effort` & `max_completion_tokens`, SQLite WAL cache, semaphore-paced, tenacious retries, cost/latency telemetry logged to W&B).
    - Persistent rubric scoring + **group-level evolving rubrics** (`RubricBuffer` persisted across checkpoints, DR-Tulu zero-variance pruning, **50/50 normalized weight** between persistent and evolving rubrics per [`fix-plan.md`](fix-plan.md) #12).
    - Multiplied/gated by deterministic URL grounding check (cannot hallucinate citations to game the rubric judge).
- [x] **3.3 Multi-Role Rollout Adapter & Observability (`src/mas_deepr_eden/grpo/rollout_adapter.py`, `jobs/grpo/grpo_lib.sh`):**
  - Wraps `mas_deepr.agents.topology.run_pipeline(..., memory="folding")` + `TokenBridgeTransport` + **persistent SQLite MCP cache** shared across steps (on node-local `/tmp` or SSD Lustre).
  - Emits per-role sequences `(prompt_ids, output_ids, old_logprobs, role)` sharing the rollout's group advantage $A_i$.
  - Enforces **token-level loss averaging** across the batch/rollout (prevents short Manager turns from getting 10× higher per-token gradient weight than Browser/Synthesizer turns).
  - Logs per-role W&B diagnostics every step: tokens/role, `<think>` tokens/role, entropy, clip fraction, Browser tool calls/rollout, invalid call %, `final_turn_leaks`, `frac_zero_std_groups`, `staleness`, weight-sync seconds, judge latency & cost, peak VRAM.
- [ ] **3.4 Wire Winning Engine + Resumable Training Job (`jobs/grpo/train_grpo.sh`):**
  - Plug Milestone 3 into the Gate A winner (`open-instruct`+Ray, patched TRL, or `veRL`).
  - Core hyperparams: `G = 8` rollouts/prompt, `16–32` prompts/step (`128–256` rollouts/step), `micro_batch_size = 1` (or token-budget packing `≤ 16k` tokens/GPU), chunked/Liger loss, asymmetric clip `epsilon_low = 0.2, epsilon_high = 0.28` (or CISPO), `lr = 1e-6`, `beta = 0.001` (or `0` with `max_staleness = 2`), `weight_sync_steps = 1`, `max_staleness = 2`, zero-std group filtering (+ NGU toggle if all-0 rate > 40%).
  - Resumable checkpoints every 10–20 steps on node `/tmp` + SSD Lustre mirror + `USR1` graceful save + HF model export of eval snapshots.

---

### Milestone 4 — Final Benchmark Evaluation Suite (`eval_final`)

> **OWNER (2026-12-27, user decision): Claude Code session "SFT training recipe flaws and fixes".** Do not build in parallel. Files: `src/mas_deepr_eden/sft/eval_final.py`, `jobs/sft/eval_final.sh`, `configs/tasks/eval_final/*`, `tests/sft/test_eval_final.py`, `tests/jobs/eval_final_harness.sh`. Also owned: keeper chain pinning (`src/mas_deepr_eden/queue/*`, `runs/queue/chains.txt`).

*Runs continuously on `W1` (for 4B/8B) and `W2` (for 235B teacher) in parallel with training.*

- [ ] **4.1 Unified final-eval runner (`jobs/sft/eval_final.sh` + `src/mas_deepr_eden/sft/eval_final.py`):**
  - Benchmarks (exact DR-Tulu protocols per [`sft-handoff.md`](sft-handoff.md)):
    1. **FRAMES** (full 824, EM + F1 + judge check on mismatches)
    2. **ResearchQA** (full 776, rubric judge `gpt-oss-120b`)
    3. **HealthBench** (`oss_eval` 5,000 → 1,000 `random.Random(0).sample`, `gpt-oss-120b`)
    4. **SimpleQA** (4,326 → 1,000 `random.Random(0).sample`, `simple-evals` grader `CORRECT/INCORRECT/NOT_ATTEMPTED`)
  - Profile-aware serving (`qwen3-4b-nothink`, `qwen3-8b-think`, `qwen3-8b-nothink`, `qwen3-235b-think`, `qwen3-235b-nothink`).
  - Per-question scores JSONL + per-benchmark locking/resuming across `W1` workers + W&B dashboard integration.
- [ ] **4.2 Cross-judge verification (`scripts/regrade_milestone.py` / `compare_runs.py --mode judges`):**
  - Re-grade final saved generations of Base / SFT / GRPO with an independent frontier judge (Gemini Flash/Pro) and log Pearson $r$, Spearman $\rho$, Cohen's $\kappa$, MAE.
- [ ] **4.3 Optional (if ahead of Jan 10):** SQAv2 / AstaBench ScholarQA-CS2 adapter (`astabench==0.3.1`).

---

### Milestone 5 — 8B Thinking Data Gen, SFT & Full GRPO Execution

> **OWNER of the 8B data/SFT task wrappers (5.1 execution plumbing; 2026-12-27, user decision): Claude Code session "SFT training recipe flaws and fixes".** Files: `src/mas_deepr_eden/data/think_pool.py`, `jobs/sft/gen_task.sh`, `jobs/sft/train_task.sh`, `jobs/sft/track_eval_task.sh`, `configs/tasks/8b/*`, their tests. Gate B decisions stay with the user.

- [ ] **5.1 Execute Gate B:** Review `probe_8b_think` + `probe_teacher_think` results:
  - **Primary path:** Generate curated **5k–7k thinking questions** (`openscholar`, `2wiki`, `musique`, `bioasq`, `popqa`) with `Qwen3-235B-A22B-Thinking-2507-AWQ` (~1–1.5 `W2`-days) → filter (`gpt-oss-120b`) → export (`template: qwen3`, ~15k–20k role rows) → **8B Thinking SFT** (2–3 epochs, ZeRO-3 ~75–80 GB/GPU, ~1–1.5 `W2`-days).
  - **Fast-path if thinking regen is too slow:** Either **8B Thinking R1-Zero GRPO** (direct from base if `probe_8b_think` has >95% valid tool calls) OR **8B Non-Thinking SFT** on our already-ready 34,158 `v2` rows (starts immediately, ~2 `W2`-days).
- [ ] **5.2 GRPO Verification Ladder (`B6–B8`):** 10-step real MAS GRPO smoke on `W4` → verify zero prefix drift, MCP cache hit rate, checkpoint resume, VRAM ≤ 78 GB/GPU, positive reward variance.
- [ ] **5.3 GRPO Stage 1 (`B9–B10`):** Short-form verifiable + grounding gates (~50–100 steps) → confirm FRAMES 100 & Browser tool-call depth climb.
- [ ] **5.4 GRPO Stage 2 (`B11–B13`):** 50/50 mixed short + DR-Tulu OpenScholar/ScholarQA evolving rubrics (Gemini Flash judge, ~150–250 steps) → track checkpoints → pick best checkpoint.
- [ ] **5.5 Final Benchmarks & Freeze (Jan 9–10):** Run `eval_final` on all models (Base 4B, SFT 4B, Base 8B-think, SFT 8B-think, GRPO 8B-think, Teacher) → paired bootstrap CIs → freeze results for writing (Jan 11–14).

---

## 5. 8B Learner VRAM Strategy (2 × RTX PRO 6000 96 GB)

Empirical SFT anchor (`mem_probe` job `1984209`): 8B full-FT ZeRO-3 = **75–80 GB/GPU**; 8B LoRA = **31–42 GB/GPU**.  
For **8B Async GRPO** at 16k–20k context on 2 learner GPUs:

| Config (2 × 96 GB) | Static / GPU | KL Ref / GPU | 16k Act + Chunked Loss + Sync | Peak / GPU | Status |
|---|---:|---:|---:|---:|---|
| 8B Full-FT + fp32 Adam on GPU | ~68–74 GB | 0–8 GB | ~22–28 GB | ~90–110 GB | ❌ OOM risk |
| **8B Full-FT + ZeRO-3 / FSDP2 CPU Opt Offload** *(200 GB RAM)* | **~16–24 GB** | **0–8 GB** | ~22–28 GB | **~38–60 GB** | ✅ **Primary target** *(~2–4 s CPU step hidden behind 1–3 min rollouts)* |
| **8B Full-FT + 8-bit AdamW** | ~41–49 GB | 0–8 GB | ~22–28 GB | **~63–85 GB** | ✅ **Backup #1** |
| **8B LoRA (`r=64`, all linear)** | ~18–20 GB | **0 GB** *(disable adapter)* | ~18–24 GB | **~36–44 GB** | ✅ **Backup #2** *(fastest, free exact KL)* |

---

## 6. Eden Task Board Manifest (Mapping to `TaskSpec`)

All tasks run via `jobs/worker/` (`src/mas_deepr_eden/queue/schema.py::TaskSpec`):

| Task ID | Shape | Priority | Profile | `requires` | `done_marker` | `min_tmp_gb` |
|---|---|---:|---|---|---|---:|
| `probe-8b-think` | `W1` | 90 | `qwen3-8b-think` | `[]` | `runs/probes/8b-think/DONE` | 60 |
| `probe-teacher-think` | `W2` | 90 | `qwen3-235b-think` | `[]` | `runs/probes/teacher-think/DONE` | 200 |
| `spike-open-instruct-8b` | `W4` | 100 | `qwen3-8b-think` | `[]` | `runs/grpo/spikes/open-instruct/DONE` | 150 |
| `spike-trl-8b` | `W4` | 95 | `qwen3-8b-think` | `[]` | `runs/grpo/spikes/trl/DONE` | 150 |
| `spike-verl-8b` | `W4` | 90 | `qwen3-8b-think` | `[]` | `runs/grpo/spikes/verl/DONE` | 150 |
| `gen-8b-think-5k` | `W2` | 85 | `qwen3-235b-think` | `["runs/probes/teacher-think/APPROVED"]` | `runs/gen/v3-think/EXPORT_DONE` | 220 |
| `sft-8b-think` | `W2` | 85 | `qwen3-8b-think` | `["runs/gen/v3-think/EXPORT_DONE"]` | `runs/sft/qwen3-8b-think/TRAIN_DONE` | 180 |
| `grpo-smoke-mas-8b` | `W4` | 95 | `qwen3-8b-think` | `["runs/grpo/ENGINE_CHOSEN"]` | `runs/grpo/smoke-8b/DONE` | 150 |
| `grpo-stage1-8b-think` | `W4` | 90 | `qwen3-8b-think` | `["runs/sft/qwen3-8b-think/BEST_READY", "runs/grpo/smoke-8b/DONE"]` | `runs/grpo/8b-think-s1/DONE` | 180 |
| `grpo-stage2-8b-think` | `W4` | 90 | `qwen3-8b-think` | `["runs/grpo/8b-think-s1/DONE"]` | `runs/grpo/8b-think-s2/DONE` | 180 |
| `eval-final-<model>` | `W1` / `W2` | 70 | `<profile>` | `["<ckpt>/READY"]` | `runs/eval_final/<model>/DONE` | 80 |

---

## 7. Risk Register & Defense-Safe Fallbacks

| Risk | Trigger | Pre-Built Fallback |
|---|---|---|
| **`W4` (`-N 2`) queue starves >48 h** | `W4-1` still pending after Dec 29 | If `veRL` passes Spike 3, run **1-node `W2` colocated HybridEngine** GRPO on 8B (or 4B-SFT) immediately without waiting for 2 nodes. |
| **Thinking teacher too slow / context explodes >24k** | `probe-teacher-think` <150 q/h or >15% >24k | Fallback A: **8B Thinking R1-Zero GRPO** (direct from base, if `probe-8b-think` valid calls >95%).<br>Fallback B: **8B Non-Thinking SFT → GRPO** reusing existing 34,158 `v2` rows (zero regen wait). |
| **`open-instruct` HEAD breaks on `sm_120`** | Spike 1 fails >4 h debugging | Immediately promote Spike 2 (**patched TRL**) or Spike 3 (**`veRL`**) — already built and queued in the same `W4-1` slot. |
| **8B Full-FT GRPO OOMs even with CPU offload** | Spike peak >88 GB/GPU | Flip profile flag to **8B LoRA (`r=64`)** (~38–44 GB/GPU, free exact KL reference model). |
| **Jan 10 arrives mid-8B GRPO** | Clock hits freeze date | We already have **completed 4B SFT**, **8B Thinking SFT**, **Stage 1/partial Stage 2 GRPO checkpoints** (exported every 10–20 steps), and **Teacher** all evaluated on the full 4-benchmark suite. |
