# SFT plan: mas-deepr on Qwen3-4B-Instruct-2507 (dr-tulu style), RTX PRO 6000 Blackwell

## Context
mas-deepr-eden is a scaffold: README only, empty `sft/`, `rl/`, `agent/`. Goal: SFT then GRPO a 4B policy for the mas-deepr environment, the same recipe as dr-tulu.
- mas-deepr environment: Manager → Browser(×≤4) → Synthesizer, one shared model, native OpenAI tool calls through MAF, MCP tools in the `wiki_paper` scope.
- dr-tulu used: LLaMA-Factory fork with tool_output span masking, Qwen3-8B, 16k cutoff, lr 4e-5, 5 epochs, ZeRO-3, 8×H100 (per the paper). Its data is a single-agent text format: `<call_tool>`, `<tool_output>`, `<answer>`.

This plan covers SFT end to end. GRPO is noted only where SFT choices affect it.

**Decisions taken:**
- Data: **hybrid**. Regenerate trajectories from dr-tulu questions with the live mas-deepr pipeline, plus LLM-rewritten dr-tulu traces as Browser augmentation.
- Teacher: **self-hosted** open model.
- Base model: **Qwen3-4B-Instruct-2507** (no thinking).
- Hardware: 2 nodes × 2 RTX PRO 6000 (96GB, sm_120). Inter-node link unknown, so assume Ethernet.

---

## Current limitations and fixes

### 1. Blackwell sm_120 vs the pinned dr-tulu stack (main blocker)
dr-tulu pins torch 2.6+cu124, vLLM 0.8.5, flash-attn 2.7.2, deepspeed 0.15.4, transformers ≤4.52.4. **cu124 builds have no sm_120 kernels**, so this stack will not run on RTX PRO 6000.

Fix: move to a cu128+ stack. Don't run the dr-tulu forks as-is.

| Component | Use on Blackwell |
|---|---|
| Driver / CUDA | Driver ≥570, CUDA 12.8 or 12.9 |
| torch | ≥2.7, cu128 wheels (prefer 2.8) |
| vLLM | ≥0.10.2. Needs cu128 wheels, and mas-deepr's `return_token_ids` requires it anyway |
| Attention | `sdpa` by default. FA2 only if built from source with `TORCH_CUDA_ARCH_LIST=12.0`. FA3 is Hopper-only and FA4 targets sm_100, so neither applies |
| DeepSpeed | ≥0.17 (0.16.0 is buggy) |
| Kernels | Liger kernels (Triton) work and cut memory |
| SFT framework | **Upstream LLaMA-Factory HEAD**, not the dr-tulu fork. Upstream masks `observation` (tool) turns natively, so the span-masking fork isn't needed |
| RL framework (later) | Upstream open-instruct HEAD (newer pins), with the dr-tulu rubric code ported as a plug-in |

Fallback if wheels misbehave: NGC PyTorch container (25.xx), which officially supports sm_120. Run each framework in its own uv env or container, as the eden README already plans.

### 2. Multi-node
- **SFT doesn't need 2 nodes.** Full FT of a 4B model needs about 64GB of state (bf16 weights + grads + fp32 Adam + master copy). ZeRO-3 over 2×96GB leaves ~60GB per GPU for activations at 32k with grad checkpointing + Liger. Training across nodes over Ethernet would be slower than one node.
- **Use node A for training and node B for vLLM** (the teacher during data gen, the eval server after training).
- For GRPO this maps directly onto open-instruct: learners on node A, vLLM engines on node B, Ray cluster across both. The weight sync is ~8GB bf16, which takes seconds even on 10GbE.

### 3. No NVLink on RTX PRO 6000
PCIe P2P can hang NCCL on some drivers. First run `nccl-tests all_reduce_perf` intra-node. If it hangs, set `NCCL_P2P_DISABLE=1`. Over Ethernet, also set `NCCL_SOCKET_IFNAME` and `NCCL_IB_DISABLE=1`.

### 4. Format mismatch: dr-tulu text tags vs mas-deepr native tool calls
- Train on Qwen3's native hermes format (`<tool_call>{json}</tool_call>`, tool results as `tool` role). The Qwen3 chat template renders this, and vLLM parses it back with `--enable-auto-tool-choice --tool-call-parser hermes`.
- mas-deepr runtime stays unchanged.
- For GRPO later, write a small open-instruct tool parser with stop string `</tool_call>`. That's a plug-in, not an engine change.

### 5. mas-deepr gaps that block data generation
- **No message-level traces saved.** `TrajectoryLogger` only keeps the question and answer. `role_turns` is only filled when `capture_logprobs=True`, and it's unverified whether MAF `messages` include the system and user input.
- **The vLLM docs command lacks the tool-parser flags.** This is the likely cause of the known raw `<tool_call>` leak (O2).
- **The compiled browser prompt embeds a Wikipedia dump.** Use the non-compiled `prompts/templates/*.yaml` for SFT.
- **10–25% of rollouts overflow 32k tokens.** Cap fetch_page output during data gen and filter out long examples.

---

## Phases

### Phase 0: environment bring-up (node A + node B)
1. Install the driver and CUDA 12.8. Create uv envs: `gen` (vLLM ≥0.10.2 cu128 + mas-deepr), `sft` (LLaMA-Factory HEAD, torch 2.8 cu128, deepspeed ≥0.17, liger-kernel).
2. Run `nccl-tests` intra-node and inter-node.
3. Smoke test: `vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-auto-tool-choice --tool-call-parser hermes`, mas-deepr MCP server (`scripts/run_mcp_server.py`), then one `run_pipeline` end to end.
4. Smoke test: LLaMA-Factory SFT on Qwen3-0.6B with a toy tool-calling sharegpt set on 2 GPUs with ZeRO-3.
5. Bump mas-deepr in eden: `uv lock --upgrade-package mas-deepr` (the lock pins 046416a, local is 24e9962).

### Phase 1: SFT record schema and trajectory serializer (eden code)
- `src/mas_deepr_eden/sft/schema.py`: pydantic `SFTRecord` with `question_id, source, role, system, tools (JSON schemas), messages (OpenAI format), score, n_tokens, origin ("regen" | "rewrite")`.
- `src/mas_deepr_eden/sft/serialize.py`: turns `PipelineResult.role_turns` into one `SFTRecord` per role call.
  - Reuse `_entries_for_turn`, `_tool_calls`, `_tool_call_id` from `mas_deepr/rl/rollout.py`.
  - Add the role system prompt from `prompts/registry.py::load_prompt`.
  - Add the tool schemas from the MAF tool definitions in `mas_deepr/tools/*.py`.
  - First verify against a real run whether MAF echoes the inputs.
- Each role call becomes a **separate sample**. Don't use the flattened concatenation from `build_trajectory_from_result`.

### Phase 2: prompt pool
- `sft/prompts.py`: load `rl-research/dr-tulu-sft-data` and extract the user question from `conversations`. Tag it short-form or long-form using the dr-tulu system-prompt hints.
- Add the MuSiQue/HotpotQA train split from `mas_deepr/data/train_pool.py`, so there are verifiable short-form answers.
- **Hold out** `rl-research/dr-tulu-rl-data` for GRPO.
- Decontaminate against FRAMES, BrowseComp, ResearchRubrics, ResearchQA and HealthBench using n-gram overlap and exact-question match.
- Target: ~8k regen questions (more if the filter yield is low).

### Phase 3a: teacher regeneration (main data source)
- **Teacher: `gpt-oss-120b`.** MXFP4 is ~65GB, so it fits on one 96GB GPU. vLLM supports Blackwell MXFP4 and native tool calling (harmony/openai parser).
- Run 2 replicas on node B (TP=1 each). Node A can host 2 more replicas until SFT starts.
- Alternative: Qwen3-Next-80B-A3B-Instruct-FP8 (hermes tools, ~80GB). Qwen3-235B FP8 doesn't fit on one node.
- `sft/generate.py`:
  - Async loop calling `build_pipeline` + `run_pipeline(capture_logprobs=False, memory=folding)` against the teacher endpoint, then `serialize`, writing JSONL shards.
  - Patch or wrap so `role_turns` is captured without logprobs.
  - Tenacity retries, resumable via a done-set of question_ids, token and latency telemetry through the existing mas-deepr tracker, no prompt text in console logs.
- Optionally sample 2 trajectories per question (temp 0.7) for rejection sampling.

### Phase 3b: LLM rewrite of dr-tulu traces (Browser augmentation)
- `sft/rewrite_drtulu.py`: for each dr-tulu trace, the teacher splits it into sub-questions and maps the tools:
  - `snippet_search` → `semantic_scholar_search`
  - `google_search` → `wikipedia_search`, or `web_search` if the general scope is used
  - `browse_webpage` → `fetch_page`
- Reformat tool outputs into mas-deepr's `{"title","url","snippet"}` lists and markdown, and emit Browser conversations with native tool_calls.
- Keep a pydantic-validated JSON output, and reject a rewrite when its tool args or outputs aren't traceable to the source trace.
- Rewrite prompts go in YAML at `src/mas_deepr_eden/sft/prompts/*.yaml` (prompt isolation).
- Cap rewrite records at ≤30% of the Browser samples.

### Phase 4: filtering and grading (`sft/filter.py`)
- **Score:**
  - Short-form: `evals/graders.py` `exact_match` / `best_f1` on `FINAL ANSWER` (keep F1 ≥ 0.6 or a judge-correct verdict).
  - Long-form: `JudgeClient.grade_research_rubrics` with the self-hosted judge (gpt-oss-120b on the same server). Keep the top-scoring trajectory per question and require a score above a threshold.
- **Drop:**
  - `[mcp_call_failed`, raw `<tool_call>` text in content, missing `FINAL ANSWER`, unparsable sub-question lists.
  - Samples over 24k tokens, and Browser calls with 0 tool calls (unless the answer came from DIRECT).
- **Balance:** Manager vs Browser vs Synthesizer counts. Keep ~10% Manager `DIRECT:` cases.
- **Report:** yield stats per source and per role.

### Phase 5: export to LLaMA-Factory
- `sft/export_llamafactory.py`: sharegpt with `conversations` (roles `system/human/function_call/observation/gpt`) and a `tools` column. Register in `sft/configs/dataset_info.json`.
- **Template check (critical):** render 20 samples with the `qwen3_nothink` template. Assert that tool calls tokenize exactly as the vLLM hermes parser expects and that `observation` tokens are label-masked. Also run a round-trip test: generate with the base model, parse, compare.

### Phase 6: SFT training (node A, 2 GPUs)
`sft/configs/qwen3-4b-sft.yaml`, starting values:

| Setting | Value |
|---|---|
| Model | Qwen/Qwen3-4B-Instruct-2507, full FT, `template: qwen3_nothink` |
| Parallelism | DeepSpeed ZeRO-3, bf16, `flash_attn: sdpa` (or fa2 if built), `enable_liger_kernel: true`, grad checkpointing |
| Length | `cutoff_len: 24576`, `neat_packing: true` |
| Batch | per_device 1, grad_accum 16 (effective 32 sequences) |
| LR | 1e-5, cosine, warmup 0.05. Lower than dr-tulu's 4e-5 because the instruct base already knows tools |
| Epochs | 3, wd 0 |
| Saving | save each epoch, `save_only_model` |
| Logging | wandb (loss, tokens/s) |

- Estimate: ~15k samples × ~8k tokens × 3 epochs ≈ 360M tokens. At ~150 TFLOPS effective on 2 GPUs, that's roughly 15 hours.
- Run a 1-epoch pilot on 2k samples first.

### Phase 7: evaluation (node B serves the checkpoint)
- `vllm serve <ckpt> --enable-auto-tool-choice --tool-call-parser hermes`, then the mas-deepr `evals/runner.py` on:
  - FRAMES subset
  - ResearchQA test_mini
  - HealthBench subset
- Compare against base Qwen3-4B-Instruct-2507 and the teacher.
- **Also track:** valid tool-call rate, `FINAL ANSWER` presence, context-overflow rate, average tool calls per Browser call.
- Pick the best epoch as the GRPO init.

### Phase 8: handoff to GRPO (outline only)
Upstream open-instruct on Blackwell pins, learners on node A and vLLM on node B, plus these plug-ins:
- hermes tool parser pointed at the mas-deepr MCP
- `VerifierFunction` port of `mas_deepr/rl/rubric_reward.py`
- dataset converter for dr-tulu-rl-data and the MuSiQue/HotpotQA pool

Open issue: open-instruct does single-conversation rollouts, while mas-deepr has multi-role rollouts. Decide later between training the Browser role only and a custom rollout via the MAF pipeline.

---

## Files to create (eden)
- `src/mas_deepr_eden/sft/{schema,serialize,prompts,generate,rewrite_drtulu,filter,export_llamafactory}.py`
- `src/mas_deepr_eden/sft/prompts/rewrite_drtulu.yaml`
- `sft/configs/{qwen3-4b-sft.yaml,dataset_info.json,ds_z3.json}`
- `scripts/serve_teacher.sh`, `scripts/train_sft.sh`, `scripts/serve_eval.sh`
- `tests/sft/test_serialize.py`, `test_export_template.py`, `test_filter.py`

Reused from mas-deepr: `agents/topology.py` (`build_pipeline`, `run_pipeline`), `rl/rollout.py` serializer helpers, `prompts/registry.py`, `evals/graders.py`, `evals/judge.py`, `data/train_pool.py`, `data/dr_tulu_rl_data.py`, `mcp_backend/server.py`.

## Verification
- `uv run ruff check . --fix && uv run ruff format . && uv run mypy . && uv run pytest tests/`
- Unit tests:
  - serializer on a recorded `PipelineResult` fixture
  - template round-trip (tool calls rendered and parsed identically, observation labels = -100)
  - filter rules
- **Pipeline smoke:** 20 questions → generate → filter → export → 50-step SFT on Qwen3-0.6B → serve → `run_pipeline` gives valid tool calls and `FINAL ANSWER`.
- **Full run:** the pilot SFT must beat base Qwen3-4B on the FRAMES subset and the valid tool-call rate before launching the full 3-epoch run.
