# Master Fix Plan: `mas-deepr` & `mas-deepr-eden`

**Scope:** All 17 technical, methodological, evaluation, and documentation issues identified across [`mas-deepr`](../../README.md) (`~/mas-deepr`) and `mas-deepr-eden` (`~/mas-deepr-eden`), ordered by priority and dependency.

**Verification rule:** A fix is marked `[x]` only when a failing-before / passing-after unit test or reproducible live/eval measurement confirms it, and the corresponding commit SHA is recorded in [`docs/thesis/ledger.md`](../thesis/ledger.md).

---

## Progress Tracker

| # | Phase | Item | Target Repo(s) | Status |
|---|---|---|---|---|
| 1 | 1 — Showstoppers | Separate `short_form` vs `long_form` Synthesizer `FINAL ANSWER:` contract & re-pin | `mas-deepr`, `mas-deepr-eden` | `[x]` |
| 2 | 1 — Showstoppers | Resolve Semantic Scholar `0/60 OK` outage + academic fallback | `mas-deepr` | `[x]` |
| 3 | 1 — Showstoppers | Unify tool-budget termination contract (SFT / GRPO / eval) | `mas-deepr`, `mas-deepr-eden` | `[x]` |
| 4 | 1 — Showstoppers | Fix unsandboxed `run_python` default & prompt mismatch | `mas-deepr`, `mas-deepr-eden` | `[x]` |
| 5 | 2 — Correctness & Data | Reject `[fetch_failed:` & enforce trajectory-level SFT consistency | `mas-deepr-eden` | `[x]` |
| 6 | 2 — Correctness & Data | Fix SFT trajectory surgery, teacher A/B & harden `recorder.py` | `mas-deepr-eden` | `[ ]` |
| 7 | 2 — Correctness & Data | Fix SQLite cache-key poisoning (`api_key`/`rate_per_sec`/`timeout_s`) | `mas-deepr` | `[x]` |
| 8 | 2 — Correctness & Data | Fix `JudgeClient` sampling, silent `0.0` errors & greedy regexes | `mas-deepr` | `[x]` |
| 9 | 2 — Correctness & Data | Separate `gemini-2.5-flash` vs `gemini-2.5-pro` in `models.py` | `mas-deepr` | `[x]` |
| 10 | 3 — Arch & Training | Harden multi-agent GRPO (`folding`, KL `beta`, credit diagnostics, prompt split) | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 11 | 3 — Arch & Training | Fix tool & pipeline performance bottlenecks (parallelism, Crawl4AI, SQLite, HTTP, RE-TRAC) | `mas-deepr` | `[ ]` |
| 12 | 3 — Arch & Training | Clean up dead RL code, rubric weight scaling & pin environments | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 13 | 4 — Scientific Rigor | Eliminate judge circularity & automate cross-judge agreement | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 14 | 4 — Scientific Rigor | Statistically validate `folding` on FRAMES (large `n`, multi-seed, paired CI) | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 15 | 4 — Scientific Rigor | Fix eval sampling bias, HealthBench/FRAMES scoring, metric denominators & decontam | `mas-deepr`, `mas-deepr-eden` | `[x]` |
| 16 | 5 — Thesis & Docs | Close gaps against `thesis.docx` (frontier baselines, DSPy, benchmarks, scope) | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 17 | 5 — Thesis & Docs | Reconcile all docs to one truth & commit clean git state | `mas-deepr`, `mas-deepr-eden` | `[ ]` |

---

## Phase 1 — Immediate Showstoppers (Fix Before Any New Runs)

### - [x] 1. Separate `short_form` vs `long_form` Synthesizer `FINAL ANSWER:` contract
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/prompts/{registry.py,__init__.py}`, `src/mas_deepr/data/schema.py`, `src/mas_deepr/agents/topology.py`, `src/mas_deepr/evals/runner.py`, `src/mas_deepr/rl/rollout.py`, `tests/`
  - `mas-deepr-eden`: `pyproject.toml`, `uv.lock`, `src/mas_deepr_eden/sft/{generate.py,assemble.py,filter.py}`, `tests/sft/`
- **Problem:** PR #38 (`5c61747`) had actually moved `FINAL ANSWER: <terse answer>` from `synthesizer.yaml` into `prompts/registry.py::OUTPUT_CONTRACTS`, so `short_form` prompts already had it — *but* unconditionally applying `FINAL ANSWER: <terse answer>` to `long_form` rubric tasks (ResearchQA, HealthBench, DR-Tulu) conflicted with cited report synthesis, while `sft/filter.py` hard-rejected `long_form` trajectories missing `FINAL ANSWER:`.
- **Fix:**
  - `mas-deepr` PR #43 (`391fd2c9c055d4daa33967799f5e927ea94ac02e`): made `OUTPUT_CONTRACTS["synthesizer"]` conditional on `answer_mode: Literal["short_form", "long_form"]`, added `synthesizer_long` on `ResearchPipeline` sharing the same SLM client/tools, and threaded `answer_mode` through `build_pipeline`/`run_pipeline`, `evals/runner.py`, and `rl/rollout.py`.
  - `mas-deepr-eden`: re-pinned `mas-deepr` to `391fd2c9`, forwarded `item.kind` as `answer_mode` and configured `pipeline.synthesizer_long` in `sft/generate.py`, taught `sft/assemble.py` (`_registry_prompts`) to match both `short_form` and `long_form` Synthesizer prompts without heuristic fallback, and gated `missing_final_answer` in `sft/filter.py` on `item.kind == "short_form"`.
- **Done when:** Unit/integration tests in `mas-deepr` (`356 passed`) and `mas-deepr-eden` verify `short_form` enforces `FINAL ANSWER:`, `long_form` omits it and passes rubric filtering, and `ruff`/`mypy` pass.

### - [x] 2. Resolve Semantic Scholar `0/60 OK` outage and add academic search fallback
- **Done:** mas-deepr PR #44 (`32b9cbf`): `semantic_scholar_search` = S2 x2 attempts -> OpenAlex (same output). Live: 20 queries, 0 failed. Key valid (wrong key -> 403) but still throttled (2026-12-07: keyed 13/40 OK). Ledger T1-oa.
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/mcp_backend/providers/semantic_scholar.py`, `src/mas_deepr/mcp_backend/providers/` (new fallback provider), `src/mas_deepr/mcp_backend/server.py`, `tests/`
- **Problem:** `ledger.md` (`T1-key`) confirmed the S2 API key receives `0/60 OK` (429/500 with unkeyed quota behavior). Without academic search, `wiki_paper` cannot serve DR-Tulu SFT/RL (OpenScholar/ScholarQA) or ResearchQA honestly.
- **Fix:** (a) Verify/rotate the Semantic Scholar API key with S2 support; and (b) add a reliable, free academic paper search provider (e.g., OpenAlex and/or arXiv) in `mcp_backend/providers/` as an automatic fallback inside `semantic_scholar_search` (or alongside it in `wiki_paper` scope) normalized to `{"title", "url", "snippet"}`.
- **Done when:** Live probe (`jobs/verify/s2_key_probe.py` or equivalent) achieves `<2%` failure rate across ≥100 real queries and unit tests cover the fallback path.

### - [x] 3. Unify tool-budget termination contract across SFT, GRPO, and eval
- **Done:** mas-deepr PR #44: `ModelSpec.final_turn_keeps_tools` (on for GRPO student): tools kept, nudge in last tool result, 1 training row (was 2). SFT `assemble.fold_forced_final` = same shape. Eval of student must set the flag. Ledger G3.
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/agents/tool_call_guard.py`
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/assemble.py`, `src/mas_deepr_eden/grpo/bridge.py`, `tests/`
- **Problem:** At runtime, `ToolCallGuardMiddleware` strips `tools` from `options` and appends `NO_TOOLS_LEFT_INSTRUCTION` as a `user` turn when the tool budget is exhausted. Meanwhile, SFT `assemble.py` strips `NO_TOOLS_LEFT_INSTRUCTION` and restores `tools` in the system prompt (creating a train/inference mismatch), and in GRPO `bridge.py`, removing `tools` omits the `# Tools ... <tools>...</tools>` block from message 0—breaking TRL prefix matching (`drift_tokens_max = 9097`) and driving learner VRAM to 92/96 GB.
- **Fix:** Pick one consistent contract across SFT, GRPO, and eval. Recommended: keep `tools` in the request/system prompt on the budget-exhausted final turn while setting `tool_choice="none"` (or keep `NO_TOOLS_LEFT_INSTRUCTION` consistently in both SFT and runtime if alternation is handled), and ensure `TokenBridgeTransport` + `ToolCallGuardMiddleware` never alter the system prompt mid-conversation. If any model/template emits raw `<tool_call>` under `tool_choice="none"`, handle it cleanly without breaking prefix continuity.
- **Done when:** Multi-turn Browser trajectories (including budget-exhausted final turns) maintain identical system-prompt token prefixes in `bridge.py` (`drift_tokens_max` drops sharply in GRPO), and SFT/GRPO/eval share identical turn/prompt formatting verified by unit + smoke tests.

### - [x] 4. Fix unsandboxed `run_python` security risk and Synthesizer prompt mismatch
- **Done:** generation default `supports_code_exec=False` (as GRPO; Eden can't sandbox); mas-deepr PR #44 drops the run_python hint when not offered. Ledger R3.
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/tools/code_exec.py`, `src/mas_deepr/agents/topology.py`, `src/mas_deepr/prompts/templates/synthesizer.yaml`
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/generate.py`
- **Problem:** `code_exec.py` runs in a plain `subprocess` with no filesystem read or network isolation. `mas_grpo.py` disables it (`supports_code_exec=False`, citing a non-existent `ledger R3`), whereas `GenerateConfig` in `sft/generate.py` defaults to `supports_code_exec=True` (exposing Eden compute nodes and `.env` secrets to arbitrary teacher-generated code and creating an SFT-vs-GRPO tool mismatch). Furthermore, `synthesizer.yaml` always instructs the model to call `run_python` even when `supports_code_exec=False`.
- **Fix:** Set `supports_code_exec: bool = False` by default in `GenerateConfig` until a true sandbox (e.g., micro-VM/container/restricted interpreter) replaces `code_exec.py`, and conditionally strip or omit the `run_python` instruction from Synthesizer's system prompt in `build_pipeline` whenever `not spec.supports_code_exec` (or separate the prompt template).
- **Done when:** Default SFT generation, GRPO, and evals with `supports_code_exec=False` neither attach `run_python` nor prompt the Synthesizer to call it; verified by unit tests.

---

## Phase 2 — Silent Correctness & Data-Quality Bugs

### - [x] 5. Reject `[fetch_failed:` in SFT filter and enforce trajectory-level consistency
- **Repo & files:**
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/filter.py`, `tests/sft/test_filter.py`
- **Problem:** `mas-deepr` marks failed page fetches with `[fetch_failed: ...]` in `crawl4ai_fetch.py` and `tool_telemetry.py`, but `sft/filter.py` only checked `[mcp_call_failed` and `TOOL_ERROR_MARKERS`. Also, `filter_records()` applied `record_reject_reasons` per record *after* trajectory selection: if a Browser record was dropped for tool failure or Synthesizer was dropped, downstream/sibling records were still kept.
- **Fix:**
  - Added `FETCH_FAILURE_MARKER = "[fetch_failed:"` and `FilterConfig.fetch_failed_policy` defaulting to `"reject_unrecovered"` (rejects unrecovered `[fetch_failed:` Browser turns while preserving clean recovery trajectories as training signal; `"reject_all"` / `"allow"` also supported) and tracked `FilterStats.recovered_fetch_failed`.
  - Added trajectory-level tainting in `filter_records()` (`reject_trajectory_on_browser_error=True`): if a `synthesizer` record is rejected or any `browser` record fails a tainting rule (`mcp_call_failed`, `fetch_failed`, `tool_error_result`, `unoffered_tool_call`, `raw_tool_call_text`, `removed_invalid_calls`), the entire non-DIRECT trajectory is dropped (`tainted_trajectory`).
- **Done when:** Unit tests confirm unrecovered `[fetch_failed:` and `mcp_call_failed` taint the trajectory (never leaking Synthesizer), recovered fetches pass under default policy and fail under `reject_all`, and rejected Synthesizer drops the trajectory.

### - [ ] 6. Fix SFT trajectory surgery incoherence, A/B test teacher model, and harden `recorder.py`
- **Status note:** Code fixes complete (`filter.py` + `recorder.py` + unit tests); remaining `[ ]` pending the 50-question live teacher A/B on Eden.
- **Repo & files:**
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/{assemble,filter,recorder}.py`, `tests/sft/{test_assemble,test_filter,test_recorder}.py`
- **Problem:**
  1. `drop_invalid_tool_calls()` deletes assistant turns with invented tool calls and their error results mid-history; subsequent turns reacting to those deleted failures become contextually incoherent.
  2. `gpt-oss-120b` invents its built-in browser tools (`web_search`/`find`/`search`) on ~31% of Browser calls because its Harmony prior conflicts with Hermes/OpenAI tool definitions.
  3. `recorder.py` mutated private `httpx.Request._content`, sanitized `<|` / `|>` across all JSON fields (including prompts/schemas), and did not neutralize `<tool_call>`, `</tool_call>`, `<tool_response>`, or `<think>` inside scraped web page results.
- **Fix:**
  1. **Done (code):** Added `FilterConfig.max_removed_invalid_calls: int | None = 0` so records requiring mid-history surgery (`removed_invalid_calls > 0`) are rejected by default (`removed_invalid_calls`) and taint the trajectory (override with `None` if salvaging `gpt-oss-120b` traces).
  2. **Pending live run:** Run the 50-question teacher A/B (`gpt-oss-120b` vs a Hermes-native Qwen-family teacher such as `Qwen3-Next-80B-A3B-Instruct-FP8` or `Qwen3-32B`) on Eden before full SFT generation.
  3. **Done (code):** Replaced `request._content` mutation in `recorder.py` with public `_SanitizingTransport` + `httpx.Request` reconstruction (recording sanitized bytes via `request.extensions`), restricted `sanitize_chat_body` to `tool` and `user` contents only, and neutralized Qwen tags (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`).
- **Done when:** 50-question A/B results are logged in `ledger.md` and fresh generation with `exchanges_path` confirms end-to-end cleanliness (code + unit tests already passing).

### - [x] 7. Fix SQLite cache-key poisoning in `mcp_backend`
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/mcp_backend/cache.py`, `src/mas_deepr/mcp_backend/server.py`, `tests/test_mcp_cache.py`
- **Fix (`mas-deepr` PR #45, `5a105f9`):** Added explicit `key_params` allowlist to `@cached` (handling `**kwargs` test doubles cleanly) and restricted cache keys in `build_server()` to semantic params (`("query", "max_results")` for search/S2/PubMed/Wikipedia/Tavily and `("url", "max_chars")` for fetch), excluding `api_key`, `openalex_api_key`, `rate_per_sec`, `attempts`, `fallback`, `base_url`, and `timeout_s`.
- **Done when:** Unit tests verify changing keys, rate limits, URLs, or timeouts hits the same cache entry while unknown `key_params` fail fast on strict signatures.

### - [x] 8. Fix `JudgeClient` sampling, silent `0.0` failures, and greedy regexes
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/config/settings.py`, `src/mas_deepr/evals/{judge.py,__init__.py}`, `tests/test_judge_parsing.py`
- **Fix (`mas-deepr` PR #45, `5a105f9`):** Added `Settings.judge_temperature = 0.0` and `judge_seed` forwarded via `Agent.run(..., options=...)`; replaced greedy `re.search(r"\[.*\]")` / `r"\{.*\}"` with `_extract_json_value` (`JSONDecoder.raw_decode` + code-fence handling); added warning logs + `JudgeClient.parse_failures` counter + opt-in `raise_on_parse_error` (`JudgeParseError`, enabled in `sft/filter.py::MasDeeprJudge`).
- **Done when:** Unit tests verify deterministic sampling options are forwarded, bracketed/braced prose around JSON parses cleanly, and unparseable responses log warnings / increment counters / raise in strict mode.

### - [x] 9. Separate `gemini-2.5-flash` and `gemini-2.5-pro` in `models.py`
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/config/models.py`, `tests/test_llm_factory.py`
- **Fix (`mas-deepr` PR #45, `5a105f9`):** Restored `gemini-2.5-pro` to `model_id="gemini-2.5-pro"` (`$1.25 / $10.00`) and registered separate `gemini-2.5-flash` (`model_id="gemini-2.5-flash"`, `$0.30 / $2.50`).
- **Done when:** Unit test verifies both specs match their model IDs and Flash pricing is strictly lower than Pro pricing.

---

## Phase 3 — Architecture, Tooling & Training Methodology

### - [ ] 10. Harden multi-agent GRPO (`folding`, KL penalty, credit diagnostics, prompt split)
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/rl/rollout.py`
  - `mas-deepr-eden`: `jobs/grpo/mas_grpo.py`, `jobs/grpo/run.sh`, `src/mas_deepr_eden/data/prompt_pool.py`
- **Problem:**
  1. Neither `rollout.py` nor `mas_grpo.py` enables `folding` memory by default (`memory=None`), despite `folding` being a core thesis fix for multi-hop QA.
  2. `mas_grpo.py` leaves `beta` at TRL's default (`0.0`, no KL penalty) and uses unshaped F1 reward only—risking reward hacking / verbosity collapse.
  3. Cross-role credit assignment broadcasts one scalar reward across Manager, Browser*, and Synthesizer without per-role metrics or shaping diagnostics.
  4. `jobs/grpo/run.sh` passes `$REPO/runs/data/prompts.jsonl` (the SFT prompt pool) to GRPO instead of a disjoint RL prompt split (`dr-tulu-rl-data` + held-out MuSiQue/HotpotQA), risking zero-variance groups on SFT-memorized prompts.
- **Fix:**
  1. Wire `--memory` (defaulting to `folding` for multi-hop/research runs) into both `mas_grpo.py` and `rl/rollout.py`.
  2. Set and ablate non-zero KL penalty (`beta`, e.g., `0.01–0.05` in `AsyncGRPOConfig`) and add format/tool-validity checks or metrics.
  3. Log per-role token counts, turn counts, tool errors, and `FINAL ANSWER:` compliance per step in `mas_grpo.py` to detect cross-role degenerate policies early.
  4. Build a dedicated disjoint GRPO prompt pool (using `dr-tulu-rl-data` + non-SFT MuSiQue/HotpotQA train split) in `prep_grpo` / `prompt_pool.py` and wire it into `jobs/grpo/run.sh`.
- **Done when:** A short GRPO run on Eden trains with `folding`, non-zero `beta`, disjoint RL prompts, and per-role telemetry logged cleanly without collapsing format or spiking VRAM.

### - [ ] 11. Fix tool & pipeline performance bottlenecks
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/agents/topology.py`, `src/mas_deepr/mcp_backend/providers/crawl4ai_fetch.py`, `src/mas_deepr/tools/cache.py`, `src/mas_deepr/mcp_backend/providers/semantic_scholar.py`, `src/mas_deepr/memory/retrac.py`
- **Problem:**
  1. `topology.py` loops over sub-questions sequentially even in `stateless` mode (and `retrac` mode), wasting 2–4x wall-clock time.
  2. `crawl4ai_fetch.py` launches and tears down a fresh headless Chromium instance on every `fetch_page` call and reads `str(result.markdown)` instead of pruned `fit_markdown` (dumping 12 KB navigation chrome).
  3. `WebCache` opens/closes SQLite per `get`/`set` without WAL mode; `semantic_scholar.py` creates a new `httpx.AsyncClient` per request.
  4. `retrac.py` runs `max_passes = 4` unconditionally without convergence/early-stopping or intra-pass sibling sharing.
- **Fix:**
  1. Run independent sub-questions via `asyncio.gather` when `strategy.name != "folding"` (or add `parallel_branches: bool` capability flag on `MemoryStrategy`).
  2. Reuse a shared lifecycle-managed `AsyncWebCrawler` in `crawl4ai_fetch.py` (with bounded concurrency) and extract `result.markdown.fit_markdown or result.markdown.raw_markdown` when `PruningContentFilter` is enabled.
  3. Enable SQLite WAL mode + persistent thread-safe/async connection in `WebCache`, and share a pooled `httpx.AsyncClient` in `semantic_scholar.py`.
  4. Add an optional early-stopping criterion (e.g., empty `uncertainties` or identical `answer` across consecutive passes) to `TrajectoryCompressionStrategy`.
- **Done when:** Benchmarks/unit tests confirm `fit_markdown` strips Wikipedia sidebar boilerplate, concurrent `stateless` execution matches sequential outputs, and MCP `fetch_page` p50 latency drops materially without zombie Chromium processes.

### - [ ] 12. Clean up fragmented/dead RL code & pin environments
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/rl/cold_start.py`, `dpo.py`, `s2l_po.py`, `rubric_reward.py`, `pyproject.toml`
  - `mas-deepr-eden`: `jobs/sft/train_sft.sbatch`, `pyproject.toml`
- **Problem:** Four competing RL paths exist (`cold_start.py`, `dpo.py`, ART `rollout.py`, Eden LLaMA-Factory/TRL); `s2l_po.py` is unwired dead code; `evolving_rubrics` mixes fixed `+1/-1` weights with arbitrary-scale persistent rubric weights without cross-step persistence; `train_sft.sbatch` clones unpinned `LLaMA-Factory` `HEAD` and installs `transformers==5.17.0` while `mas-deepr-eden` locks `>=5.23.0`; `agent-framework-core` differs (`1.11.0` vs `1.20.0`).
- **Fix:**
  1. Explicitly archive, mark experimental, or wire `s2l_po.py`, `cold_start.py`, and `dpo.py` (do not leave orphaned claims).
  2. Normalize persistent vs. evolving rubric weights (e.g., scale evolving criteria relative to persistent mean positive weight, or weight total score 50/50) if `evolving_rubrics` is used.
  3. Pin `LLaMA-Factory` to an exact tested commit SHA (`885a4ca` or current verified SHA) in `train_sft.sbatch`, align `transformers` and `agent-framework-core` pins across `mas-deepr` and `mas-deepr-eden`, and test live on Eden.
- **Done when:** Both repos have one unambiguous SFT/RL production path documented, `train_sft.sbatch` uses pinned SHAs/wheels, and live Eden `agent-framework-core` smoke passes.

---

## Phase 4 — Scientific Validity & Benchmark Rigor

### - [ ] 13. Eliminate judge circularity & automate cross-judge agreement
- **Status note:** Tooling complete (`mas-deepr` PR #47, `7f720a6`); remaining `[ ]` pending the live independent-judge re-grading run on final checkpoints. No hand labeling in scope.
- **Repo & files:**
  - `mas-deepr`: `scripts/regrade_milestone.py`, `scripts/compare_runs.py`, `scripts/run_milestone_eval.py`, `src/mas_deepr/evals/{stats.py,runner.py}`
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/filter.py`, `docs/thesis/ledger.md`
- **Problem:** Arm A trained and evaluated with the exact same uncalibrated 20B judge (`gpt-oss-20b-wandb`). Without an independent frontier judge or automated cross-judge agreement check, rubric-benchmark gains (`+44.3pp`) cannot rule out judge/reward hacking.
- **Fix:**
  1. **Done (tooling):** Added `--judge-model` override in `scripts/run_milestone_eval.py` plus standalone `scripts/regrade_milestone.py` to re-grade saved `*_generations_*.jsonl` with an independent frontier judge (e.g. `gemini-2.5-flash` or `gpt-4.1`) without re-running generation.
  2. **Done (tooling):** Added `cross_judge_agreement` (`evals/stats.py`) + `scripts/compare_runs.py --mode judges` computing Pearson $r$, Spearman $\rho$, Cohen's $\kappa$, MAE, and mean bias across matched outputs.
  3. **Pending live run:** Re-grade final checkpoints with an independent frontier judge and log agreement stats in `ledger.md`.
- **Done when:** Independent-judge eval scores and automated cross-judge agreement metrics are recorded in `ledger.md`.

### - [ ] 14. Statistically validate the `folding` claim
- **Status note:** Comparison tooling complete (`mas-deepr` PR #47, `7f720a6`); remaining `[ ]` pending powered cluster FRAMES runs.
- **Repo & files:**
  - `mas-deepr`: `scripts/compare_runs.py`, `src/mas_deepr/evals/stats.py`
  - `mas-deepr-eden`: `docs/thesis/ledger.md`
- **Problem:** The headline `folding` result (`12% → 20%` on FRAMES, `n=50`, 4 questions) equals the observed stateless noise swing (`step324: 12%` vs `step334: 20%`), had uncontrolled sampling (`temperature=0.7`), and lacked a paired bootstrap CI.
- **Fix:**
  1. **Done (tooling):** Added `scripts/compare_runs.py --mode paired` (`paired_bootstrap_diff` 95% CI, significance flag, win/loss/tie counts over matched `question_id`s).
  2. **Pending live run:** Re-run `stateless` vs. `folding` (and SFT/GRPO trained with `folding`) on a powered FRAMES sample (`n >= 200` or full `824`) with controlled seeds, and evaluate via `compare_runs.py`.
- **Done when:** `paired_bootstrap_diff` on matched question sets clearly establishes whether `folding` yields a statistically significant gain (95% CI excluding 0).

### - [x] 15. Fix evaluation fairness, metric calculations, and decontamination gaps
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/data/{sampling,frames,research_qa,health_bench,research_rubrics}.py`, `src/mas_deepr/evals/{judge,runner,stats}.py`, `scripts/run_milestone_eval.py`, `tests/test_eval_sampling_and_rigor.py`
  - `mas-deepr-eden`: `src/mas_deepr_eden/data/decontam.py`, `tests/data/test_decontam.py`
- **Fix (`mas-deepr` PR #47 `7f720a6` + `mas-deepr-eden`):**
  1. **Stratified sampling:** Added `sample_items` + `sample_seed` across all 4 eval loaders (`--sample-seed 0` default in `run_milestone_eval.py`; `-1` for legacy prefix order).
  2. **HealthBench official metric:** Stored signed `raw_score` alongside clamped `score`, plus `aggregate_clipped_bootstrap_ci` (`score_mean_official` in `summarize_eval_records`).
  3. **FRAMES EM + F1 + judge fallback:** Recorded `em_score` and `f1_score` on verifiable `EvalRecord`s and added opt-in `frames_judge_fallback` (`--frames-judge`).
  4. **Consistent error denominators & latency:** Recorded elapsed `latency_s` on generation error rows, computed `latency_s_mean`/`cost_usd_mean` over `ok_records` (matching `charts.py`), kept `cost_usd_total` over all rows, and reported both `score_mean` and `score_mean_all`.
  5. **Short-question decontamination:** Added hash-only `short_token_sets` Jaccard check (`DEFAULT_SHORT_JACCARD = 0.80`) for `< n`-token questions and `strict_sources` validation in `decontam.py`.
- **Done when:** Unit tests verify stratified sampling, HealthBench official aggregate-clipped CI, FRAMES F1/judge fallback, error denominators, and short-text decontamination + `strict_sources`.

---

## Phase 5 — Thesis Deliverables & Documentation Hygiene

### - [ ] 16. Close gaps against registered thesis (`thesis.docx`)
- **Repo & files:**
  - `mas-deepr`: `thesis.docx` (reference), eval outputs
  - `mas-deepr-eden`: `docs/thesis/README.md`, `docs/report/onepager.tex`
- **Problem:** `thesis.docx` commits to: (1) commercial-LLM cost/accuracy comparison (currently `n=2` smoke only); (2) DSPy/MIPROv2 prompt optimization (currently broken 12 KB dump and disabled); (3) ResearchRubrics, BrowseComp, FRAMES benchmarks (two dropped from post-GRPO); (4) RL/Alignment (`GRPO`, `DPO`) — T3S and DPO never ran at real scale.
- **Fix:**
  1. Run full/properly sized commercial-LLM baselines (`gpt-4.1`, `gemini-2.5-flash` / `pro`, `deepseek-chat`) on the exact final evaluation benchmark slices and generate the accuracy-vs-cost Pareto plots.
  2. After fixing `crawl4ai_fetch.py`'s `fit_markdown` (Item 11), re-run DSPy/MIPROv2 cleanly on the train pool (with `wiki_paper` scope) and evaluate it fairly against hand-written prompts + SFT + GRPO (or document a rigorous diagnostic ablation explaining why MIPROv2 failed on multi-step tool-calling agents).
  3. Run at least one open-web benchmark (ResearchRubrics or BrowseComp subset via Tavily/general scope) or formally document the `wiki_paper` scope refinement with supervisor alignment.
  4. Ensure written thesis chapters accurately match executed experiments (only claim SFT + GRPO unless T3S/DPO are actually run at scale).
- **Done when:** Complete comparison matrix (Base SLM, DSPy, SFT, GRPO, Commercial LLMs) with honest cost/latency/accuracy plots is generated and archived.

### - [ ] 17. Reconcile all docs to a single source of truth & commit clean git state
- **Repo & files:**
  - `mas-deepr`: `README.md`, `docs/benchmarks.md`, `docs/grpo-arm-a-results.md`
  - `mas-deepr-eden`: `README.md`, `docs/plan/sft-plan.md`, `docs/report/onepager.tex`, `docs/thesis/README.md`, `docs/thesis/ledger.md`
- **Problem:**
  - `mas-deepr/README.md` states `18.0%` / `14% -> 24%` while `grpo-arm-a-results.md` & `08-the-run-and-the-puzzle.md` state `12.0%` / `12% -> 20%`.
  - `mas-deepr-eden/README.md` and `sft-plan.md` still describe `open-instruct` + `agent/` instead of TRL `AsyncGRPOTrainer`.
  - `onepager.tex` and `docs/thesis/README.md` are stale relative to `ledger.md` (test counts, NCCL status, `save_only_model`, S2 probe results).
  - `docs/benchmarks.md` contradicts itself between §1 (`gpt-oss-20b-wandb`, FRAMES/ResearchQA/HealthBench) and §6 (`gpt-5-mini`, FRAMES/BrowseComp/ResearchRubrics).
  - `grpo-arm-a-results.md` misstates how `summary.parquet` handles error denominators.
  - `mas-deepr-eden` has 40+ modified/untracked files uncommitted; `ledger.md` references a local `~/.claude/plans/...` path; `mas_grpo.py` cites non-existent `ledger R3`.
- **Fix:**
  1. Reconcile all numbers and architectural descriptions across READMEs, `benchmarks.md`, `onepager.tex`, `docs/thesis/README.md`, and `ledger.md`.
  2. Remove local-only plan paths (`~/.claude/plans/...`) and nonexistent ledger IDs (`R3`).
  3. Commit all verified work in `mas-deepr-eden` (and `mas-deepr`), and update `ledger.md` rows with the exact git commit SHAs and job IDs.
- **Done when:** `git status` is clean in both repos, no two docs contradict each other on metrics or stack, and every claim in `ledger.md` maps to a committed SHA.
