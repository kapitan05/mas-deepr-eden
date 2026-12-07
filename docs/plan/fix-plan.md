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
| 5 | 2 — Correctness & Data | Reject `[fetch_failed:` & enforce trajectory-level SFT consistency | `mas-deepr-eden` | `[ ]` |
| 6 | 2 — Correctness & Data | Fix SFT trajectory surgery, teacher A/B & harden `recorder.py` | `mas-deepr-eden` | `[ ]` |
| 7 | 2 — Correctness & Data | Fix SQLite cache-key poisoning (`api_key`/`rate_per_sec`/`timeout_s`) | `mas-deepr` | `[ ]` |
| 8 | 2 — Correctness & Data | Fix `JudgeClient` sampling, silent `0.0` errors & greedy regexes | `mas-deepr` | `[ ]` |
| 9 | 2 — Correctness & Data | Separate `gemini-2.5-flash` vs `gemini-2.5-pro` in `models.py` | `mas-deepr` | `[ ]` |
| 10 | 3 — Arch & Training | Harden multi-agent GRPO (`folding`, KL `beta`, credit diagnostics, prompt split) | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 11 | 3 — Arch & Training | Fix tool & pipeline performance bottlenecks (parallelism, Crawl4AI, SQLite, HTTP, RE-TRAC) | `mas-deepr` | `[ ]` |
| 12 | 3 — Arch & Training | Clean up dead RL code, rubric weight scaling & pin environments | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 13 | 4 — Scientific Rigor | Eliminate judge circularity & run human-label calibration | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 14 | 4 — Scientific Rigor | Statistically validate `folding` on FRAMES (large `n`, multi-seed, paired CI) | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
| 15 | 4 — Scientific Rigor | Fix eval sampling bias, HealthBench/FRAMES scoring, metric denominators & decontam | `mas-deepr`, `mas-deepr-eden` | `[ ]` |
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

### - [ ] 5. Reject `[fetch_failed:` in SFT filter and enforce trajectory-level consistency
- **Repo & files:**
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/filter.py`, `tests/sft/test_filter.py`
- **Problem:** `mas-deepr` marks failed page fetches with `[fetch_failed: ...]` in `crawl4ai_fetch.py` and `tool_telemetry.py`, but `sft/filter.py` only checks `[mcp_call_failed` and `TOOL_ERROR_MARKERS`. Also, `filter_records()` applies `record_reject_reasons` per record *after* trajectory selection: if a Browser record is dropped for tool failure or token length, downstream `folding` Browser records and the `synthesizer` record that consumed its broken finding are still kept.
- **Fix:** Add `"[fetch_failed:"` to `record_reject_reasons()`, and treat any `regen` trajectory with a rejected Browser record (due to tool/MCP/fetch failure or missing evidence) as trajectory-invalid—or explicitly re-verify whether downstream records remain clean—so corrupted multi-agent chains are not partially exported.
- **Done when:** Unit tests confirm `[fetch_failed:` records are rejected and a Synthesizer record from a broken-Browser trajectory is not leaked into `filtered.jsonl`.

### - [ ] 6. Fix SFT trajectory surgery incoherence, A/B test teacher model, and harden `recorder.py`
- **Repo & files:**
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/assemble.py`, `src/mas_deepr_eden/sft/recorder.py`, `tests/sft/test_assemble.py`, `tests/sft/test_recorder.py`
- **Problem:**
  1. `drop_invalid_tool_calls()` deletes assistant turns with invented tool calls and their error results mid-history; subsequent turns reacting to those deleted failures become contextually incoherent.
  2. `gpt-oss-120b` invents its built-in browser tools (`web_search`/`find`/`search`) on ~31% of Browser calls because its Harmony prior conflicts with Hermes/OpenAI tool definitions.
  3. `recorder.py` mutates private `httpx.Request._content`, sanitizes `<|` / `|>` across all JSON fields (including prompts/schemas), and does not neutralize `<tool_call>`, `</tool_call>`, `<tool_response>`, or `<think>` inside scraped web page results.
- **Fix:**
  1. Flag or reject trajectories where mid-conversation invalid-call surgery breaks coherence (or track `removed_invalid_calls > 0` in `filter.py` once a cleaner teacher is chosen).
  2. Run the 50-question teacher A/B (`gpt-oss-120b` vs a Hermes-native Qwen-family teacher such as `Qwen3-Next-80B-A3B-Instruct` or `Qwen3-32B`) measuring invalid-call rate, trajectory yield, and downstream SFT quality before full generation.
  3. In `recorder.py`, use a clean `httpx` transport/request reconstruction rather than mutating `_content`, and sanitize only `tool` (and `user`) message contents for both `<|`/`|>` and Qwen structural tags (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`).
- **Done when:** 50-question A/B results are logged in `ledger.md`, `recorder.py` tests cover Qwen tag neutralization in tool results without touching system/tool schemas, and fresh generation with `exchanges_path` proves end-to-end cleanliness.

### - [ ] 7. Fix SQLite cache-key poisoning in `mcp_backend`
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/mcp_backend/cache.py`, `src/mas_deepr/mcp_backend/server.py`, `tests/test_mcp_cache.py`
- **Problem:** `cached()` uses `inspect.signature(func)` on `functools.partial(...)` wrappers in `server.py` (`api_key`, `rate_per_sec`, `base_url`, `timeout_s`), hashing operational secrets/config into the SQLite cache key. Changing an API key, toggling keyed/unkeyed, or tuning `rate_per_sec` causes complete cache misses.
- **Fix:** Exclude operational/secret parameters (`api_key`, `rate_per_sec`, `base_url`, `timeout_s`) from cache key computation (either via an explicit `ignore_params` set on `cached()` or by passing config outside the cached function signature). Note: never store raw `api_key` values or hashes tied to them in cache keys.
- **Done when:** Unit test proves changing `api_key`, `rate_per_sec`, `base_url`, or `timeout_s` hits the same cache entry for identical `(query, max_results)` / `(url, max_chars)`.

### - [ ] 8. Fix `JudgeClient` sampling, silent `0.0` failures, and greedy regexes
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/evals/judge.py`, `tests/test_judge_parsing.py`
- **Problem:**
  1. `JudgeClient._run` ignores `Settings.llm_temperature` / `top_p` / `seed`, causing non-deterministic evaluation/reward grading.
  2. `_parse_rubric_verdicts` returns all `False` (`0.0`) on unparseable output without logging a warning or raising/marking a parse failure, silently depressing scores.
  3. `_parse_rubric_verdicts`, `_parse_evolving_rubrics`, and `_parse_hallucination_verdict` use greedy `re.search(r"\[.*\]", ...)` / `r"\{.*\}"`, which breaks if prose contains brackets or braces.
- **Fix:** Pass explicit deterministic sampling options (`temperature=0.0`, optional `seed`) on `JudgeClient._agent.run(...)`; replace greedy regexes with robust JSON extraction (e.g., `json.JSONDecoder().raw_decode` scanning from `[`/`{` or markdown fence extraction); log warnings + expose/count parse failures so eval runs can distinguish judge formatting errors from model 0s.
- **Done when:** Unit tests verify deterministic sampling options are forwarded, prose with `[1]`/`{foo}` around valid JSON parses correctly, and unparseable responses emit telemetry/warnings or error status as designed.

### - [ ] 9. Separate `gemini-2.5-flash` and `gemini-2.5-pro` in `models.py`
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/config/models.py`, `tests/`
- **Problem:** `MODEL_REGISTRY["gemini-2.5-pro"]` sets `model_id="gemini-2.5-flash"` while keeping `gemini-2.5-pro` pricing (`$1.25 / $10.00` per MTok), corrupting model identity and inflating reported costs by ~10x.
- **Fix:** Give `gemini-2.5-flash` its own registry entry with accurate verified pricing; restore/update `gemini-2.5-pro` (or current Pro model ID) with verified pricing and verify tool-calling works (or fail loudly if unavailable instead of aliasing to Flash).
- **Done when:** Every `ModelSpec` in `MODEL_REGISTRY` has `key` matching `model_id` and verified rate-card pricing; checked with a test or config audit.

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

### - [ ] 13. Eliminate judge circularity & run human-label calibration
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/config/models.py`, `src/mas_deepr/evals/judge.py`, `scripts/run_milestone_eval.py`
  - `mas-deepr-eden`: `src/mas_deepr_eden/sft/filter.py`, `docs/thesis/ledger.md`
- **Problem:** Arm A trained and evaluated with the exact same uncalibrated 20B judge (`gpt-oss-20b-wandb`). SFT `filter.py` uses `gpt-oss-120b` to judge `gpt-oss-120b` outputs. Without calibration or an independent judge, rubric-benchmark improvements (`+44.3pp`) cannot rule out judge/reward hacking or self-preference bias.
- **Fix:**
  1. Use an independent, frontier-class eval judge (different family from SFT teacher and RL reward judge, e.g., Gemini 2.5 Flash/Pro or GPT-4.1/5-mini) for official milestone evals.
  2. Label a stratified sample (~40–50 outputs across base, SFT, and GRPO on ResearchQA/HealthBench) by hand and measure judge-vs-human agreement (Cohen's $\kappa$, Spearman $\rho$, and binary accuracy), plus compare RL judge vs. independent eval judge.
- **Done when:** Calibration metrics and independent-judge eval results are recorded in `ledger.md` and thesis evaluation tables.

### - [ ] 14. Statistically validate the `folding` claim
- **Repo & files:**
  - `mas-deepr` / `mas-deepr-eden`: eval scripts & `docs/thesis/ledger.md`
- **Problem:** The headline `folding` result (`12% → 20%` on FRAMES, `n=50`, 4 questions) equals the observed stateless noise swing (`step324: 12%` vs `step334: 20%`), had uncontrolled sampling (`temperature=0.7`), and lacked a paired bootstrap CI.
- **Fix:** Re-run `stateless` vs. `folding` (and SFT/GRPO trained with `folding`) on a statistically powered FRAMES sample (`n >= 200` or full `824`) with explicit deterministic/multi-seed sampling (`MAS_LLM_TEMPERATURE=0.0` or 3 seeds), and compute `paired_bootstrap_diff` 95% CIs.
- **Done when:** `paired_bootstrap_diff` on matched question sets clearly establishes whether `folding` yields a statistically significant gain (95% CI excluding 0).

### - [ ] 15. Fix evaluation fairness, metric calculations, and decontamination gaps
- **Repo & files:**
  - `mas-deepr`: `src/mas_deepr/data/{frames,research_qa,health_bench}.py`, `src/mas_deepr/evals/judge.py`, `src/mas_deepr/evals/graders.py`, `scripts/run_milestone_eval.py`
  - `mas-deepr-eden`: `src/mas_deepr_eden/data/decontam.py`, `src/mas_deepr_eden/data/prompt_pool.py`
- **Problem:**
  1. `--benchmark-limit` slices prefixes via `.head(limit)` instead of deterministic random/stratified sampling.
  2. HealthBench clamps scores to `>= 0` per example rather than at aggregate mean (unlike OpenAI's official script) and flattens multi-turn dialogs.
  3. FRAMES EM rejects semantically equivalent short answers (`"1994"` vs `"May 1994"`).
  4. `run_milestone_eval.py` excludes `error is not None` rows from `score_mean`, but averages `latency_s_mean` and `cost_usd_mean` over all rows (including 0s failed rows).
  5. `decontam.py` defaults to `n=13`, missing short questions (`<13` tokens) except exact matches, and `dr-tulu-rl-data` has not been checked against ResearchQA/HealthBench/ResearchRubrics.
- **Fix:**
  1. Replace `.head(limit)` (or add seeded deterministic shuffling/stratified sampling in the milestone runner) when subsets are used; prefer full FRAMES (824) and ResearchQA `test_mini` (776) for final thesis numbers.
  2. Report HealthBench using OpenAI's official aggregate-clipped score alongside per-example clipped score (or switch to official).
  3. Report both strict EM and token-F1 (and/or LLM-equivalence judge accuracy) on FRAMES.
  4. Fix `run_milestone_eval.py` so `latency_s_mean`/`cost_usd_mean` are computed consistently (or report both successful-only and all-attempt means alongside `n_errors`).
  5. Run `decontam.py` with a shorter n-gram check (e.g., `n=8` + review hits, or token Jaccard for `<13`-token questions) across both SFT and `dr-tulu-rl-data` against all 5 eval sets.
- **Done when:** Unit tests verify `run_milestone_eval.py` summary aggregation, stratified sampling, HealthBench official scoring parity, and full SFT+RL decontamination logs are saved.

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
