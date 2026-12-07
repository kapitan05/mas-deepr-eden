# Thesis system check: what was fixed, how, why, what's next

Start here. Details and exact commands for every claim are in
[`ledger.md`](ledger.md) (one row per claim: evidence, result, verdict).
Rule: a fix counts only when a before/after measurement shows it, and a test
that fails on the old code passes on the new code.

## Status at a glance (2026-12-03)

| Area | State |
|---|---|
| GRPO plumbing (2 nodes, TRL async, weight sync) | proven earlier (jobs 2050448, 2051813) |
| SFT data assembly / filter | fixed + proven on ctx-test records; fresh-run proof pending |
| LLaMA-Factory render + loss mask | proven correct |
| Semantic Scholar 429s | root cause found + fixed in mas-deepr; live proof pending |
| Tool cache / telemetry | fixed in mas-deepr |
| Sampling reproducibility | fixed in mas-deepr (opt-in settings) |
| Contamination | checked: no real overlap |
| Real multi-agent GRPO | design done, code not written |

## Fixes

### 1. SFT records lost their tool list (mas-deepr-eden `sft/assemble.py`)
- **What:** 51 of 57 Browser records had `tools=[]`.
- **Why it happened:** mas-deepr's tool-call guard sends the last request of a
  Browser run *without* tools (budget used up). Assembly copied tools from
  that last request only.
- **Why it matters:** the student would train on Browser conversations with no
  tool definitions in the system prompt, unlike inference.
- **Fix:** `conversation_tools()` takes the union of tools over the whole
  conversation (fallback: same role's tools in the same question).
- **Proof:** empty tool lists 51 -> 0 (`jobs/verify/replay_records.py`);
  test `test_guard_final_turn_keeps_tools_and_drops_injected_message`.

### 2. Guard's "no tool calls left" turn made records untrainable (`assemble.py`)
- **What:** the guard appends a user message after the last tool result.
  LLaMA-Factory needs strict human/observation -> assistant alternation, so
  48/57 Browser records were rejected at export.
- **Fix:** `strip_forced_final()` removes that injected message; the record is
  flagged `metadata.forced_final`. Design choice: the student learns "read
  results, then answer", not "wait to be told to stop".
- **Proof:** exportable Browser rows 6/57 -> 57/57.

### 3. Invented tool calls in training data (`assemble.py`, `filter.py`)
- **What:** 31% of teacher Browser calls named tools that were never offered
  (`web_search` 112, `find_in_page`, `find_text`, `search`, a leaked
  `find<|end|>...`). MAF answered each with "Requested function not found".
- **Why:** not our prompt (b81fc5a prompt says "only call tools you have been
  given"). The names are gpt-oss's own built-in browser tool (search/open/find):
  a teacher habit.
- **Fix:** `drop_invalid_tool_calls()` removes such calls and their error
  results (an assistant turn left with no calls is dropped). Filter now rejects
  any remaining `unoffered_tool_call` / `tool_error_result`.
- **Proof:** calls to non-offered tools 402 -> 0; structurally clean Browser
  records 1 -> 45 of 57.

### 4. Token-length filter never fired (`filter.py`)
- **What:** `hf_token_counter` returned 2 for every record (transformers 5
  returns a 2-key `BatchEncoding`).
- **Fix:** `return_dict=False`. **Proof:** unit test with the real tokenizer.

### 5. Semantic Scholar rate limits: 24-29% of calls failed (mas-deepr)
- **Why:** the limiter was `AsyncLimiter(rate*10, 10 s)`: a bucket of 9, so
  after any pause ~9 calls left at once, while a keyed S2 account allows
  1 req/s. And a 429 was never retried; the model read it as "no results".
- **Fix:** burst-free limiter (capacity 1, one call per 1/rate s); retry
  429/5xx up to 6 times honouring `Retry-After`, else jittered backoff.
- **Proof:** unit tests; live replay of logged queries with the key: pending.

### 6. Failed page fetches cached forever (mas-deepr)
- **Fix:** `[fetch_failed: ...]` results are not cached and are counted as
  tool errors in telemetry (they were invisible before).

### 7. Uncontrolled sampling (mas-deepr)
- **What:** no temperature/top_p/seed on any call; runs silently used Qwen's
  `generation_config.json` (temperature 0.7, top_p 0.8, top_k 20).
- **Fix:** `MAS_LLM_TEMPERATURE`, `MAS_LLM_TOP_P`, `MAS_LLM_SEED` settings sent on every
  agent call when set. Default behaviour unchanged. Never set a seed for GRPO
  groups (identical rollouts).

### 8. Paper search returned errors most of the time (mas-deepr PR #44)
- **What:** S2 rate-limits our keyed traffic (12/40 OK even at 1 query / 3 s).
- **Fix:** `semantic_scholar_search` tries S2 twice, then OpenAlex (free, no
  key, same output: title, URL, abstract).
- **Proof:** live, 20 logged queries: 0 failed (was ~70%); in pipeline 0 errors.

### 9. Budget-exhausted final turn forked GRPO sequences (PR #44 + `assemble.py`)
- **What:** the guard removed tools on the Browser's last call; that changes
  the system prompt, so GRPO re-sent the whole Browser context as a new
  training row (most Browser runs end this way), and SFT records had an extra
  user turn the student never sees in that position.
- **Fix:** per-model `final_turn_keeps_tools` (on for the GRPO student): tools
  kept, nudge appended to the last tool result; a leaked call or endpoint
  error retries the old way. Off by default because gpt-oss (teacher)
  ignores `tool_choice="none"`. SFT assembly folds old-style nudges into the
  last tool result, so training data = student runtime.
- **Proof:** test with real MAF + guard + bridge: 2 rows / 164 re-sent tokens
  -> 1 row / 0. Live teacher path: 6/6 questions clean.

### 10. `run_python` unsandboxed and named in prompts when not offered
- **Fix:** off in SFT generation (as in GRPO; Eden can't sandbox: no bwrap,
  user namespaces blocked); prompt hint dropped when the tool isn't offered.
- **Proof:** live: no tool, no mention in the Synthesizer prompt.

## Checked, no fix needed
- **LLaMA-Factory** (its own code, commit 885a4ca): rendered text == Qwen chat
  template; only assistant turns trained; tool results never trained.
- **Context:** Browser requests p50 4.3k, p90 10.6k, max 21k tokens. 32k is
  enough; 6k would cut 37% of Browser calls, 8k 23%. GRPO tests used 8192:
  raise for real rollouts.
- **Contamination:** all 6 n-gram hits are one generic shared phrase; the FRAMES
  duplicate is in SearchArena, which mas-deepr's loader drops.
- **agent-framework 1.20 vs 1.11:** unit tests pass on both (live: pending).

## Next steps (in order)
1. Land mas-deepr fixes on a branch, pin `uv.lock` to it.
2. Live S2 replay with the key: failure rate before (24-29%) vs after (target <2%).
3. Small fresh generation (20 prompts, 2 GPUs, ~1 h) with raw exchanges saved:
   proves fixes 1-3 end to end on new data and the S2 fix in a real run.
4. Decide teacher: gpt-oss + cleaning (now works) vs a Hermes-native teacher;
   A/B on 50 questions (invalid-call rate, yield).
5. Full regeneration (parked fix: concurrency, 1 sample/prompt, chained jobs).
6. SFT on clean data; serve through vLLM hermes parser; run 20 questions through
   mas-deepr (valid-call rate, no leaks).
7. Baselines: base Qwen3-4B and teacher on FRAMES + ResearchQA subsets, 3 seeds.
8. Real multi-agent GRPO with TRL custom `loop_cls` (design in ledger G1);
   gates: on-policy check, cached tools, real judge, LoRA 8B, resume.
9. Judge calibration (~40 hand labels) and reward-weight vs eval-weight check.

## Observability (where to look)

| What | Where |
|---|---|
| Live charts per job (generation progress, GRPO reward / step time / weight sync / staleness, TRL tool metrics) | W&B project `mas-deepr-eden` (runs named `gen-<job>`, `grpo-<job>`) |
| End-of-run summary per job: per-role LLM tokens/latency, **per-request context size**, per-tool calls/errors by kind/latency, judge calls, filter stats, rollout stats | same project, runs `*-summary` / `gen-<job>` (tables `llm_table`, `requests_table`, `tools_table`, `judge_table`); local copy `RUN_DIR/summary.json` |
| Full traces of sampled questions: question -> agent (manager/browser/synthesizer) -> each LLM call (prompt, reply, tokens) -> each tool call (args, result, latency) | Weave project `mas-deepr-eden-traces` (sample: generation 5%, proof run 100%, GRPO 2%; env `OBS_TRACE_SAMPLE`) |
| Complete raw record (source of truth, used for proofs and SFT data) | JSONL on Eden: `runs/gen/<run>/telemetry/*.jsonl`, `exchanges.jsonl`; `runs/grpo/<job>/{telemetry,tool_calls,requests,rollouts}.jsonl` |

Code split (core system vs training):
- **mas-deepr** (PR #41, `telemetry/tracing.py`, extra `obs`): Weave tracing
  built into the pipeline: `@traced` on `run_pipeline` (sampled root),
  `_run_agent`, `MCPToolClient.call`; `init_tracing(project)` turns it on.
  Works for any mas-deepr run (evals, debugging), not only Eden.
- **mas-deepr-eden** `src/mas_deepr_eden/obs/`: `live.py` (job charts, on
  mas-deepr's `WandbSink`), `summarize.py` (reads Eden run dirs: exchanges,
  GRPO `requests.jsonl`, rollouts, filter stats -> summary). The GRPO token
  bridge writes `requests.jsonl`.

Off automatically without `WANDB_API_KEY`;
any W&B failure is logged and ignored, never stops a job. Summarize any run:
`python -m mas_deepr_eden.obs.summarize RUN_DIR --wandb-project mas-deepr-eden`.
