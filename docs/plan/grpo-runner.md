# GRPO runner (Milestone 3.4): TRL AsyncGRPO + mas-deepr multi-agent rollouts

Branch `night/grpo-runner` (on top of PR #13 `agy/fix-grpo-audit`). Built 2026-12-28.

## What it is

One GRPO rollout = one full mas-deepr run (Manager, Browsers, Synthesizer) on
the policy served by vLLM. Every sampled token of every role is trained with the
rollout's group-normalized advantage (TRL: one global token-mean loss).

| Piece | File | Role |
|---|---|---|
| Settings + pure logic | `src/mas_deepr_eden/grpo/runner_core.py` | `GRPO_*` env -> `RunnerConfig` (unknown keys refused); PromptItem <-> TRL rows; rollout verdict (error / cut turn -> masked, reward None); `MasReward` (Stage 1 verifiable, Stage 2 rubric judge); strict `AsyncGRPOConfig` kwargs |
| Trainer | `src/mas_deepr_eden/grpo/trl_train.py` | `MasRolloutLoop` (TRL rollout process) drives PR #13's `MasRolloutAdapter` through TRL's `generate_one_turn`; STOP file -> save + exit 75; bf16 eval snapshots (final + every `eval_every`) |
| Board task | `jobs/grpo/train_grpo.sh` | W4 (2 nodes) or W2 (1 node); install, vLLM, MCP + watchdog, resume/mirror (PR #13 `grpo_lib.sh`), DONE + eval export |
| Tasks | `configs/tasks/grpo/*.json` | `grpo-smoke-8b-think` (W4), `grpo-smoke-8b-think-w2` (W2, LoRA), `grpo-stage1-8b-think` (W4, from SFT `FINAL_MODEL`) |

### Layouts

| Shape | Policy (vLLM) | Learner | Memory mode | Weight sync |
|---|---|---|---|---|
| W4 | node A, DP=2 | node B, 2 processes | `fsdp2` (default) / `fsdp2_offload` / `bnb8bit` | NCCL, full weights |
| W2 | GPU 0, DP=1 | GPU 1, 1 process | `lora` (default; r64, bf16 base) | NCCL, merged weights |

W4 roles are chosen at start: the node holding the newer local checkpoint trains
(an 8B checkpoint with optimizer state is ~80 GB; never moved when not needed).

### Rules carried from SFT/eval

- Sampling = the model profile (Qwen3 thinking: T 0.6, top_p 0.95, top_k 20,
  per-turn cap 6,144). No `presence_penalty` (TRL's log-probs would not carry it).
  top_k/top_p need vLLM `--return-sampling-mask` (checked at start).
- A rollout with an error or any turn cut at the cap is not trained on
  (all its tokens masked, reward None). `GRPO_CUT_POLICY=zero` instead gives
  reward 0 and keeps the tokens.
- Health stop: if more than half of the last 64 rollouts erred or were cut,
  the run stops (better than training on garbage).

### Exit codes / resume

0 = `max_steps` reached (`runs/grpo/<run>/DONE`, eval snapshot `evals/step-N`).
75 = job ending (USR1) or peer stop: saved, next worker resumes from the newest
checkpoint (`trainer_state.json` + `rollout_state.json`; TRL restores the prompt
position and re-syncs weights to vLLM). Other = failure (retried, then parked).

## Verification (no GPU yet)

| Check | Where | Result |
|---|---|---|
| Unit tests | `tests/grpo/test_runner_core.py` (15) + PR #13 tests | 57 pass (Mac), 135 incl. queue (Linux) |
| Wrapper end to end with stubs | `tests/jobs/grpo_train_harness.sh`, Eden login node | 62 checks pass: fresh run, DONE skip, USR1 stop + resume with swapped nodes, home restore after both nodes wiped, learner failure, missing vLLM flag, run lock, fsdp2_offload, missing pool, model file (SFT `FINAL_MODEL`), not-ready model -> 75, W2 run / vLLM death / stop+resume / one GPU, periodic eval export |
| Real TRL 1.20 / vLLM 0.34 install, CPU node | `tests/jobs/grpo_trl_cpu_check.py` (stud-1) | config accepted by TRL's validation; reward + loop pickle; masked rollout -> no rows in TRL's own `_chain_to_sequences`; pool rows survive Arrow; Qwen3 stop ids; adapter builds; vLLM flags in source; bf16 export reloads, LoRA merge == PEFT merge |

Not verified (needs a GPU slot = the smoke tasks): vLLM DP + NCCL weight sync
with the real multi-agent load, FSDP2 8B memory on 2x96 GB, step time.

## RL prompt pools (built 2026-12-28, `runs/data/rl/`)

Stage 1: 2,000 = 2WikiMultiHop 1,440 + HotpotQA 560. All 3-4-hop MuSiQue and
all BioASQ questions were already used by the SFT pools, so none are left.
Stage 2: 3,600 = half Stage-1-type short-form, half DR-Tulu long-form
(OpenScholar 849, ScholarQA 951). Decontaminated against FRAMES, ResearchQA,
HealthBench, SimpleQA, BrowseComp, ResearchRubrics (no hits).

## Open decisions

1. Production layout: W4 full fine-tune (needs both GPU nodes at once; rare) or
   W2 LoRA (runs in any 2-GPU slot). Smoke both, compare step time.
2. Stage 2 judge: W4 has no free GPU for a local gpt-oss-120b; options are an
   API judge or W4 with policy DP=1 + judge on the other policy GPU.
3. Stage 1 pool mix (no MuSiQue/BioASQ left); allow 2-hop MuSiQue?
4. `code_rev`: tasks point at `night/grpo-runner` until PR #13 + this branch merge.
