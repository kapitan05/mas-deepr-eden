# Training settings

DR-Tulu values: Tables 8 and 9 of their paper. Ours: from the config files.

## SFT

| Setting | Ours | DR-Tulu |
|---|---|---|
| Start model | Qwen3-8B | Qwen3-8B |
| Trained part | all weights | all weights |
| Epochs | 5 (we keep the better of epoch 3 and the last step) | 5 |
| Learning rate | 4e-5 | 4e-5 |
| Schedule | cosine, warmup 0.1 | cosine, warmup 0.1 |
| Weight decay | 0 | 0 |
| Precision | bf16 | bf16 |
| Max row length | 20,480 tokens, longer rows are dropped | 16,384 tokens |
| Rows per update | 512 | not given as one number |
| GPUs | 2x RTX PRO 6000 | 8x H100 |
| Memory method | DeepSpeed ZeRO-3 | |

DR-Tulu: one question = one row (one agent). Ours: one question = about 5 rows (Manager, each Browser, Synthesizer). So the number of rows can't be compared directly.

## GRPO (may change)

| Setting | Stage 1 | Stage 2 | DR-Tulu |
|---|---|---|---|
| Steps | 100 | 600 planned | 4,000 |
| Answers per question | 8 | 8 | 8 |
| Per step | 8 rows, each up to 32,768 tokens | same | 32 questions |
| Learning rate | 1e-6, constant | 1e-6, constant | 5e-7, constant |
| Temperature / top_p | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| top_k | 20 | 20 | not given |
| Max tokens per model call | 6,144 | 6,144 | 16,384 per answer |
| Tool calls | 8 per Browser, 10 per question | same | 10 |
| Clipping of the update (epsilon) | 0.2 down, 0.28 up | same | not given |
| KL penalty | no | no | 0.001 |
| Asynchronous | yes, answers at most 2 versions old | same | yes, 1 version old |
| Judge | none | gemini-3.1-flash-lite | GPT-4.1-mini |
| New rubrics written by | none | gemini-3.1-flash-lite | GPT-4.1 |
| New rubrics kept per question | none | 5 | 5 |
| GPUs | 4x RTX PRO 6000, 2 nodes | same | 16x H100 |

## GRPO reward

**Short questions** (0 to 1)
- 1.0 for an exact match or token F1 of at least 0.9.
- Otherwise half of the token F1.
- Minus the penalties.

**Long questions** (-1 to 1)
- One weighted sum over the fixed rubrics of the question and the new rubrics, as in DR-Tulu.
- A rubric can have a negative weight, for example for a wrong claim.
- A new rubric that gives all answers the same score is removed. Fixed rubrics always stay.
- A link that the agents never saw: a positive score is cut in half, and the penalty is added.
- An empty answer gets -1.

**Penalties**

| Mistake | Minus |
|---|---|
| Link that the agents never saw | 0.25 |
| No final answer line (short questions) | 0.25 |
| Tool call written as plain text | 0.20 |
| Wrong tool call | 0.15 each, at most 0.30 |

Runs that failed, and answers that the judge could not score, are left out. They don't count as 0.

## Text generation

| Setting | Teacher (SFT data) | Our 8B (benchmarks) |
|---|---|---|
| Model | Qwen3-235B-A22B-Thinking-2507, AWQ | Qwen3-8B |
| GPUs | 2, tensor parallelism | 1 |
| Context | 32,768 tokens | 32,768 tokens |
| Max tokens per model call | 8,192 | 6,144 |
| Temperature / top_p / top_k | 0.6 / 0.95 / 20 | same |
| Presence penalty | 1.0 (against endless repetition) | same |

## Software

| What | Version |
|---|---|
| vLLM | 0.34.0 |
| LLaMA-Factory | commit 885a4ca |
| Transformers (SFT) | 5.17.0 |
| PyTorch (SFT) | 2.15.0 |
| DeepSpeed | 0.20.0 |
| TRL (GRPO) | 1.20.0 |
| AstaBench (SQAv2 score) | 0.3.1 |

Source: `sft/configs/`, `configs/profiles/`, `configs/tasks/8b/`, `jobs/sft/train_lib.sh`; branch `night/grpo-runner`: `configs/tasks/grpo/`, `src/mas_deepr_eden/grpo/`.
