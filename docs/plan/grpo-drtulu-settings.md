# GRPO settings vs DR-Tulu (decided 2026-12-29)

DR-Tulu source: `dr-tulu/rl/open-instruct/train_dr_tulu.sh` (open-instruct `grpo_fast.py`).
Ours: `configs/tasks/grpo/grpo-stage{1,2}-8b-think.json` (TRL 1.20 AsyncGRPO, `src/mas_deepr_eden/grpo/`).

| Setting | DR-Tulu | Ours | Note |
|---|---|---|---|
| Answers per question (group) | 8 | 8 | same |
| Questions per optimizer step | 32 (`num_unique_prompts_rollout`, `num_mini_batches 1`) | ~32 | TRL sizes a step in tokens: 2 learner GPUs x GA x ~31k-token rows. GA 32 (stage 1, 62k tokens/group in pilot s1), 40 (stage 2, 73-76k in pilot s2). Real count logged as `batch/groups_per_step`. |
| Learning rate | 5e-7, constant | 5e-7, constant | same |
| Clip | 0.2 / 0.2 | 0.2 / 0.2 | same (was 0.2 / 0.28) |
| Advantage | (r - group mean) / group std | same | TRL `compute_advantages` |
| KL penalty | beta 0.001 (kl3) | none | TRL AsyncGRPO has no reference model; 0.001 is close to none. Deviation. |
| Async | 1 step (`async_steps`) | max staleness 2 | TRL drops samples older than 2 updates; importance-sampling correction on |
| Temperature / top_p | 1.0 / 1.0 | 1.0 / 1.0 | same |
| Length | response 16,384, pack 18,500 | 32,768 tokens per row (model context) | multi-agent: each agent call is its own sequence |
| Rollouts in flight | 4 vLLM engines | up to 128 (start 64) on 2 vLLM GPUs | pilots: learner waited 56-70% at 14-37 rollouts |
| Learners | 4-8 GPUs, DeepSpeed ZeRO-3 | 2 GPUs, FSDP2, full fine-tuning, no offload | memory probe: 80.3 GiB of 95 |
| Rubric reward | evolving rubrics, buffer, max 5 active | same logic, DR-Tulu prompts | deviations in `rewards.py`: pitfall prompt for negative rubrics, one judge call per answer |
| Judge | gpt-4.1-mini | gemini-3.1-flash-lite | cost cap |

Unchanged: stage 1 = 100 steps (= ~3,200 questions, 1.6 passes over the 2,000-question pool).
Stage 2 (user decision B, 12-29): 500 steps (= ~16,000 questions, 4.4 passes over the 3,599-question pool, ~75 h), judge cap $80 (pilot s2: ~$0.01 per long-answer group, ~$0.15 per step).
