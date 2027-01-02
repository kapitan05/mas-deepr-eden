# Figures and tables

- **HF** = our private Hugging Face repo.
- **local** = file in `runs/thesis/` in the zip.

## Main text

### Chapter 4. Diagram: three agents

![agents](diagrams/agents.png)

**Ready.**

### Chapter 4. Table: tools of the Browser

| Tool | Source | Returns | Same type in DR-Tulu |
|---|---|---|---|
| `wikipedia_search` | Wikipedia API | titles, links, short excerpts | - |
| `semantic_scholar_search` | Semantic Scholar, OpenAlex when it fails | passages from papers (OpenAlex: abstracts) | paper search |
| `pubmed_search` | PubMed API | abstracts | - |
| `fetch_page` | any link, opened with Crawl4AI | page text, at most 5,000 characters | web browse |
| not used | - | - | Google search |

**Ready.** Raw data: [code of the tools](https://github.com/kapitan05/mas-deepr/tree/5752f7067ef455ced140ae929ed66b1fbf2f4704/src/mas_deepr/mcp_backend).

### Chapter 5. Diagram: full pipeline

![pipeline](diagrams/pipeline.png)

**Ready.**

### Chapter 5. Plot: filter result by source

![data_filter_by_source](../figures/qwen3-8b-think/data_filter_by_source.png)

**Ready.** Raw data: [every question (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/gen/v3-think/every-question.csv), [every question (local)](../../../runs/thesis/cache/gen/v3-think/every-question.csv), [counts (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/gen/v3-think/report/filter_report.json), [counts (local)](../../../runs/thesis/cache/gen/v3-think/report/filter_report.json).

### Chapter 5. Table: SFT data before and after the filter

| | before | after | stays |
|---|---|---|---|
| questions | 8,558 | 6,881 | 80% |
| Manager rows | 8,554 | 6,833 | 80% |
| Browser rows | 24,169 | 16,463 | 68% |
| Synthesizer rows (final answers) | 8,547 | 4,345 | 51% |
| all rows | 41,270 | 27,641 | 67% |

**Ready.** Raw data: [counts (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/gen/v3-think/filtered.stats.json), [counts (local)](../../../runs/thesis/cache/gen/v3-think/filtered.stats.json), [teacher runs (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/gen/v3-think), [extra long questions (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/gen/v3-think-restlong), [final training set (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/data/sft-8b-think).

### Chapter 5. Plot: SFT training and validation loss

![train_loss](../figures/qwen3-8b-think/train_loss.png)

**Ready.** Raw data: [live curves (W&B)](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/sft-qwen3-8b-think-68082623-967a17), [log (local)](../../../runs/thesis/cache/sft/qwen3-8b-think/trainer_log.jsonl).

### Chapter 5. Diagram: GRPO on two nodes

![grpo-nodes](diagrams/grpo-nodes.png)

**Ready.**

### Chapter 5. Plot: GRPO reward by step

![grpo_reward](../figures/qwen3-8b-think/grpo_reward.png)

**Ready.**

### Chapter 6. Table: the five benchmarks

| Benchmark | Questions | Type | Score | DR-Tulu answers published? |
|---|---|---|---|---|
| FRAMES | 824 | short, multi-hop | correct answers | no |
| SimpleQA | 1,000 | short, one fact | correct answers | yes |
| ResearchQA | 776 | long, science | how well the rubric is covered | yes |
| HealthBench | 1,000 | long, health | rubric points | yes |
| SQAv2 (AstaBench) | 100 | long, papers | average of 4: content, precision, citation precision, citation recall | yes |

**Ready.** Raw data: [FRAMES](https://huggingface.co/datasets/google/frames-benchmark), [SimpleQA](https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv), [ResearchQA](https://huggingface.co/datasets/rl-research/researchqa_official_subset_ids), [HealthBench](https://huggingface.co/datasets/openai/healthbench), [SQAv2 (restricted)](https://huggingface.co/datasets/allenai/asta-bench).

### Chapter 6. Table: benchmark judge (gpt-oss-120b) against DR-Tulu's judges

| model | bench | n | our mean | published mean | diff | MAE | Pearson r | Spearman rho | agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DR-Tulu-8B (published answers) | ResearchQA | 776 | 74.4 | 75.6 | -1.1 | 9.1 | 0.738 | 0.690 | 66.9% |
| DR-Tulu-8B (published answers) | HealthBench | 1000 | 43.8 | 54.0 | -10.2 | 16.1 | 0.812 | 0.745 | 46.3% |
| DR-Tulu-8B (published answers) | SimpleQA | 1000 | 69.9 | 70.9 | -1.0 | 2.2 | 0.948 | 0.948 | 97.8% (kappa=0.947) |

**Ready.** Raw data: [table "Raw scores" at the end of this page](#raw-scores), [their grades, SimpleQA](https://huggingface.co/rl-research/DR-Tulu-8B-results/blob/main/25505-simpleqa-final_run-reader-max-tool-calls-10-s2_eval_results.json), [their grades, ResearchQA](https://huggingface.co/rl-research/DR-Tulu-8B-results/blob/main/25505-researchqa-final_run-reader-max-tool-calls-10-s2_eval_results.json), [their grades, HealthBench](https://huggingface.co/rl-research/DR-Tulu-8B-results/blob/main/15008-healthbench-final_run-reader-max-tool-calls-10-s2_eval_results.json).

### Chapter 7. Table: main results

| model | FRAMES (824) - accuracy | ResearchQA (776) - rubric coverage | HealthBench (1,000) - score | SimpleQA (1,000) - correct | SQAv2 (100) - AstaBench score |
| --- | --- | --- | --- | --- | --- |
| Base Qwen3-8B | 26.0 | 59.3 | 23.0 | 26.3 | 61.5 |
| SFT Qwen3-8B, epoch 1 | 30.3 | 58.1 | 24.5 | 35.3 | 55.3 |
| SFT Qwen3-8B | 31.2 | 57.1 | 26.6 | 38.5 | 55.3 |
| + GRPO (final) | pending | pending | pending | pending | pending |
| DR-Tulu-8B (published answers) | n/a | 74.4 | 43.8 | 69.9 | 84.8 |
| Teacher Qwen3-235B | 49.9 | 61.2 | 33.0 | 55.4 | 53.3 |

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Chapter 7. Plot: growth from base to SFT to RL, next to DR-Tulu

![final_growth](../figures/qwen3-8b-think/final_growth.png)

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores), [DR-Tulu paper, Tables 1 and 2](https://arxiv.org/abs/2511.19399).

### Chapter 7. Table: gain over the base model

| model | bench | n | model | base | diff | 95% interval of diff (points) | wins: only model / only base (short); better / worse by 0.05 (long) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SFT Qwen3-8B, epoch 1 | FRAMES | 824 | 30.3 | 26.0 | +4.4 | +0.9 to +7.8 | 118 / 82 |
| SFT Qwen3-8B, epoch 1 | ResearchQA | 776 | 58.1 | 59.3 | -1.2 | -2.6 to +0.2 | 279 / 295 |
| SFT Qwen3-8B, epoch 1 | HealthBench | 1000 | 24.5 | 23.0 | +1.6 | -0.3 to +3.4 | 381 / 339 |
| SFT Qwen3-8B, epoch 1 | SimpleQA | 1000 | 35.3 | 26.3 | +9.0 | +5.8 to +12.3 | 179 / 89 |
| SFT Qwen3-8B, epoch 1 | SQAv2 | 100 | 55.3 | 61.5 | -6.3 | -9.6 to -3.2 | 23 / 49 |
| SFT Qwen3-8B | FRAMES | 824 | 31.2 | 26.0 | +5.2 | +1.8 to +8.5 | 121 / 78 |
| SFT Qwen3-8B | ResearchQA | 776 | 57.1 | 59.3 | -2.1 | -3.7 to -0.7 | 281 / 330 |
| SFT Qwen3-8B | HealthBench | 1000 | 26.6 | 23.0 | +3.6 | +1.9 to +5.2 | 417 / 311 |
| SFT Qwen3-8B | SimpleQA | 1000 | 38.5 | 26.3 | +12.2 | +8.8 to +15.6 | 207 / 85 |
| SFT Qwen3-8B | SQAv2 | 100 | 55.3 | 61.5 | -6.2 | -9.2 to -3.3 | 25 / 50 |
| DR-Tulu-8B (published answers) | ResearchQA | 776 | 74.4 | 59.3 | +15.2 | +13.9 to +16.5 | 540 / 92 |
| DR-Tulu-8B (published answers) | HealthBench | 1000 | 43.8 | 23.0 | +20.9 | +18.9 to +22.8 | 679 / 130 |
| DR-Tulu-8B (published answers) | SimpleQA | 1000 | 69.9 | 26.3 | +43.6 | +39.8 to +47.2 | 493 / 57 |
| DR-Tulu-8B (published answers) | SQAv2 | 100 | 84.8 | 61.5 | +23.3 | +20.9 to +25.6 | 95 / 0 |
| Teacher Qwen3-235B | FRAMES | 824 | 49.9 | 26.0 | +23.9 | +20.3 to +27.4 | 238 / 41 |
| Teacher Qwen3-235B | ResearchQA | 776 | 61.2 | 59.3 | +2.0 | +0.4 to +3.5 | 335 / 247 |
| Teacher Qwen3-235B | HealthBench | 1000 | 33.0 | 23.0 | +10.0 | +8.3 to +11.8 | 532 / 220 |
| Teacher Qwen3-235B | SimpleQA | 1000 | 55.4 | 26.3 | +29.1 | +25.8 to +32.6 | 336 / 45 |
| Teacher Qwen3-235B | SQAv2 | 100 | 53.3 | 61.5 | -8.2 | -11.0 to -5.4 | 17 / 59 |

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Chapter 7. Table: tool calls, tokens and answer length

| benchmark | model | tool calls | model calls | tokens written | tokens read | answer, characters | citations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FRAMES | Base Qwen3-8B | 3.3 | 5.3 | 4,498 | 11,671 | 491 | - |
| FRAMES | SFT Qwen3-8B, epoch 1 | 4.8 | 4.7 | 8,331 | 19,731 | 971 | - |
| FRAMES | SFT Qwen3-8B | 4.9 | 4.6 | 10,090 | 22,271 | 953 | - |
| FRAMES | Teacher Qwen3-235B | 4.6 | 4.5 | 8,728 | 19,925 | 903 | - |
| ResearchQA | Base Qwen3-8B | 3.2 | 5.9 | 6,790 | 18,286 | 5,584 | - |
| ResearchQA | SFT Qwen3-8B, epoch 1 | 4.1 | 5.4 | 9,018 | 20,978 | 5,874 | - |
| ResearchQA | SFT Qwen3-8B | 4.2 | 5.2 | 9,921 | 21,750 | 6,260 | - |
| ResearchQA | DR-Tulu-8B (published answers) | 3.3 | - | - | - | 15,086 | - |
| ResearchQA | Teacher Qwen3-235B | 3.9 | 5.2 | 10,111 | 20,645 | 5,826 | - |
| HealthBench | Base Qwen3-8B | 3.8 | 5.9 | 6,263 | 18,972 | 4,605 | - |
| HealthBench | SFT Qwen3-8B, epoch 1 | 5.5 | 5.2 | 9,170 | 25,339 | 5,278 | - |
| HealthBench | SFT Qwen3-8B | 5.8 | 5.2 | 10,508 | 27,839 | 5,660 | - |
| HealthBench | DR-Tulu-8B (published answers) | 3.7 | - | - | - | 12,956 | - |
| HealthBench | Teacher Qwen3-235B | 5.1 | 5.1 | 10,386 | 25,616 | 5,371 | - |
| SimpleQA | Base Qwen3-8B | 2.4 | 5.3 | 3,879 | 9,935 | 484 | - |
| SimpleQA | SFT Qwen3-8B, epoch 1 | 3.8 | 4.2 | 6,315 | 16,438 | 922 | - |
| SimpleQA | SFT Qwen3-8B | 4.2 | 4.2 | 7,058 | 18,859 | 970 | - |
| SimpleQA | DR-Tulu-8B (published answers) | 5.0 | - | - | - | 51 | - |
| SimpleQA | Teacher Qwen3-235B | 3.7 | 4.2 | 6,813 | 17,637 | 864 | - |
| SQAv2 | Base Qwen3-8B | 3.6 | 6.0 | 7,348 | 19,417 | 6,884 | 11.3 |
| SQAv2 | SFT Qwen3-8B, epoch 1 | 4.0 | 5.6 | 9,485 | 21,035 | 6,719 | 9.3 |
| SQAv2 | SFT Qwen3-8B | 4.3 | 5.5 | 10,892 | 23,061 | 7,430 | 9.8 |
| SQAv2 | DR-Tulu-8B (published answers) | 3.3 | - | - | - | 17,905 | 49.9 |
| SQAv2 | Teacher Qwen3-235B | 4.1 | 5.3 | 11,049 | 22,194 | 7,261 | 8.4 |

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

## Appendix

### Plot: short answers in detail

![final_short_outcomes](../figures/qwen3-8b-think/final_short_outcomes.png)

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Plot: long answers in detail

![final_long_details](../figures/qwen3-8b-think/final_long_details.png)

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Plot: which tools are used per benchmark

![final_tool_mix](../figures/qwen3-8b-think/final_tool_mix.png)

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Table: 95% intervals

| model | FRAMES (824) | ResearchQA (776) | HealthBench (1,000) | SimpleQA (1,000) | SQAv2 (100) |
| --- | --- | --- | --- | --- | --- |
| Base Qwen3-8B | 22.9 to 29.1 | 57.8 to 60.7 | 20.6 to 25.2 | 23.7 to 29.2 | 59.3 to 63.7 |
| SFT Qwen3-8B, epoch 1 | 27.2 to 33.6 | 56.5 to 59.7 | 22.2 to 26.9 | 32.4 to 38.2 | 52.8 to 57.7 |
| SFT Qwen3-8B | 28.0 to 34.3 | 55.5 to 58.8 | 24.2 to 28.9 | 35.5 to 41.5 | 53.3 to 57.3 |
| DR-Tulu-8B (published answers) | n/a | 73.2 to 75.6 | 41.5 to 46.1 | 67.0 to 72.7 | 83.7 to 85.9 |
| Teacher Qwen3-235B | 46.4 to 53.0 | 59.5 to 62.8 | 30.7 to 35.2 | 52.4 to 58.6 | 51.4 to 55.3 |

**Ready, except GRPO: no results yet.** Raw data: [table "Raw scores" at the end of this page](#raw-scores).

### Table: SFT data by source

| source | answer | questions | kept | stays | tool calls | words written | words from tools |
|---|---|---|---|---|---|---|---|
| 2WikiMultihopQA | short | 1,567 | 1,247 | 80% | 2.8 | 2,460 | 719 |
| BioASQ | short | 880 | 710 | 81% | 2.9 | 3,456 | 2,107 |
| OpenScholar | long | 4,874 | 4,039 | 83% | 4.2 | 6,566 | 3,547 |
| PopQA, TyDi QA | short | 504 | 424 | 84% | 2.7 | 2,971 | 1,031 |
| MuSiQue | short | 733 | 461 | 63% | 3.9 | 4,541 | 1,186 |

**Ready.** Raw data: [every question (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/gen/v3-think/every-question.csv), [every question (local)](../../../runs/thesis/cache/gen/v3-think/every-question.csv).

### Plot: why rows were dropped

![data_record_rejects](../figures/qwen3-8b-think/data_record_rejects.png)

**Ready.** Raw data: [counts (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/gen/v3-think/report/filter_report.json), [counts (local)](../../../runs/thesis/cache/gen/v3-think/report/filter_report.json).

### Plot: row length by agent

![data_tokens_by_role](../figures/qwen3-8b-think/data_tokens_by_role.png)

**Ready.** Raw data: [training set numbers (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/blob/main/data/sft-8b-think/dataset_stats.json), [training set numbers (local)](../../../runs/thesis/cache/data/sft-8b-think/dataset_stats.json).

### Plot: small tests during SFT

![eval_by_checkpoint](../figures/qwen3-8b-think/eval_by_checkpoint.png)

**Ready.** Raw data: [scores (W&B)](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/sft-qwen3-8b-think-68082623-967a17-eval), [scores of every question (local)](../../../runs/thesis/cache/sft/qwen3-8b-think/evals).

### Plot: GRPO, score on fixed and new rubrics

![grpo_rubrics](../figures/qwen3-8b-think/grpo_rubrics.png)

**Ready.**

### Plot: GRPO, questions without signal, lost answers

![grpo_health](../figures/qwen3-8b-think/grpo_health.png)

**Ready.**

### Plot: GRPO, small tests during training

![grpo_eval](../figures/qwen3-8b-think/examples/grpo_eval.png)

**Pending until GRPO. The plot is an example with made-up numbers.**

### Table: SFT settings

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

**Ready.** Raw data: [all settings](settings.md).

### Table: GRPO settings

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

**May change until GRPO starts.** Raw data: [all settings](settings.md).

### Table: how we chose the GRPO judge (Gemini)

| Judge | Same "met / not met" | Correlation per rubric (Spearman) | Correlation per answer (Pearson) | Mean score | Cost |
|---|---|---|---|---|---|
| gemini-2.5-flash-lite | 83.4% | 0.83 | 0.83 | 0.73 | $0.018 |
| **gemini-3.1-flash-lite** | **90.3%** | 0.79 | 0.86 | 0.78 | $0.045 |
| gemini-3.5-flash-lite | 87.5% | 0.80 | 0.86 | 0.75 | $0.058 |
| GPT-4.1-mini | | | | 0.77 | |

**Ready.** Raw data: [description](judge-test.md), [our test (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/judge-test), [their grades, ResearchQA](https://huggingface.co/rl-research/DR-Tulu-8B-results/blob/main/25505-researchqa-final_run-reader-max-tool-calls-10-s2_eval_results.json).

### Text: prompts of the three agents

**Ready.** Raw data: [prompts](prompts.md).

### Text: example runs

**Not chosen yet.** Raw data: [sample of teacher runs (local)](../../../runs/thesis/traces.html), [all teacher runs (HF)](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/gen/v3-think).

## Raw scores

|  | FRAMES | SimpleQA | ResearchQA | HealthBench | SQAv2 | W&B |
|---|---|---|---|---|---|---|
| Base Qwen3-8B | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/base-qwen3-8b-think/frames), [local](../../../runs/thesis/cache/eval_final/base-qwen3-8b-think/frames/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/base-qwen3-8b-think/simpleqa), [local](../../../runs/thesis/cache/eval_final/base-qwen3-8b-think/simpleqa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/base-qwen3-8b-think/research_qa), [local](../../../runs/thesis/cache/eval_final/base-qwen3-8b-think/research_qa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/base-qwen3-8b-think/healthbench), [local](../../../runs/thesis/cache/eval_final/base-qwen3-8b-think/healthbench/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/base-qwen3-8b-think/sqav2), [local](../../../runs/thesis/cache/eval_final/base-qwen3-8b-think/sqav2/per_question.jsonl) | [run](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/eval-final-base-qwen3-8b-think) |
| + SFT, epoch 1 | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think-e1/frames), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think-e1/frames/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think-e1/simpleqa), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think-e1/simpleqa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think-e1/research_qa), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think-e1/research_qa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think-e1/healthbench), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think-e1/healthbench/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think-e1/sqav2), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think-e1/sqav2/per_question.jsonl) | [run](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/eval-final-sft-qwen3-8b-think-e1) |
| + SFT | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think/frames), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think/frames/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think/simpleqa), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think/simpleqa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think/research_qa), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think/research_qa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think/healthbench), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think/healthbench/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/sft-qwen3-8b-think/sqav2), [local](../../../runs/thesis/cache/eval_final/sft-qwen3-8b-think/sqav2/per_question.jsonl) | [run](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/eval-final-sft-qwen3-8b-think) |
| Teacher Qwen3-235B | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/teacher-qwen3-235b-think/frames), [local](../../../runs/thesis/cache/eval_final/teacher-qwen3-235b-think/frames/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/teacher-qwen3-235b-think/simpleqa), [local](../../../runs/thesis/cache/eval_final/teacher-qwen3-235b-think/simpleqa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/teacher-qwen3-235b-think/research_qa), [local](../../../runs/thesis/cache/eval_final/teacher-qwen3-235b-think/research_qa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/teacher-qwen3-235b-think/healthbench), [local](../../../runs/thesis/cache/eval_final/teacher-qwen3-235b-think/healthbench/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/teacher-qwen3-235b-think/sqav2), [local](../../../runs/thesis/cache/eval_final/teacher-qwen3-235b-think/sqav2/per_question.jsonl) | [run](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/eval-final-teacher-qwen3-235b-think) |
| DR-Tulu-8B, our judge | not published | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/dr-tulu-8b-published/simpleqa), [local](../../../runs/thesis/cache/eval_final/dr-tulu-8b-published/simpleqa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/dr-tulu-8b-published/research_qa), [local](../../../runs/thesis/cache/eval_final/dr-tulu-8b-published/research_qa/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/dr-tulu-8b-published/healthbench), [local](../../../runs/thesis/cache/eval_final/dr-tulu-8b-published/healthbench/per_question.jsonl) | [HF](https://huggingface.co/datasets/mas-deepr/mas-deepr-eden-runs/tree/main/eval_final/dr-tulu-8b-published/sqav2), [local](../../../runs/thesis/cache/eval_final/dr-tulu-8b-published/sqav2/per_question.jsonl) | [run](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden/runs/eval-final-dr-tulu-8b-published) |
