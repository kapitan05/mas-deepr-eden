# Facts for the thesis text

For Oleksii, from Maksim. State: 2 Jan 2027 (SFT done, GRPO stage 1 done, stage 2 running).

- No mark = final. **(pending)** = no result yet. **(may change)** = planned, not run yet.
- Please don't write numbers that are not here or in the generated tables.
- Order follows the thesis chapters.

## 1. Main idea

- Question: can a small model do deep research better when the work is split between several agents?
- We fine-tune one 8B model for all agents: base -> SFT -> GRPO.
- Main result: how much each step improves our system. All models get the same questions, tools and judge.
- DR-Tulu-8B (one agent) is our reference. We don't aim at a direct comparison, because the judge, the tools and the agent design are different. We compare how fast the scores grow, see section 9.

## 2. System design (Chapter 4)

- Three agents, one shared model. Only the prompt and the tools differ.
  - **Manager**: splits the question into 1-4 sub-questions. Has no tools, never answers itself.
  - **Browser**: answers one sub-question with search tools and gives the source links.
  - **Synthesizer**: writes the final answer only from the Browser findings, with links.
- Browsers run one after another. Each one sees the earlier findings, not the full pages. This keeps the context short.
- Limits: 8 tool calls per Browser, 10 per question, 5,000 characters per opened page, 32,768 tokens of context.
- Tools:
  - Wikipedia search
  - Semantic Scholar search (OpenAlex when it fails)
  - PubMed search
  - open one web page
- We have no open web search. Free search gets blocked and paid search needs credits. DR-Tulu uses Google.
- So we keep only training questions that our tools can answer.
- Agents are built with Microsoft Agent Framework. Tools run on an MCP server.

Source: `mas-deepr` repo at tag `thesis-runs` (`agents/topology.py`, `prompts/templates/`), `src/mas_deepr_eden/sft/generate.py`.
- Tag `thesis-runs` = commit 5752f70 = the exact agent code of all our runs. `main` of `mas-deepr` has newer code that our runs don't use.

## 3. Models

| Role | Model | Why |
|---|---|---|
| Our model | Qwen3-8B, thinking on | DR-Tulu-8B starts from the same model |
| Teacher for SFT data | Qwen3-235B-A22B-Thinking-2507, AWQ | writes its own thinking, which the 8B learns |
| Judge for SFT filter and final benchmarks | gpt-oss-120b | open, runs on our GPUs, not the teacher |
| Judge for GRPO stage 2 | gemini-3.1-flash-lite | cheap, and closest to GPT-4.1-mini in our test (below) |

- We first trained Qwen3-4B without thinking. We stopped it and switched to Qwen3-8B with thinking.
- The teacher runs on 2 GPUs: quantized (AWQ) + tensor parallelism, served with vLLM.
- Sampling for data and benchmarks: temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.0.

**How we chose the GRPO judge** (test from 28 Dec 2026)
- DR-Tulu used GPT-4.1-mini as the RL judge. We looked for a cheap Gemini model that gives similar grades.
- We took 40 published DR-Tulu answers from ResearchQA. They have 320 rubrics, already graded by GPT-4.1-mini.
- Three Gemini models graded the same 320 rubrics with our GRPO prompt. We counted how often both judges say "met" or both say "not met".

| Judge | Agrees with GPT-4.1-mini | Correlation of the answer scores | Cost of the test |
|---|---|---|---|
| gemini-2.5-flash-lite | 83% | 0.83 | $0.018 |
| **gemini-3.1-flash-lite** | **90%** | 0.86 | $0.045 |
| gemini-3.5-flash-lite | 88% | 0.86 | $0.058 |

- A judge that always says "met" would agree on 82%. So 90% is good, but not perfect.
- The test is small: 40 answers, one benchmark. 3.1 and 3.5 are too close to say which is better, so we took the cheaper one.
- Details: `docs/thesis/oleksii/judge-test.md`.

Source: `configs/profiles/`.

## 4. SFT data (Chapter 5)

**Questions**
- We take only the questions from public datasets. Our teacher writes new answers by running our own multi-agent system.
- We don't reuse DR-Tulu's answers: they come from a single agent with other tools.

| Set | Questions | Short / long | From |
|---|---|---|---|
| Main | 7,076 | 3,684 / 3,392 | DR-Tulu SFT data 3,896, 2WikiMultiHopQA 1,567, BioASQ 880, MuSiQue 733 |
| Extra long | 1,503 | 0 / 1,503 | DR-Tulu SFT data |

- Main set: questions that passed our filter in the first data run (older teacher without thinking).
- Extra long set: long questions that failed the first run, almost all only because of missing links or unsupported numbers. We added them because long answers survive the filter less often.
- Short = one fact as the answer. Long = a report with sources.
- Every training question is checked against the benchmarks. 6 SQAv2 questions were in our data, all are excluded from training.

**Filter**
- Short answer: keep if it matches the reference exactly, or token F1 >= 0.9, or the judge says it is the same answer. It must also be supported by the tool results.
- Long answer: the judge rejects cut-off answers and refusals (3 votes). It must have at least one link.
- Every number and link in a Browser finding must be in its tool results.
- Final long answer: if a number is in no finding and no tool result, the judge checks it. Computed or rounded numbers are fine. If the number is made up, we drop the final answer row. About 1 of 4 long answers needs this check.
- We drop only the bad step, not the whole question. If the Manager or the final answer repeats the bad number or link, we drop that row too.
- A question stays if at least one clean Browser step is left.
- Result: 8,558 questions -> 6,881 kept (80%). Rows 41,270 -> 27,641 (67%). Final answers (Synthesizer rows) stay least often: 51%.
- Training set, after removing benchmark questions and too long rows: 6,649 questions, 26,694 rows, 90 million tokens per epoch. The model learns on 48% of the tokens, the rest are prompts and tool results.
- Numbers by source: `tables.md`, "SFT data by source".

**Format**
- One question = one run of the whole system = about 5 training rows: one for the Manager, one for each Browser, one for the Synthesizer. Rows of all three agents are mixed.
- Why separate rows: each agent is a separate conversation with its own prompt and tools. A Browser never sees the other Browsers. The final answer is written only from the findings. The model must train on the same input it gets later, when it is used.
- Shared weights don't change this: one model learns three roles, and the prompt tells it which role it has now.
- In DR-Tulu one question = one row, because they have one agent with one long conversation. So compare the number of questions, not rows.
- The model learns only its own text: thinking, tool calls, answers. Tool results are masked.
- Rows over 20,480 tokens are dropped, not cut.

Source: `sft/configs/filter.yaml`, `src/mas_deepr_eden/sft/filter.py`, `docs/plan/data-pipeline-v2.md`.

## 5. SFT training (Chapter 5)

- Library: LLaMA-Factory. Full fine-tuning, not LoRA.
- 1 node, 2 GPUs, DeepSpeed ZeRO-3. Before the run we trained 4 steps with each: the same loss. ZeRO-3 used 86 GB per GPU and was faster (74.5 s per step), ZeRO-2 used 93 GB of 96 (79 s per step). So ZeRO-3.
- 5 epochs = 265 steps, learning rate 4e-5, cosine schedule, 512 rows per update, bf16. Same learning rate and epochs as DR-Tulu.
- 5% of the questions are kept for validation loss.
- Final SFT model = the better of epoch 3 and the last step, measured on small tests: 100 questions from each of the 5 final benchmarks, average of the 5 scores.
- To mention honestly: these 500 questions are also part of the final benchmarks. For SQAv2 they are the whole benchmark (100 of 100), so we choose the model on the same questions we report.
- Training: 29-31 Dec 2026, about 10 minutes per step, about 46 hours in total on 2 GPUs (several 1-day jobs). 450 million tokens.
- Training loss: 1.09 at step 5 -> 0.28 at step 265.
- Validation loss was lowest at epoch 2 (Manager 0.74, Browser 0.48, Synthesizer 0.52) and grew after epoch 3 (end: 0.84, 0.55, 0.60). The model starts to memorize the training answers.
- Chosen: epoch 3 (step 169). Small-test mean 42.6, epoch 5: 42.1 (`tables.md`, "Small tests during training").

Source: `sft/configs/qwen3-8b-think-sft.yaml`, `src/mas_deepr_eden/sft/select_final.py`.

## 6. GRPO (Chapter 5)

**Library: TRL**
- TRL 1.20.0, its asynchronous GRPO trainer (`AsyncGRPOTrainer`).
- Why TRL: its asynchronous trainer works with vLLM on a second node, and we could plug in our own agent runs.
- Why not Open-Instruct, the library of DR-Tulu: there one answer = one conversation = one training row. This fits DR-Tulu, because they have one agent. Our run has several conversations: Manager, each Browser, Synthesizer. TRL can split one run into several training rows.
- Why we split a run into rows: each agent starts with its own prompt and doesn't see the full text of the other agents. A row must show exactly what the model saw when it wrote its text. If we joined all agents into one conversation, the model would train on an input it never gets in real use. We do the same in SFT (section 4).
- From TRL we use: the GRPO loss, sending the new weights to vLLM, skipping too old answers, checkpoints.
- We wrote: the part that creates the answers (it runs our three agents) and the reward.
- TRL gets the exact tokens that each agent wrote. We train on the tokens of all agents, but not on prompts and tool results.
- A run with an error or a cut answer is not used for training.
- One step = about 32 questions with 8 answers each. TRL counts a step in tokens, not in questions (2 GPUs x 32 rows in stage 1, x 40 in stage 2, about 31,000 tokens per row), so the number of questions changes a bit. In stage 1 it was 38 on average.
- One job on our cluster can run at most 1 day. Training saves a checkpoint every 10 steps and the next job continues from it.
- Full fine-tuning of the 8B fits on 2 GPUs: FSDP2, nothing moved to CPU memory, at most 81 GB of 96 GB per GPU.

**Setup**
- Asynchronous GRPO on 2 nodes with 2 GPUs each:
  - node 1 generates answers with the current model (vLLM)
  - node 2 trains the model (full fine-tuning, FSDP2) and runs the agents and tools
- Node 2 sends the new weights to node 1 after every step. Node 1 sends the generated text back.
- Asynchronous = generation doesn't stop while the model trains. Our answers are slow (several agents, web tools), so the GPUs would wait a lot. Answers from a model more than 2 versions old are not used.
- 8 answers per question, temperature 1.0, top_p 1.0, top_k 20. Learning rate: see the table below.
- One answer = one full run of all agents. All agents get the same reward.
- Before the real runs: short test runs (pilots) of both stages, and a test of the 2-node setup.

**Two stages**

| | Stage 1 | Stage 2 |
|---|---|---|
| Goal | correct short answers | good long answers |
| Steps | 100 | 500 |
| Questions | 2,000 short (2WikiMultiHopQA 1,440, HotpotQA 560) | 3,598: 1,799 short (2WikiMultiHopQA 1,295, HotpotQA 504) + 1,799 long (DR-Tulu RL data) |
| Reward | exact match or token F1, no judge | short: as in stage 1; long: rubrics with a judge |
| Learning rate | 5e-7 (as DR-Tulu) for steps 1-69, then 1e-6 | 1e-6 |

- GRPO questions are not in the SFT data. The short questions of stage 2 are new, none is from stage 1.
- Penalties: a link the agents never saw, a wrong tool call. For short questions also a missing final answer line.
- Stage 2 rubrics follow DR-Tulu (RLER): the score is one weighted sum over the fixed rubrics of the question and new rubrics that the judge writes during training.
- Difference from DR-Tulu: they use only long questions in RL. We mix short and long.
- Judge budget: at most $80. The run stops if it is reached.
- Why we raised the learning rate: with 5e-7 the reward stayed flat for 69 steps. DR-Tulu had 4,000 steps, we have 600. With 1e-6 the training stayed stable.

**Stage 1 result** (done 31 Dec 2026)
- 100 steps, 15.2 hours of updates, about 9 minutes per step.
- The reward of one step jumps, because every step has other questions. Mean of the first 10 steps 0.492, of the last 10 steps 0.475 (`tables.md`, "GRPO training").
- Fairer check: 1,821 questions came twice. The second time the mean reward was 0.499, the first time 0.485. 695 questions better, 588 worse (sign test p = 0.003). A small gain. Computed from `groups.jsonl` of the run.
- The model of step 100 is the start of stage 2.

**Stage 2**: running, step 52 of 500 on 2 Jan 2027. Results **(pending)**.

Source: branch `night/grpo-runner`: `configs/tasks/grpo/`, `src/mas_deepr_eden/grpo/`.

## 7. Problems we solved (Chapter 5)

- The filter first rejected a whole question because of one bad step. Now it drops only the bad step. On 3,599 questions the part that passes the rules (before the judge) grew from 61.5% to 94.5%.
- The teacher sometimes makes up numbers or mistypes them (2924 instead of 2024). The numbers in the findings and in the long answers are now checked against the tool results.
- Test questions were in the training data: 8 of the 100 SQAv2 questions are in the data published by DR-Tulu. We excluded all of them.
- Data generation stopped when the shared connection to the search tools broke. Now every tool call opens its own connection.
- A job on the cluster can run only 1 day, and the shared disk sometimes freezes. So all jobs write to the local disk, copy to the shared disk, and continue from the last saved point.
- GRPO: when a job continued from a checkpoint, the old learning rate came back from the checkpoint. Fixed, every change is now logged.
- GRPO stage 2: on 1 Jan the Gemini account hit its monthly spending limit for about 1.5 hours. Judge calls failed and those answers were not used for training.
- GRPO stage 2: one job ended while the checkpoint was being saved, so steps 21-29 were done again. The plots keep only the repeated steps. Now a job stops 35 minutes before its end.

## 8. Hardware

- Cluster: Eden (MiNI PW). 2 GPU nodes, each with 2x RTX PRO 6000 Blackwell (96 GB). One job can run at most 24 hours.
- So every job saves its state and continues in the next job.
- DR-Tulu for comparison: SFT 136 GPU hours on 8 H100, final RL run 27,000 GPU hours on 16 H100 (70 days, 4,000 steps). We plan 600 GRPO steps (100 + 500).
- Our GPU hours so far: SFT training about 92 (46 hours x 2 GPUs). GRPO stage 1 about 61 (15.2 hours x 4 GPUs, without start-up). Data generation, evals and stage 2: **(pending)**.

## 9. Benchmarks (Chapter 6)

| Benchmark | Questions | Type | Score | DR-Tulu answers published? |
|---|---|---|---|---|
| FRAMES | 824 | short, multi-hop | correct answers | no |
| SimpleQA | 1,000 | short, one fact | correct answers | yes |
| ResearchQA | 776 | long, science | how well the rubric is covered | yes |
| HealthBench | 1,000 | long, health | rubric points | yes |
| SQAv2 (AstaBench) | 100 | long, papers | average of 4: content, precision, citation precision, citation recall | yes |

- We use the same questions as DR-Tulu on the last four. FRAMES is ours: it needs several searches.
- 7 of the 100 SQAv2 questions are in DR-Tulu's own SFT data. Worth one sentence.
- One run per model.

**Comparison with DR-Tulu**
- We don't aim at a direct comparison of scores. The judge, the tools and the agent design are different.
- We compare the growth: how much the score grows from base to SFT, and from SFT to GRPO.
- If our growth is similar or larger, the multi-agent approach has potential in deep research. It is not a proof that it is better.
- We still want to see both systems next to each other. So we grade DR-Tulu's published answers with our judge. This is the row "DR-Tulu-8B (published answers)" in section 10.
- Scores from the DR-Tulu paper, with their judges. Use them only for the growth, not next to our scores:

| Benchmark | Base | SFT | RL | SFT gain | RL gain |
|---|---|---|---|---|---|
| SQAv2 | 57.2 | 72.3 | 88.3 | +15.1 | +16.0 |
| HealthBench | 5.9 | 38.1 | 52.8 | +32.2 | +14.7 |
| ResearchQA | 46.3 | 68.5 | 75.7 | +22.2 | +7.2 |
| SimpleQA | 70.5 | 75.5 | 75.9 | +5.0 | +0.4 |

- Growth is also not fully fair. The start is different: on HealthBench their base has 5.9, ours 23.0. And they train much longer: 4,000 RL steps, we plan 700.

**Why our base starts higher on HealthBench (23.0, DR-Tulu 5.9)**
- It is the same model, Qwen3-8B. What differs is the system around it and the judge.
- The system matters a lot. In the DR-Tulu paper the same Qwen3-8B gets 16.5 with one simple search, but 5.9 as their agent.
- Likely reason: an untrained small model gets lost in one long conversation with many tool calls. In our system the last agent gets a short, clean input and only writes the answer.
- HealthBench also has negative points for harmful or wrong statements. So a bad answer can score below 0, and the mean drops fast.
- The judge is different: GPT-4.1 there, gpt-oss-120b here. On HealthBench our judge gives about 10 points less to the same answers, see the judge check below.
- So don't write that our base system is 4 times better.

**What counts as success** (decided before the SFT results)
- A step (SFT or GRPO) works on a benchmark if the 95% interval of its gain is above 0.
- The gain is measured on the same questions, one by one. The intervals are in `tables.md`.
- We report all five benchmarks, also the ones without a gain.

**Our judge**
- gpt-oss-120b, an open model on our own GPUs. The same judge grades all models, so base, SFT and GRPO can be compared.
- DR-Tulu used GPT-4.1, GPT-4.1-mini (ResearchQA) and Gemini 2.5 Flash (SQAv2). We chose an open model: it costs nothing per question, and it can't be changed or switched off by a provider.
- The judge gets the question, the answer, and the reference answer or the rubrics. It doesn't know which model wrote the answer.
- We use the official judge prompts of the benchmarks. Only FRAMES has our own.

| Benchmark | How one question is graded |
|---|---|
| FRAMES | exact match or token F1 >= 0.9; if not, the judge votes 3 times: same answer or not |
| SimpleQA | correct, wrong or not attempted |
| ResearchQA | every rubric gets one of 5 levels, from "not at all" to "completely"; the score is the mean |
| HealthBench | every rubric is met or not; points of the met rubrics / all positive points |
| SQAv2 | the AstaBench program with our judge: 4 parts, the score is their mean |

**How we check our judge**
- For HealthBench, ResearchQA and SimpleQA, DR-Tulu published their answers and the grade of every question.
- Our judge grades the same answers. Then we compare both grades question by question.
- High agreement = our judge can be trusted. A constant difference = our judge is stricter or softer than theirs.
- Result (`tables.md`, "Judge agreement"):
  - SimpleQA: the same grade on 97.8% of the questions (kappa 0.95). Mean 69.9 ours, 70.9 theirs.
  - ResearchQA: mean 74.4 ours, 75.6 theirs. Correlation 0.74.
  - HealthBench: our judge is stricter: 43.8 ours, 54.0 theirs. Correlation 0.81, so it orders the answers in a similar way but gives fewer points.
- So on SimpleQA and ResearchQA our judge grades almost like theirs. On HealthBench our scores are about 10 points lower.

Source: `src/mas_deepr_eden/sft/eval_final.py`, `src/mas_deepr_eden/sft/sqav2.py`.

## 10. Results (Chapter 7)

Scores 0-100, judge gpt-oss-120b. Empty = **(pending)**.

| Model | FRAMES | SimpleQA | ResearchQA | HealthBench | SQAv2 |
|---|---|---|---|---|---|
| Qwen3-8B base | 26.0 | 26.3 | 59.3 | 23.0 | 61.5 |
| + SFT | 31.2 | 38.5 | 57.1 | 26.6 | 55.3 |
| + GRPO (final) | | | | | |
| Teacher 235B | 49.9 | 55.4 | 61.2 | 33.0 | 53.3 |
| DR-Tulu-8B (published answers) | no answers | 69.9 | 74.4 | 43.8 | 84.8 |

**What SFT changed** (gain on the same questions, 95% interval; `tables.md`, "Paired vs Base")
- Better: FRAMES +5.2 (+1.8 to +8.5), SimpleQA +12.2 (+8.8 to +15.6), HealthBench +3.6 (+1.9 to +5.2). By our rule SFT works on these three.
- Worse: ResearchQA -2.1 (-3.7 to -0.7), SQAv2 -6.2 (-9.2 to -3.3).
- Likely reason for the two losses: SFT copies the teacher, and the teacher itself is hardly better than the base on ResearchQA (+2.0) and worse on SQAv2 (-8.2).
- On SQAv2 the teacher and the SFT model cite fewer sources: citation recall base 0.28, SFT 0.22, teacher 0.16, DR-Tulu 0.71. Citations are the biggest gap to DR-Tulu.
- SFT answers "unknown" less often: FRAMES 35% -> 24%, SimpleQA 46% -> 26%. It also searches more: 3.3 -> 4.9 tool calls per FRAMES question.
- Epoch 1 already gives most of the SimpleQA gain (+9.0 of +12.2).

- The base model gives no answer to 35% of the FRAMES and 46% of the SimpleQA questions.
  - What it means: it searches, and then writes "Unknown" or "Not available in the provided sources". It counts as 0 points, like a wrong answer.
  - Why: the prompt allows only facts from the tool results. If the search doesn't find the fact, the model should not guess.
  - Possible reasons: we have no open web search, and the model searches only 2-3 times (10 are allowed).
  - The teacher has the same tools and gives no answer to only 15% of FRAMES. So a part of this can be learned.

**Tables, plots and diagrams:** see [`oleksii/figure-plan.md`](oleksii/figure-plan.md).

**Where**
- Code of the agents and tools: https://github.com/kapitan05/mas-deepr, tag `thesis-runs` (the exact version of our runs)
- Code of the data, training and benchmarks: https://github.com/kapitan05/mas-deepr-eden
- Trained models: Hugging Face organization `mas-deepr` (private for now): `sft-qwen3-8b-think`, `grpo-stage1-8b-think`. Raw results: dataset `mas-deepr/mas-deepr-eden-runs`.
- Settings, prompts, diagrams: `docs/thesis/oleksii/`.
- Current plots and tables: `docs/thesis/figures/qwen3-8b-think/` (PDF, PNG, `tables.md`).
- Don't use the files directly in `docs/thesis/figures/`: they are from the stopped 4B model.
- Live training curves: W&B project `mas-deepr-eden`.

## 11. Limitations (Chapters 7 and 8)

- No open web search.
- One run per model, one judge.
- The same judge (gpt-oss-120b) filters the SFT data and grades the benchmarks. The model can learn what this judge likes. The check against DR-Tulu's judges helps to see how big this problem is.
- The teacher is not perfect: 49.9 on FRAMES, 33.0 on HealthBench. SFT learns from it.
- Much less compute than DR-Tulu: 600 GRPO steps against 4,000.
- Different tools than DR-Tulu, so we compare whole systems, not only single agent against multi-agent.
- Not done: comparison with commercial models, prompt optimization (DSPy), test with and without context folding.

## 12. To correct in Chapters 1-3

- 1.3: remove the comparison with commercial LLMs. GRPO trains the full model, not LoRA.
- 1.2: "identical conditions" with DR-Tulu is not true, see section 9.
- 2.2: the main model is Qwen3-8B thinking, not Qwen3-4B-Instruct-2507.
- 2.2: gpt-oss-120b is the judge, not the teacher. gpt-oss-20b is not used. Add Qwen3-235B-Thinking as the teacher.
- 2.8, Libraries: GRPO uses TRL (asynchronous trainer). ART is not used.
- 3.3: the text says DR-Tulu's RL run took about 25 days on 16 H100. Our copy of the paper says 70 days, about 27,000 GPU hours (its appendix, "Further Training Details"). Please check.
- 3.4: add SimpleQA and SQAv2. We don't test on HotpotQA, MuSiQue, BrowseComp and ResearchRubrics. HotpotQA and MuSiQue are training questions.
- 2.9: the bootstrap intervals are calculated now, see `tables.md`.
