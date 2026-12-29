# Test: which Gemini model for the GRPO judge

For appendix? or disgard?

**Question:** which Gemini model grades most like GPT-4.1-mini, the RL judge of DR-Tulu?

**Data**
- DR-Tulu published its ResearchQA answers and the grade of every rubric from GPT-4.1-mini (`rl-research/DR-Tulu-8B-results` on Hugging Face).
- We took 40 random answers (fixed seed 0). Together they have 320 rubrics.

**Method**
- Each Gemini model got the question, the answer and all its rubrics in one call. Prompt: the one we use in GRPO. Temperature 0.
- GPT-4.1-mini has 5 levels. "Completely" and "mostly" = met, the rest = not met.
- Gemini gives 0, 1 or 2. 2 = met, the rest = not met.

**Result**

| Judge | Same "met / not met" | Correlation per rubric (Spearman) | Correlation per answer (Pearson) | Mean score | Cost |
|---|---|---|---|---|---|
| gemini-2.5-flash-lite | 83.4% | 0.83 | 0.83 | 0.73 | $0.018 |
| **gemini-3.1-flash-lite** | **90.3%** | 0.79 | 0.86 | 0.78 | $0.045 |
| gemini-3.5-flash-lite | 87.5% | 0.80 | 0.86 | 0.75 | $0.058 |
| GPT-4.1-mini | | | | 0.77 | |

- gemini-3.5-flash-lite: 39 of 40 answers, one reply was not valid JSON.

**What it doesn't show**
- 82% of the rubrics are "met". A judge that always says "met" would already agree on 82%.
- The sample is small. The difference between 3.1 and 3.5 can be luck.
- Only ResearchQA. Only scoring, not writing new rubrics.
- We saved the summary, not every single Gemini grade.

**Decision:** gemini-3.1-flash-lite. Highest agreement, mean score closest to GPT-4.1-mini, cheaper than 3.5.
