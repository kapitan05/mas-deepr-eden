# Material for Oleksii

Start with [`../facts.md`](../facts.md): what we did, why, and what to correct in Chapters 1-3.
The files here are the details behind it.

Then open [`figure-plan.md`](figure-plan.md): all figures and tables with images, main text or appendix, links to the raw data, ready or not.

| File | What is inside | For |
|---|---|---|
| [`data-access.md`](data-access.md) | where the raw data is, what is in the zip | - |
| [`settings.md`](settings.md) | all training settings, ours next to DR-Tulu | appendix |
| [`diagrams.md`](diagrams.md) | 3 diagrams: agents, pipeline, GRPO nodes | Chapters 4, 5 |
| [`prompts.md`](prompts.md) | exact prompts of the three agents | appendix |
| [`judge-test.md`](judge-test.md) | how we chose the GRPO judge | appendix |

**Rules**
- Numbers come only from `facts.md` and [`tables.md`](../figures/qwen3-8b-think/tables.md). If they differ, `tables.md` is newer.
- **(pending)** = no result yet. Leave a gap in the text, don't guess.
- Don't put our scores next to the scores from the DR-Tulu paper. Compare the growth, see section 9 of `facts.md`. For both systems next to each other use the row "DR-Tulu-8B (published answers)".
- Use only the plots in `docs/thesis/figures/qwen3-8b-think/` (PDF for LaTeX). The ones directly in `docs/thesis/figures/` are from the stopped 4B model.
- Plots marked "EXAMPLE, MADE-UP NUMBERS" only show how the plot will look. Never use them in the thesis.
- FRAMES has two numbers for the base model: 26.0 is the result. 27% in the plot "short answers in detail" comes from another grading prompt.
- 95% interval: how much the score depends on the choice of questions, not how much a second training run would differ.
- GRPO: don't compare the reward of short and long answers, they are calculated in different ways.

**When results come**
- SFT: about 30-31 December. GRPO: after that. Text freeze: 10 January.
- After every result Maksim runs one script. It updates `tables.md` and all plots. File names stay the same.

**Only you and Maksim can write**
- Contribution of the co-authors.
- Declaration on the use of AI tools. Claude and Gemini wrote and reviewed a large part of the code.
