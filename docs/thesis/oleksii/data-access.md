# How to get the data and make the plots

## What is in the zip

| Folder | What |
|---|---|
| `runs/thesis/cache/eval_final/` | benchmark scores of every question, by model and benchmark |
| `runs/thesis/cache/gen/` | the filter: `every-question.csv` and counts |
| `runs/thesis/cache/data/` | numbers of the SFT training set |
| `runs/thesis/cache/sft/` | SFT training log |
| `runs/thesis/cache/grpo/` | GRPO logs **(pending)** |
| `runs/thesis/judge-test/` | test of the GRPO judge |
| `runs/thesis/traces.html` | a sample of full teacher runs, open it in a browser |

**SQAv2 questions and rubrics have restricted access. Don't publish them.**

## Online sources

| Source | What | Who can open it |
|---|---|---|
| [GitHub: agents](https://github.com/kapitan05/mas-deepr), [GitHub: training](https://github.com/kapitan05/mas-deepr-eden) | code | everybody |
| [W&B](https://wandb.ai/kapitanushka05-warsaw-university-of-technology/mas-deepr-eden) | live training curves, benchmark scores | you, after you accept the invite in your email |
| [HF ours](https://huggingface.co/datasets/razantsaumaksim/mas-deepr-eden-runs) | full text of all runs, SFT training set | only Maksim for now. Make a free Hugging Face account and send Maksim the user name |
| [HF DR-Tulu](https://huggingface.co/rl-research/DR-Tulu-8B-results) | their answers and grades | everybody |
| [SQAv2 questions](https://huggingface.co/datasets/allenai/asta-bench) | restricted benchmark | you, after you accept the terms on that page |
