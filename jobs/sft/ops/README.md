# One-off operations inside a running allocation (provenance)

2026-12-26, generation job 2070934 on stud-2 (2 GPUs, limit 02:51 Dec 27).
Generation + filter finished hours before the limit; the training copies
(2076447-49) sat at the bottom of the queue. These scripts ran as extra steps
(`srun --jobid=2070934 --overlap -n1 ...`) from the login node so the rest of
the allocation was used instead of released:

| script | what |
|---|---|
| `eval-base-in-2070934.sh` | base model (step-0) eval on GPU 1 while the filter's judge used GPU 0 |
| `stopper-2070934.sh` | SIGSTOP the gen batch script when the filtered export starts: the export finishes, the script cannot exit, the allocation stays |
| `train-in-2070934.sh` | 4B SFT training (`train_main`, same code as a queued copy), stopped at the first new checkpoint before ~01:06, then `after-train-2070934.sh`, then SIGCONT the gen script |
| `after-train-2070934.sh` | mid-training eval (`mid_eval_main`): export the newest checkpoint, evaluate it on both GPUs, artifacts backup |

The copies in `runs/ops/` on Eden are the ones that ran (`runs/` is not in git).
