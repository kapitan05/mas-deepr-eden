#!/bin/bash
# Base-model (step-0) eval as a step of gen job 2070934, GPU 1 only (GPU 0 = the
# filter's judge). Own scratch dir via a distinct SLURM_JOB_ID label (the gen job
# uses /tmp/mrazantsau-2070934). Stop gracefully: kill -USR1 <this bash>.
export SLURM_JOB_ID=20709341 SLURM_JOB_END_TIME=1798336265 CUDA_VISIBLE_DEVICES=1
exec bash "$HOME/mas-deepr-eden/jobs/sft/eval_all.sbatch" runs/sft/qwen3-4b
