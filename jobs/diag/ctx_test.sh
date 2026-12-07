#!/bin/bash
# Run on the LOGIN node: 2 GPUs, 90 min. Separate outputs; runs/gen/v1 untouched.
set -euo pipefail
cd "$HOME/mas-deepr-eden"
mkdir -p runs/diag
head -n 20 runs/data/prompts.jsonl > runs/diag/prompts20.jsonl
/usr/local/slurm/current/bin/sbatch -t 01:30:00 -J sft-generate \
  --export=ALL,PROMPTS="$PWD/runs/diag/prompts20.jsonl",OUT="$PWD/runs/gen/ctx-test",CFG="$PWD/jobs/diag/ctx_test.yaml",SFT_OUT="$PWD/runs/diag/ctx-sft",CONC=8 \
  jobs/sft/generate.sbatch
