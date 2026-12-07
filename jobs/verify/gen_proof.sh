#!/bin/bash
# Run on the LOGIN node: 2 GPUs, 90 min. Outputs runs/gen/proof-20 (new dir).
set -euo pipefail
cd "$HOME/mas-deepr-eden"
test -s runs/diag/prompts20.jsonl
/usr/local/slurm/current/bin/sbatch -t 01:30:00 -J gen-proof \
  --export=ALL,PROMPTS="$PWD/runs/diag/prompts20.jsonl",OUT="$PWD/runs/gen/proof-20",CFG="$PWD/jobs/verify/gen_proof.yaml",SFT_OUT="$PWD/runs/verify/proof-sft",CONC=8,OBS_TRACE_SAMPLE=1.0 \
  jobs/sft/generate.sbatch
