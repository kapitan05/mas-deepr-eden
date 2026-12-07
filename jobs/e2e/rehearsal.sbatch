#!/bin/bash
# 1-node rehearsal of jobs/e2e/run.sh with a small model.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH -J e2e-rehearsal
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
LAYOUT=single MODEL=${MODEL:-Qwen/Qwen3-0.6B} bash "$HOME/mas-deepr-eden/jobs/e2e/run.sh"
