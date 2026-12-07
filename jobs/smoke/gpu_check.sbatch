#!/bin/bash
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH -J eden-gpu-check
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
echo "== node $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
nvidia-smi | grep "CUDA Version"
nvidia-smi topo -m
nvidia-smi -q | grep -iE "Bus Id|Link Width|PCIe Generation" -A2 | head -40
ls /usr/local/cuda*/bin/nvcc 2>/dev/null || echo "no system nvcc"
