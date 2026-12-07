#!/bin/bash
# Standalone teacher server (debug / ad-hoc judging). generate.sbatch already
# colocates teacher + generation; use this only to poke the endpoint.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -J sft-teacher
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
TEACHER=${TEACHER:-openai/gpt-oss-120b}
mkdir -p "$REPO/runs/endpoints"; : > "$REPO/runs/endpoints/teacher.env"
PIDS=(); URLS=()
for g in 0 1; do
  P=$(free_port)
  # TP=1 per GPU: gpt-oss-120b MXFP4 is ~65GB of 96GB. gpt-oss tool calling
  # needs the "openai" parser. Blackwell MXFP4 kernels may need extra env
  # (VLLM_USE_FLASHINFER_MXFP4_*) -- UNVERIFIED, see log if startup fails.
  CUDA_VISIBLE_DEVICES=$g uv run --no-project --python 3.12 --with "$VLLM_SPEC" --with "$VLLM_EXTRA" \
    vllm serve "$TEACHER" --port "$P" --max-model-len 32768 \
    --gpu-memory-utilization 0.92 \
    --enable-auto-tool-choice --tool-call-parser openai \
    > "$REPO/logs/vllm-teacher-$SLURM_JOB_ID-$g.log" 2>&1 &
  PIDS+=($!); URLS+=("http://$(hostname):$P/v1")
done
echo "TEACHER_BASE_URLS=$(IFS=,; echo "${URLS[*]}")" > "$REPO/runs/endpoints/teacher.env"
echo "endpoints -> $REPO/runs/endpoints/teacher.env"; cat "$REPO/runs/endpoints/teacher.env"
trap 'cleanup_pids "${PIDS[@]}"' EXIT TERM
wait
