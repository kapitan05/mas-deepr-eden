#!/bin/bash
# Eden worker job: FROZEN bootstrap (sbatch copies this file at submit time).
# Keep it tiny; all logic is read when the job STARTS from jobs/worker/worker.sh
# on home (docs/plan/eden-pipeline.md). Shape comes from jobs/worker/submit.sh
# and can change while pending (scontrol update ...; keeps queue age).
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --ntasks-per-node=1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 23:50:00
#SBATCH --signal=B:USR1@900
#SBATCH -J wk
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
H=$HOME/mas-deepr-eden/jobs/worker/worker.sh
L=/tmp/$USER-wk-${SLURM_JOB_ID:-x}
mkdir -p "$L"
echo "$(date '+%F %T') bootstrap job=${SLURM_JOB_ID:-} node=$(hostname) nodes=${SLURM_JOB_NODELIST:-}"
for i in $(seq 1 30); do  # home (Lustre) hiccup: retry for 30 min
  cp "$H" "$L/worker.sh" 2>/dev/null && exec bash "$L/worker.sh" main
  echo "$(date '+%F %T') bootstrap: cannot read $H (try $i)"
  sleep 60
done
exit 1
