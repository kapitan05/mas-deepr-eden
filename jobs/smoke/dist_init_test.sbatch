#!/bin/bash
# 2 jobs (ROLE=A|B, TAG), 1 GPU each: try 3 rendezvous variants, 100G NIC.
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J dist-init
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export RDV=$REPO/runs/rdv/$TAG; mkdir -p $RDV
echo "host $(hostname)"; IP=$(ip -4 -o addr show eno16905np1 | awk '{print $4}' | cut -d/ -f1)
export NCCL_SOCKET_IFNAME=eno16905np1 GLOO_SOCKET_IFNAME=eno16905np1 NCCL_DEBUG=WARN NCCL_SOCKET_FAMILY=AF_INET
uv venv --python 3.12 $LOCAL/v >/dev/null; uv pip install -q --python $LOCAL/v/bin/python torch || exit 1
touch $RDV/ready-$ROLE; for i in $(seq 1 1080); do [ -e $RDV/ready-A ] && [ -e $RDV/ready-B ] && break; sleep 5; done
PY="$LOCAL/v/bin/python $REPO/jobs/smoke/dist_init_test.py"
if [ "$ROLE" = A ]; then echo $IP > $RDV/ip; hostname > $RDV/host; echo "A $(hostname) $IP"; RK=0; else
  for i in $(seq 1 1080); do [ -s $RDV/ip ] && break; sleep 5; done; RK=1; fi
export MASTER_ADDR=$(cat $RDV/ip) MASTER_HOST=$(cat $RDV/host)
for V in ${VARIANTS:-file}; do
  echo "== $V"
  [ "$ROLE" = A ] && { rm -f $RDV/filestore-$TAG; touch $RDV/go-$V; }
  for i in $(seq 1 60); do [ -e $RDV/go-$V ] && break; sleep 3; done
  timeout 150 $PY $V $RK 2>&1 | grep -vE "^frame|^$" | cut -c1-240 | tail -12
  sleep 20
done
