#!/bin/bash
# Eden worker entry (docs/plan/eden-pipeline.md). The frozen bootstrap
# worker.sbatch copies this file from home to node-local /tmp when a job starts;
# the login-node keeper's sruns run it from home (lane 1, parts of W4 tasks).
#   worker.sh main|lane|multi [args]  code snapshot of CODE_REV (or $WK_REV), then
#                                     the Python worker from that snapshot
#   worker.sh fetch REV               print the snapshot dir of REV
# Settings: runs/queue/config.env (CODE_REV, CODE_URL, ...). Job name wk-test-X
# uses the test board runs/queue-test-X with fake GPUs (dry runs without GPUs).
set -u
export PATH=/usr/local/slurm/current/bin:$HOME/.local/bin:$PATH
export REPO=${REPO:-$HOME/mas-deepr-eden}
if [ -z "${BOARD:-}" ]; then
  case "${SLURM_JOB_NAME:-}" in
    wk-test*) export BOARD=$REPO/runs/queue-${SLURM_JOB_NAME#wk-} FAKE_GPUS=${FAKE_GPUS-0,1} ;;
    *) export BOARD=$REPO/runs/queue ;;
  esac
fi
export WLOCAL=${WLOCAL:-/tmp/$USER-wk-${SLURM_JOB_ID:-manual}}
mkdir -p "$WLOCAL" "$BOARD"
CODE_REV=sft-train-eval
CODE_URL=https://github.com/kapitan05/mas-deepr-eden.git
[ -f "$BOARD/config.env" ] && . "$BOARD/config.env"

fetch() {  # fetch REV -> print node-local snapshot dir (one per commit, never changed)
  local rev=$1 g=$WLOCAL/git sha d i
  if command -v flock > /dev/null; then exec 9> "$WLOCAL/.fetch.lock"; flock 9; fi
  for i in 1 2 3; do
    if [ ! -d "$g/.git" ]; then
      rm -rf "$g"
      git clone -q --no-checkout "$CODE_URL" "$g" >&2 || { sleep 20; continue; }
    fi
    git -C "$g" fetch -q --prune origin >&2 && break
    sleep 20
  done
  sha=$(git -C "$g" rev-parse -q --verify "origin/$rev^{commit}" 2> /dev/null \
    || git -C "$g" rev-parse -q --verify "$rev^{commit}" 2> /dev/null) \
    || { echo "fetch: cannot resolve $rev" >&2; return 1; }
  d=$WLOCAL/code-${sha:0:12}
  if [ ! -f "$d/.wk-ok" ]; then
    rm -rf "$d"
    git -C "$g" worktree prune
    git -C "$g" worktree add -q --detach "$d" "$sha" >&2 || return 1
    touch "$d/.wk-ok"
  fi
  echo "$d"
}

role=${1:-main}
shift
if [ "$role" = fetch ]; then (fetch "$1"); exit $?; fi
if [ "${WK_NO_FETCH:-}" = 1 ]; then
  code=${WK_CODE:?WK_NO_FETCH needs WK_CODE}
else
  code=$( (fetch "${WK_REV:-$CODE_REV}") ) || code=
fi
if [ -z "$code" ]; then  # GitHub unreachable: the home copy (synced after tests) beats an idle slot
  code=$WLOCAL/code-home
  rm -rf "$code"
  mkdir -p "$code"
  rsync -a --exclude runs --exclude logs --exclude .venv --exclude .git "$REPO/" "$code/"
  echo "$(date '+%F %T') worker.sh: fetch of ${WK_REV:-$CODE_REV} failed: running the home copy" >&2
fi
exec python3 -I "$code/src/mas_deepr_eden/queue/worker.py" "$role" --code "$code" "$@"
