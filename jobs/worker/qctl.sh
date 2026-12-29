#!/bin/bash
# Task board CLI (Eden login node): qctl.sh list | add T.json | show ID | release ID | cancel ID | edit ID k=v
# Board: $BOARD or ~/mas-deepr-eden/runs/queue (--board DIR for another one).
REPO=${REPO:-$HOME/mas-deepr-eden}
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/$USER-uv-login} PATH=$HOME/.local/bin:$PATH PYTHONPATH=$REPO/src
exec uv run -q --no-project --with 'pydantic>=2.11' python -m mas_deepr_eden.queue.cli "$@"
