#!/bin/bash
# Login-node keeper tick (src/mas_deepr_eden/queue/keeper.py). Cron, every minute:
# * * * * * /usr/bin/flock -n /tmp/mrazantsau-keeper.lock /bin/bash $HOME/mas-deepr-eden/jobs/worker/keeper.sh >> $HOME/mas-deepr-eden/logs/keeper.log 2>&1
# `keeper.sh board` rewrites runs/queue/BOARD.txt now.
export PATH=/usr/local/slurm/current/bin:$HOME/.local/bin:/usr/bin:/bin:$PATH
export REPO=${REPO:-$HOME/mas-deepr-eden} USER=${USER:-$(id -un)}
exec timeout 300 python3 -I "$REPO/src/mas_deepr_eden/queue/keeper.py" "$@"
