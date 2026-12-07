#!/bin/bash
# CPU only, ~5 min: (a) S2 key vs OpenAlex on 40 logged queries,
# (b) can run_python be sandboxed on compute nodes (bwrap / unshare)?
#SBATCH -A 22-stud-2627-z
#SBATCH -p student
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -J probe-issues
#SBATCH -o /home2/faculty/mrazantsau/mas-deepr-eden/logs/%x-%j.out
set -uo pipefail
. "$HOME/mas-deepr-eden/jobs/sft/_common.sh"
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
cd "$REPO" && uv sync --frozen -q

echo "== sandbox"
echo "bwrap: $(command -v bwrap || echo none)  unshare: $(command -v unshare || echo none)"
echo "userns sysctl: $(cat /proc/sys/kernel/unprivileged_userns_clone 2>/dev/null || echo n/a)" \
  "apparmor_restrict: $(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo n/a)"
unshare -rn python3 -c 'import socket;socket.create_connection(("1.1.1.1",443),3)' 2>&1 | tail -1 \
  && echo "unshare -rn: ran" || echo "unshare -rn: rc=$?"
if command -v bwrap >/dev/null; then
  bwrap --ro-bind / / --tmpfs /tmp --unshare-net --unshare-pid --dev /dev --proc /proc \
    python3 -c 'print("bwrap ok")' 2>&1 | tail -1
fi

echo "== retrieval"
uv run --frozen python jobs/verify/retrieval_probe.py 40 runs/gen/v1/records-0000*.jsonl
rm -rf "$LOCAL"
