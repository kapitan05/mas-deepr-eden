#!/bin/bash
# Register Milestone 2 probe & GRPO spike tasks on the Eden Task Board.
# Run on the Eden login node after pulling the branch:
#   bash jobs/grpo/spikes/register_milestone2.sh             # register all 6 tasks
#   bash jobs/grpo/spikes/register_milestone2.sh --replace   # update existing specs
#   bash jobs/grpo/spikes/register_milestone2.sh --probes    # probes only (W1 + W2)
#   bash jobs/grpo/spikes/register_milestone2.sh --spikes    # GRPO spikes only (W4 + W2)
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
DIR="$REPO/configs/tasks/milestone2"
REPLACE=()
SUBSET="all"

for arg in "$@"; do
  case "$arg" in
    --replace) REPLACE=(--replace) ;;
    --probes) SUBSET="probes" ;;
    --spikes) SUBSET="spikes" ;;
    --all) SUBSET="all" ;;
    *) echo "unknown arg: $arg (use --replace | --probes | --spikes | --all)" >&2; exit 2 ;;
  esac
done

FILES=()
case "$SUBSET" in
  probes) FILES=("$DIR"/probe-*.json) ;;
  spikes) FILES=("$DIR"/spike-*.json) ;;
  all) FILES=("$DIR"/*.json) ;;
esac

echo "registering ${#FILES[@]} Milestone 2 tasks via jobs/worker/qctl.sh:"
printf '  - %s\n' "${FILES[@]}"
bash "$REPO/jobs/worker/qctl.sh" add "${FILES[@]}" "${REPLACE[@]}"
bash "$REPO/jobs/worker/qctl.sh" list
