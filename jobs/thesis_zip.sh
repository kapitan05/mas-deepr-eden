#!/bin/bash
# One zip with the raw result files for the thesis author. Only data: code and
# notes come from the repo. Unpack it inside the repo folder (paths start with
# runs/thesis/), then all plots and tables can be made again without Eden:
#   unzip -o oleksii-data.zip && PULL=0 WANDB=0 bash jobs/thesis_refresh.sh
#   bash jobs/thesis_zip.sh   -> runs/thesis/oleksii-data.zip
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-qwen3-8b-think}; GEN=${GEN:-v3-think}; DATA=${DATA:-sft-8b-think}
OUT=$PWD/runs/thesis/oleksii-data.zip; C=runs/thesis/cache
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
D=$TMP/data; mkdir -p "$D"
paths=("$C/gen/$GEN" "$C/data/$DATA" "$C/sft/$RUN"
  runs/thesis/judge-test runs/thesis/traces.html)
for p in "$C"/eval_final/*/ "$C"/grpo/*/; do
  case $p in */smoke-*|*'*'*) ;; *) paths+=("${p%/}");; esac
done
for p in "${paths[@]}"; do
  [ -e "$p" ] || { echo "missing: $p"; continue; }
  mkdir -p "$D/$(dirname "$p")"; cp -R "$p" "$D/$p"
done
find "$D" \( -name .DS_Store -o -name __pycache__ \) -prune -exec rm -rf {} +
# never ship a key: API keys and tokens have fixed prefixes
if grep -rlE 'hf_[A-Za-z0-9]{30}|sk-[A-Za-z0-9_-]{20}|AIza[0-9A-Za-z_-]{30}|ghp_[A-Za-z0-9]{30}' "$D"; then
  echo "looks like a key in the files above: no zip written"; exit 1
fi
(cd "$D" && zip -qr ../new.zip runs && unzip -tq ../new.zip >/dev/null)
mv "$TMP/new.zip" "$OUT"; ls -la "$OUT" | awk '{print $5, $9}'
