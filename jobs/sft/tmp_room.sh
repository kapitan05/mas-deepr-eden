#!/bin/bash
# Make room on node /tmp for a task: if free < NEED_GB, evict our own
# re-downloadable HF model caches (repo ids in EVICT_HF, in order) until enough.
# A model is kept while any of our processes names it (vLLM serving it) and
# blobs another cached model also links to are kept (Qwen tokenizer files).
#   NEED_GB=260 EVICT_HF="QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ openai/gpt-oss-120b" \
#     HF_HUB_CACHE=/tmp/$USER-hf/hub bash jobs/sft/tmp_room.sh
# Exit 0 = free >= NEED_GB (or NEED_GB unset/0) | 75 = still short after evicting.
# Test hooks: TMP_ROOM_DIR (filesystem to measure, default /tmp), FAKE_FREE_GB
# (a file holding the free GB; evictions add the bytes they remove), GB_BYTES.
set -uo pipefail
NEED_GB=${NEED_GB:-0}
CACHE=${HF_HUB_CACHE:-/tmp/$USER-hf/hub}
DIR=${TMP_ROOM_DIR:-/tmp}
GB=${GB_BYTES:-1000000000}
log() { echo "$(date +%F' '%T) [tmp-room] $*"; }
free_gb() {
  if [ -n "${FAKE_FREE_GB:-}" ]; then cat "$FAKE_FREE_GB"; return; fi
  df -BG --output=avail "$DIR" | tail -1 | tr -dc 0-9
}
evict() {  # $1 = repo id
  local d="$CACHE/models--${1//\//--}" l b n=0 bytes=0 keep
  [ -d "$d" ] || { log "$1: not cached"; return 0; }
  if pgrep -u "$(id -u)" -f -- "${1#*/}" > /dev/null; then
    log "$1: in use by a running process: kept"; return 0
  fi
  # blobs any OTHER cached model links to
  keep=$(for o in "$CACHE"/models--*; do
           [ "$o" = "$d" ] && continue
           find "$o/snapshots" -type l -exec readlink -f {} \; 2> /dev/null
         done | sort -u)
  while IFS= read -r l; do
    b=$(readlink -f "$l") || continue
    [ -f "$b" ] || continue
    if printf '%s\n' "$keep" | grep -qxF -- "$b"; then continue; fi
    bytes=$((bytes + $(wc -c < "$b"))); rm -f "$b" && n=$((n + 1))
  done < <(find "$d/snapshots" -type l 2> /dev/null)
  rm -rf "$d"
  if [ -n "${FAKE_FREE_GB:-}" ]; then
    echo $(( $(cat "$FAKE_FREE_GB") + bytes / GB )) > "$FAKE_FREE_GB"
  fi
  log "$1: evicted $n files ($((bytes / GB)) GB)"
}
f=$(free_gb)
[ "$NEED_GB" -gt 0 ] && [ "$f" -lt "$NEED_GB" ] || { log "free ${f} GB >= need ${NEED_GB} GB"; exit 0; }
log "free ${f} GB < need ${NEED_GB} GB: evicting [${EVICT_HF:-}] from $CACHE"
for m in ${EVICT_HF:-}; do
  [ "$(free_gb)" -ge "$NEED_GB" ] && break
  evict "$m"
done
f=$(free_gb)
if [ "$f" -lt "$NEED_GB" ]; then log "still ${f} GB < ${NEED_GB} GB"; exit 75; fi
log "free ${f} GB: ok"
