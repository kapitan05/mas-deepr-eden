#!/bin/bash
# Login node (nohup). After job $GEN (holding stud-2) has ended: clear the
# training copies' node pin (-w stud-2) so they can start on stud-2 OR stud-3.
# Safe because train_lib.sh has a run lock (never two copies at once) and
# restores the newer home checkpoint on a node switch. Logs priorities before
# and after (does an update cost queue age?) and which checkpoint home holds.
GEN=${GEN:-2070934}; COPIES=${COPIES:-"2076447 2076448 2076449"}
H=$HOME/mas-deepr-eden/runs/sft/${RUN:-qwen3-4b}
ended() {  # 3 checks 2 min apart must all say "not running" (squeue blips return nothing)
  local i s
  for i in 1 2 3; do
    s=$(sacct -n -X -j "$GEN" -o State 2>/dev/null | head -1 | tr -d ' ')
    case "$s" in ""|RUNNING|PENDING|REQUEUED|SUSPENDED|COMPLETING) return 1 ;; esac
    [ "$i" -lt 3 ] && sleep 120
  done; return 0
}
until ended; do sleep 60; done
echo "$(date +%T) job $GEN ended"
echo "home resume: $(ls -d "$H"/resume/checkpoint-* 2>/dev/null | tr '\n' ' ') complete: $(ls "$H"/resume/*/COMPLETE 2>/dev/null | wc -l)"
grep -E "next job resumes from|home copy of" "$H/events.log" | tail -3
for j in $COPIES; do
  st=$(squeue -h -j "$j" -o "%T %Q %R" 2>/dev/null)
  [ -n "$st" ] || { echo "$j: not in queue"; continue; }
  case "$st" in PENDING*) ;; *) echo "$j: $st (not pending, left alone)"; continue ;; esac
  echo "$j before: $st"
  scontrol update JobId="$j" ReqNodeList= && echo "$j: unpinned"
  sleep 2; echo "$j after: $(squeue -h -j "$j" -o "%T %Q %R") $(scontrol show job "$j" | grep -oE 'ReqNodeList=[^ ]*')"
done
