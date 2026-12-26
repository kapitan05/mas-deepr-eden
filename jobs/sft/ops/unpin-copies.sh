#!/bin/bash
# Login node (nohup). After job $GEN (holding stud-2) has ended: clear the
# training copies' node pin (-w stud-2) so they can start on stud-2 OR stud-3.
# Safe because train_lib.sh has a run lock (never two copies at once) and
# restores the newer home checkpoint on a node switch. Logs priorities before
# and after (does an update cost queue age?) and which checkpoint home holds.
GEN=${GEN:-2070934}; COPIES=${COPIES:-"2076447 2076448 2076449"}
H=$HOME/mas-deepr-eden/runs/sft/${RUN:-qwen3-4b}
while squeue -h -j "$GEN" -o %T 2>/dev/null | grep -q .; do sleep 60; done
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
