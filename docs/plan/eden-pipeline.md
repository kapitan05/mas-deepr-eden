# Eden pipeline: queued workers + task board

Goal (user, 2026-12-26): jobs for all remaining work (SFT, full evals, GRPO RLVR, full
evals) wait in the queue ahead of time and bank age; what a job runs is decided when it
starts; a started slot is never wasted.

## Queue facts (measured 2026-12-26)
- Priority = fair-share (163,066, the same for every student) + age (50,000 over 7 days,
  ~298/h). In practice: first come, first served by eligible time, max 7 days of age.
- Held jobs and jobs waiting on `--dependency` are not eligible: no age. Use plain jobs.
- No per-user job limits. Backfill on: short or 1-GPU jobs fill gaps; one-node 2-GPU and
  2-node jobs are the hardest to start (a top-priority 2-node job drains both nodes).
- A pending job's owner can change TimeLimit, NumNodes (1->2), GPUs per node
  (`TresPerNode=gres/gpu:rtx6000:N`), NumCPUs, Name, node pin (`ReqNodeList=`); memory in MB.
  Tested: updating does not reset queue age.
- Compute nodes: no `squeue`/`sbatch`. Login node: nohup watchers + crontab.
- `squeue` can blip empty: confirm job state with `sacct` and repeated checks.

## Design (implemented: src/mas_deepr_eden/queue, jobs/worker)
```
runs/queue/tasks/<id>.json   task (schema.TaskSpec): cmd, shape W4|W2|W1|CPU, profile,
                             requires (marker files), done_marker, priority, retries,
                             filler, timeout_min, min_left_min, min_tmp_gb, code_rev, node
runs/queue/{state,locks,logs,failed,launch,run}/  events.log  BOARD.txt  config.env
worker.sbatch (FROZEN, tiny) -> copies jobs/worker/worker.sh from home, execs it
worker.sh -> git snapshot of CODE_REV on node-local /tmp (immutable per commit;
             GitHub down -> home copy) -> python3 worker.py (stdlib only)
worker.py lane loop: pick highest-priority READY task that fits free GPUs (strict:
   drain for a bigger task; fillers last) -> mkdir lock + heartbeat -> fetch the
   task's code -> bash -c cmd in its own process group, CUDA_VISIBLE_DEVICES per GPU
   exit 0 (+done_marker) = done; 0 without marker or 75 = cooldown, no attempt used;
   else retry once (RETRY_DELAY_S), then park (failed/<id>.txt + log tail)
   job end: USR1 to the task leader STOP_MARGIN_S before, SIGTERM/SIGKILL group later
   (= interrupted, never counts); cancel via qctl stops a running attempt
   idle: GRACE_MIN if a task is parked (fix + `qctl release` -> runs in this slot),
   else IDLE_EXIT_MIN; idle lanes re-exec on newer worker code
   fillers (filler: true) = backlog that keeps a started slot busy when nothing
   regular is ready; a filler YIELDS (USR1, reason "yield" = interrupted, no
   attempt used) as soon as the best ready regular task needs its GPUs, and
   resumes later (2026-12-27; gen-8b-think-rest is the W2 backlog)
W4 (2 nodes): compute nodes have no srun/ssh -> batch on node 0 writes launch/*.json,
   the keeper (login node, cron every minute) runs `srun --jobid=J --overlap ...`.
   Ready W4 task: -N2 --ntasks-per-node=1, each node gets TASK_NODE_RANK, TASK_NNODES,
   MASTER_ADDR (node-0 IPv4), NCCL/GLOO_SOCKET_IFNAME=eno16905np1, NCCL_IB_DISABLE=1,
   NCCL_SOCKET_FAMILY=AF_INET. Else split: lane 0 here + lane 1 (keeper srun) = 2 x W2;
   node 0 stays up while lane 1 works.
keeper.py tick: launches; pool top-up (POOL_<shape> pending targets, one submit per
   shape per tick, squeue AND sacct must agree); BOARD.txt.
```
Task env: TASK_ID/KIND/SHAPE/PROFILE/ATTEMPT/LOG, TASK_LOCAL (per-task scratch,
also LOCAL in jobs/sft/_common.sh), CODE (+CODE_SHA), REPO, BOARD, TASK_DEADLINE,
TASK_STOP_AT, NODE_IP, VLLM_HOST_IP.

### Use (Eden login node)
```
jobs/worker/qctl.sh add task.json | list | show ID | release ID | cancel ID | edit ID k=v
jobs/worker/submit.sh W4|W2|W1|CPU            # one worker job
cat runs/queue/BOARD.txt; tail runs/queue/events.log
```
Job name `wk-test-X`: test board runs/queue-test-X + fake GPUs (CPU-only dry runs).
Verification: tests/queue (48 tests: real worker processes, fake tasks/srun/git).

## Worker shapes
| Shape | Request | Runs |
|---|---|---|
| W4 (2+2) | 2 nodes x 2 GPU, 23:50 | GRPO async test / full run; else two W2 lanes |
| W2 | 1 node x 2 GPU, 32 CPU, 200G, 23:50 | SFT, teacher evals, two W1 tasks |
| W1 | 1 GPU, 16 CPU, 96G, <=12 h | 4B evals, grading, smoke tests |
| CPU | stud-1 | data prep, reports, overlap checks, search-variance test |

## Work inventory (rough)
SFT rest ~1-1.5 W2-days; final evals (FRAMES 824, RQA 776, HealthBench 1k, SimpleQA 1k,
SQAv2 later) ~8 h per 4B model on W1, teacher ~8 h on W2; variance checks ~3 h; GRPO
budget TBD (4-6 node-days at 4B; 8B under consideration).

## Build order (verify each before a worker can run it)
1. bootstrap + worker + task CLI + queue keeper; harness with fake tasks (Eden login node).
2. final-benchmark task (per-question scores, HealthBench/SimpleQA graders, teacher on W2);
   0.6B smoke in a W1.
3. status board (one command + W&B panel).
4. GRPO stack B0-B13 (verification ladder); 2+2 async test as a W4 task.
5. SQAv2 adapter.
