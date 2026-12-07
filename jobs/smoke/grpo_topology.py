"""Fake GRPO loop on the target topology (3 NCCL ranks).

rank0 = node A orchestrator (cuda:1, beside the policy vLLM; judge vLLM on GPU0)
rank1,2 = node B learner (2 GPUs)
per step: rollouts (policy vLLM) -> judge (gpt-oss vLLM) -> trajectories to B
          -> fake train (8B-size grad all_reduce on B) -> weight sync B0 -> A
Env: POLICY_URL JUDGE_URL (rank0 only), N_PARAMS_B, STEPS, N_ROLLOUTS.
"""
import json
import os
import threading
import time
import urllib.request

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
B = float(os.environ.get("N_PARAMS_B", "8"))
STEPS = int(os.environ.get("STEPS", "3"))
NR = int(os.environ.get("N_ROLLOUTS", "64"))
dev = int(os.environ.get("CUDA_DEV", "0"))
torch.cuda.set_device(dev)
dist.init_process_group("nccl", device_id=torch.device("cuda", dev))
gl = dist.new_group(backend="gloo")  # objects (trajectories) over the 100G NIC
learners = dist.new_group([1, 2])
n = int(B * 1e9)
xnode = dist.new_group([0, 1])  # A <-> B0: cross-node pair


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def par(fn, items):
    out = [None] * len(items)

    def w(i):
        out[i] = fn(items[i])
    th = [threading.Thread(target=w, args=(i,)) for i in range(len(items))]
    [t.start() for t in th]
    [t.join() for t in th]
    return out


weights = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
if rank in (0, 1):  # cross-node ZeRO-3 style gather: 2 ranks, one per node
    sh = torch.zeros(n // 2, dtype=torch.bfloat16, device="cuda")
    full = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
    dist.all_gather_into_tensor(full, sh, group=xnode)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(3):
        dist.all_gather_into_tensor(full, sh, group=xnode)
    torch.cuda.synchronize()
    if rank == 0:
        print(f"[zero3 x-node] all_gather {n*2/1e9:.0f}GB over A+B0: "
              f"{(time.time()-t)/3:.2f}s", flush=True)
    del sh, full
dist.barrier()
if rank != 0:
    grads = torch.zeros(n, dtype=torch.bfloat16, device="cuda")
for step in range(STEPS):
    obj = [None]
    t_roll = t_judge = 0.0
    if rank == 0:
        pol, jud = os.environ["POLICY_URL"], os.environ["JUDGE_URL"]
        t = time.time()
        rolls = par(lambda i: post(pol, {
            "model": os.environ["POLICY_MODEL"], "max_tokens": 1024,
            "temperature": 1.0, "messages": [{"role": "user", "content":
            f"Explain a research topic #{i} in detail."}]}), list(range(NR)))
        t_roll = time.time() - t
        t = time.time()
        scores = par(lambda r: post(jud, {
            "model": os.environ["JUDGE_MODEL"], "max_tokens": 256,
            "messages": [{"role": "user", "content":
            "Rate 0-1 the quality of this answer, reply with a number:\n"
            + r["choices"][0]["message"]["content"][:6000]}]}), rolls)
        t_judge = time.time() - t
        toks = sum(r["usage"]["completion_tokens"] for r in rolls)
        obj[0] = [r["choices"][0]["message"]["content"] for r in rolls]
        mb = sum(len(s) for s in obj[0]) / 1e6
        print(f"[step {step}] rollouts {NR} ({toks} tok) {t_roll:.1f}s "
              f"{toks/t_roll:.0f} tok/s | judge {t_judge:.1f}s", flush=True)
    dist.barrier()
    t = time.time()
    dist.broadcast_object_list(obj, src=0, group=gl)
    t_traj = time.time() - t
    if rank == 0:
        print(f"[step {step}] trajectories {mb:.2f}MB A->B: {t_traj:.3f}s", flush=True)
    if rank != 0:
        t = time.time()
        dist.all_reduce(grads, group=learners)  # stand-in for grad sync
        time.sleep(3)                             # stand-in for compute
        torch.cuda.synchronize()
        if rank == 1:
            print(f"[step {step}] fake train (8B grad all_reduce B-local + 3s): "
                  f"{time.time()-t:.1f}s", flush=True)
    dist.barrier()
    t = time.time()
    dist.broadcast(weights, src=1)  # learner rank1 -> A (rank2 also receives)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        dt = time.time() - t
        print(f"[step {step}] weight sync {n*2/1e9:.0f}GB B->A: {dt:.2f}s "
              f"({n*2/1e9/dt:.1f} GB/s) while vLLMs are resident", flush=True)
dist.destroy_process_group()
