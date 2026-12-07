"""Imitate disaggregated GRPO traffic on 2 nodes x 2 GPU (torchrun, world=4).

ranks 0,1 = node A (learner), ranks 2,3 = node B (vLLM).
 1. weight sync : broadcast N-param bf16 tensor rank0 -> all (learner -> vLLM)
 2. zero3 gather: all_gather of a sharded N-param tensor over 4 ranks (cost of
    one ZeRO-3 forward gather when training spans both nodes)
 3. intra-node  : same all_gather over node-local pair (baseline)
Usage: torchrun ... nccl_disagg.py <params_in_billions>
"""
import os
import sys
import time

import torch
import torch.distributed as dist

B = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
n = int(B * 1e9)
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def timed(fn, it: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.time()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return (time.time() - t) / it


w = torch.empty(n, dtype=torch.bfloat16, device="cuda")
dt = timed(lambda: dist.broadcast(w, src=0))
if rank == 0:
    print(f"[sync] {B}B bf16 = {n*2/1e9:.0f}GB broadcast A->B: {dt:.2f}s "
          f"({n*2/1e9/dt:.1f} GB/s)", flush=True)
del w
shard = torch.empty(n // world, dtype=torch.bfloat16, device="cuda")
full = torch.empty(n, dtype=torch.bfloat16, device="cuda")
dt = timed(lambda: dist.all_gather_into_tensor(full, shard))
if rank == 0:
    print(f"[zero3 x-node] all_gather {n*2/1e9:.0f}GB over 4 ranks: {dt:.2f}s "
          f"(per fwd; ~3x per micro-batch fwd+bwd+recompute)", flush=True)
del full
g = dist.new_group([0, 1]) if rank < 2 else dist.new_group([0, 1])
if int(os.environ["LOCAL_WORLD_SIZE"]) == 2 and rank < 2:
    shard2 = torch.empty(n // 2, dtype=torch.bfloat16, device="cuda")
    full2 = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    fn = lambda: dist.all_gather_into_tensor(full2, shard2, group=g)  # noqa: E731
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    dt = (time.time() - t) / 3
    if rank == 0:
        print(f"[zero3 1-node] all_gather {n*2/1e9:.0f}GB over 2 ranks: {dt:.2f}s",
              flush=True)
dist.barrier()
dist.destroy_process_group()
