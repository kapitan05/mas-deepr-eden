"""Cross-node NCCL all_reduce (torchrun). Prints busbw; asserts correctness."""
import os
import time

import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.ones(256 * 1024 * 1024 // 2, device="cuda", dtype=torch.bfloat16)
dist.all_reduce(x)
torch.cuda.synchronize()
assert x[0].item() == world, (x[0].item(), world)
t = time.time()
for _ in range(10):
    dist.all_reduce(x)
torch.cuda.synchronize()
dt = (time.time() - t) / 10
if rank == 0:
    gb = x.numel() * 2 / 1e9
    print(f"world={world} all_reduce 512MB ok, busbw ~{gb*2*(world-1)/world/dt:.1f} GB/s")
dist.destroy_process_group()
