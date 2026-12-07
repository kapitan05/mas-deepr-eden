"""Cross-node NCCL check: all_reduce, then broadcast bandwidth from node 0."""

import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def main() -> None:
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl",
        init_method=f"file://{os.environ['STORE']}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=600),
    )
    x = torch.ones(1, device="cuda")
    dist.all_reduce(x)
    print(f"RESULT rank{rank}/{world} all_reduce={x.item():.0f}", flush=True)
    buf = torch.zeros(1 << 30, dtype=torch.uint8, device="cuda")
    dist.broadcast(buf, 0)  # warm up
    torch.cuda.synchronize()
    dist.barrier()
    n = 8
    start = time.perf_counter()
    for _ in range(n):
        dist.broadcast(buf, 0)
    torch.cuda.synchronize()
    dist.barrier()
    gbs = n * buf.numel() / (time.perf_counter() - start) / 1e9
    print(
        f"RESULT rank{rank} broadcast {gbs:.2f} GB/s, 16GB={16 / gbs:.1f}s", flush=True
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
