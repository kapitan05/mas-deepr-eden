"""2-GPU NCCL all_reduce: correctness + bus bandwidth."""

import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    x = torch.ones(256 * 1024 * 1024 // 2, device="cuda", dtype=torch.bfloat16)
    dist.all_reduce(x)
    torch.cuda.synchronize()
    assert x[0].item() == world
    t = time.time()
    for _ in range(10):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.time() - t) / 10
    if rank == 0:
        gb = x.numel() * 2 / 1e9
        print(
            f"all_reduce 512MB ok, busbw ~{gb * 2 * (world - 1) / world / dt:.1f} GB/s"
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(worker, args=(2,), nprocs=2)
