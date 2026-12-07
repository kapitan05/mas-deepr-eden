"""Which torch.distributed rendezvous works here? tcp(libuv) / tcp(no libuv) / file."""
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

variant, rank, world = sys.argv[1], int(sys.argv[2]), 2
addr, rdv = os.environ["MASTER_ADDR"], os.environ["RDV"]
host = os.environ["MASTER_HOST"]
if variant == "host_libuv":
    init = f"tcp://{host}:29603"
elif variant == "host_nolibuv":
    init = f"tcp://{host}:29604?use_libuv=0"
elif variant == "tcp_nolibuv":
    init = f"tcp://{addr}:29601?use_libuv=0"
elif variant == "tcp_libuv":
    init = f"tcp://{addr}:29602"
else:
    init = f"file://{rdv}/filestore-{os.environ['TAG']}"
dist.init_process_group("nccl", init_method=init, rank=rank, world_size=world,
                        timeout=timedelta(seconds=90),
                        device_id=torch.device("cuda", 0))
x = torch.ones(64 * 1024 * 1024, device="cuda")
dist.all_reduce(x)
torch.cuda.synchronize()
print(f"RESULT {variant} rank{rank} OK sum={x[0].item()}", flush=True)
dist.destroy_process_group()
