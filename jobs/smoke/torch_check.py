"""Check torch sees Blackwell (sm_120) and runs a bf16 matmul."""

import time

import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("arch_list", torch.cuda.get_arch_list())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(3):
    a @ a  # warmup (cuBLAS init)
torch.cuda.synchronize()
t = time.time()
for _ in range(20):
    a @ a
torch.cuda.synchronize()
dt = time.time() - t
print(f"bf16 matmul TFLOPS ~{20 * 2 * 8192**3 / dt / 1e12:.0f}")
q = torch.randn(1, 32, 4096, 128, device="cuda", dtype=torch.bfloat16)
out = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
print("sdpa ok", tuple(out.shape))
