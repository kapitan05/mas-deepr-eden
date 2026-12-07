"""TRL GRPO, vllm_mode=server: vLLM on GPU0 (trl vllm-serve), trainer on GPU1.
Tests: TRL+vLLM 0.34 weight sync into a running vLLM, 3 real GRPO steps."""
import os

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

port = int(os.environ["VLLM_PORT"])
ds = Dataset.from_list([{"prompt": f"Write a short sentence about topic {i}."}
                        for i in range(32)])


def reward_len(completions: list[str], **_: object) -> list[float]:
    return [-abs(len(c) - 80) / 80 for c in completions]


cfg = GRPOConfig(
    output_dir=os.environ["OUT"], max_steps=3, per_device_train_batch_size=4,
    num_generations=4, max_completion_length=64, learning_rate=1e-6, bf16=True,
    use_vllm=True, vllm_mode="server", vllm_server_host="127.0.0.1",
    vllm_server_port=port, report_to="none", logging_steps=1, save_strategy="no",
)
tr = GRPOTrainer(model="Qwen/Qwen3-0.6B", reward_funcs=reward_len, args=cfg,
                 train_dataset=ds)
tr.train()
print("GRPO_SMOKE_OK", flush=True)
