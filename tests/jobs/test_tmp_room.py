"""jobs/sft/tmp_room.sh: evict our own HF model caches from node /tmp until a
task's disk need is met; keep models in use and blobs other models share."""

import os
import subprocess
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "jobs/sft/tmp_room.sh"
TEACHER = "QuantTrio/Qwen3-235B-A22B-Thinking-2507-AWQ"
JUDGE = "openai/gpt-oss-120b"


def _model(cache: Path, repo: str, files: dict[str, bytes]) -> dict[str, Path]:
    d = cache / f"models--{repo.replace('/', '--')}"
    snap = d / "snapshots" / "abc"
    snap.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir(exist_ok=True)
    out = {}
    for name, data in files.items():
        blob = blobs / f"h{abs(hash(data))}"
        if not blob.exists():
            blob.write_bytes(data)
        (snap / name).symlink_to(blob)
        out[name] = blob
    return out


def _run(tmp: Path, cache: Path, free: int, need: int, evict: str) -> tuple[int, str]:
    fake = tmp / "free"
    fake.write_text(str(free))
    env = {
        **os.environ,
        "HF_HUB_CACHE": str(cache),
        "FAKE_FREE_GB": str(fake),
        "NEED_GB": str(need),
        "EVICT_HF": evict,
        "GB_BYTES": "1000",
    }
    p = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )
    return p.returncode, p.stdout + p.stderr


def test_enough_room_evicts_nothing(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    t = _model(cache, TEACHER, {"w.safetensors": b"teacher"})
    rc, out = _run(tmp_path, cache, free=300, need=260, evict=TEACHER)
    assert rc == 0, out
    assert t["w.safetensors"].exists()


def test_evicts_in_order_until_enough_and_keeps_shared_blobs(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    shared = b"qwen-vocab"
    t = _model(cache, TEACHER, {"w.safetensors": b"t" * 10, "vocab.json": shared})
    j = _model(cache, JUDGE, {"w.safetensors": b"judge"})
    base = _model(cache, "Qwen/Qwen3-8B", {"vocab.json": shared})
    # fake free 100 -> the teacher frees ~0 GB, so the judge goes too
    rc, out = _run(tmp_path, cache, free=100, need=260, evict=f"{TEACHER} {JUDGE}")
    assert rc == 75, out  # still short: stop
    assert not t["w.safetensors"].exists()
    assert not (cache / "models--QuantTrio--Qwen3-235B-A22B-Thinking-2507-AWQ").exists()
    assert not j["w.safetensors"].exists()
    assert base["vocab.json"].exists()  # shared with Qwen3-8B: kept
    assert (cache / "models--Qwen--Qwen3-8B/snapshots/abc/vocab.json").exists()


def test_stops_evicting_once_enough(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    t = _model(cache, TEACHER, {"w.safetensors": b"x" * 2000})
    j = _model(cache, JUDGE, {"w.safetensors": b"judge"})
    rc, out = _run(tmp_path, cache, free=258, need=260, evict=f"{TEACHER} {JUDGE}")
    assert rc == 0, out
    assert not t["w.safetensors"].exists()
    assert j["w.safetensors"].exists()  # 258 + 2 (GB_BYTES=1000) = 260: judge kept


def test_model_in_use_is_kept(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    t = _model(cache, TEACHER, {"w.safetensors": b"teacher"})
    name = TEACHER.split("/")[1]
    p = subprocess.Popen(["bash", "-c", f"exec -a 'vllm serve {name}' sleep 30"])
    try:
        time.sleep(0.5)
        rc, out = _run(tmp_path, cache, free=100, need=260, evict=TEACHER)
    finally:
        p.kill()
    assert rc == 75, out
    assert "in use" in out
    assert t["w.safetensors"].exists()


def test_no_need_is_a_no_op(tmp_path: Path) -> None:
    cache = tmp_path / "hub"
    t = _model(cache, TEACHER, {"w.safetensors": b"teacher"})
    rc, out = _run(tmp_path, cache, free=1, need=0, evict=TEACHER)
    assert rc == 0, out
    assert t["w.safetensors"].exists()
