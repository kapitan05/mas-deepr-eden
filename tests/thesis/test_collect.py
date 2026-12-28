import json
from pathlib import Path

from mas_deepr_eden.thesis.collect import collect, main


def _w(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _tree(root: Path) -> None:
    gen = root / "gen" / "v2"
    _w(
        gen / "filtered.stats.json",
        {
            "input_questions": 10,
            "kept_questions": 5,
            "input_records": 50,
            "kept_records": 25,
            "input_by_role": {"manager": 10},
            "kept_by_role": {"manager": 5},
            "judge_calls": 7,
            "grading_errors": 0,
        },
    )
    _w(
        gen / "report" / "filter_report.json",
        {
            "aggregate": {
                "by_source": {
                    "musique": {
                        "trajectories": 10,
                        "questions": 10,
                        "kept_questions": 5,
                        "reasons": {"kept": 5, "below_threshold": 5},
                    }
                },
                "reasons": {"kept": 5, "below_threshold": 5},
                "record_rejects": {"unseen_url": {"browser": 2}},
                "kept_methods": {"em_f1": 5},
                "kept_grounding": {"exact": 5},
            }
        },
    )
    _w(
        gen / "run_stats.json",
        {
            "ok": 4,
            "prompt_tokens": 400,
            "completion_tokens": 40,
            "llm_calls": 20,
            "elapsed_s": 3600,
        },
    )
    data = root / "data" / "sft"
    _w(
        data / "dataset_stats.json",
        {
            "excluded_questions": 3,
            "mas_deepr_sft": {"records": 20, "questions": 4, "tokens_total": 999},
            "mas_deepr_sft_val_browser": {"records": 2},
        },
    )
    _w(
        data / "report" / "leakage.json",
        {
            "sets": {
                "frames_full": {
                    "eval_questions": 824,
                    "exact": [],
                    "near": [{"overlap": 0.8}, {"overlap": 0.55}],
                }
            }
        },
    )
    sft = root / "sft" / "r"
    _w(
        sft / "trainer_state.json",
        {
            "global_step": 10,
            "max_steps": 100,
            "log_history": [
                {"step": 5, "epoch": 0.5, "loss": 1.0, "learning_rate": 4e-5},
                {
                    "step": 10,
                    "epoch": 1.0,
                    "eval_mas_deepr_sft_val_browser_loss": 0.7,
                    "eval_mas_deepr_sft_val_manager_loss": 0.5,
                },
            ],
        },
    )
    (sft / "trainer_log.jsonl").write_text(
        json.dumps({"current_steps": 5, "loss": 1.0})
        + "\n"
        + json.dumps({"current_steps": 15, "loss": 0.8, "epoch": 1.5, "throughput": 9})
        + "\n"
    )
    (sft / "train_plan.env").write_text("PLAN_SAVE_STEPS=10\n# c\n")
    _w(sft / "evals" / "step-0" / "metrics.json", {"eval/frames/n": 100})
    _w(
        sft / "evals" / "step-0" / "graded.json",
        {
            "graded/frames/short/acc": 0.12,
            "eval/frames/tools/calls": 200,
            "eval/frames/n": 100,
        },
    )
    tel = sft / "evals" / "step-0" / "gen" / "frames" / "telemetry"
    tel.mkdir(parents=True)
    (tel / "tool_calls.jsonl").write_text(
        "\n".join(json.dumps({"tool_name": t}) for t in ["ws", "ws", "fetch"]) + "\n"
    )
    _w(sft / "evals" / "step-10" / "metrics.json", {"eval/frames/short/acc": 0.3})
    (sft / "evals" / "step-10" / "KEEP").touch()
    (sft / "evals" / "step-20").mkdir()  # exported, not evaluated yet


def test_collect_sections(tmp_path: Path) -> None:
    _tree(tmp_path)
    r = collect(tmp_path, "r", gen="v2", data="sft")
    d = r["data"]
    assert d["funnel"]["questions"] == [10, 5]
    assert d["by_source"][0]["yield"] == 0.5
    assert d["by_source"][0]["reason/below_threshold"] == 5
    assert d["training_set"]["val_rows"] == {"browser": 2}
    assert d["contamination"]["frames_full"]["near_ge_0.75"] == 1
    assert d["teacher"]["last_job"]["questions_per_hour"] == 4.0
    t = r["training"]
    assert [p["step"] for p in t["train_curve"]] == [5, 15]  # log extends state
    assert {p["role"] for p in t["val_curve"]} == {"browser", "manager"}
    assert t["plan"] == {"PLAN_SAVE_STEPS": "10"}
    evals = {e["step"]: e for e in r["evals"]}
    assert set(evals) == {0, 10}  # step-20 has no results yet
    assert evals[0]["label"] == "base" and evals[0]["graded"]
    assert evals[0]["frames_acc"] == 0.12  # graded wins
    assert evals[0]["frames/tool_calls_per_q"] == 2.0
    assert evals[0]["tool_mix"] == {"frames": {"ws": 2, "fetch": 1}}
    assert evals[10]["frames_acc"] == 0.3 and evals[10]["epoch"] == 1.0
    assert evals[10]["label"] == "step 10 (ep 1.00)"


def test_collect_empty_root_and_cli(tmp_path: Path) -> None:
    out = tmp_path / "o.json"
    assert main(["--root", str(tmp_path / "none"), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["data"] == {} and r["training"] == {} and r["evals"] == []
    assert r["final"] == {"base": "base-qwen3-8b-think", "models": {}, "paired": {}}
