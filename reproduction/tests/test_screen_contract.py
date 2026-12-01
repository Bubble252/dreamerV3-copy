import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "reproduction" / "configs" / "r2dreamer_comparison_screen.json"
SCRIPT_PATH = REPO_ROOT / "reproduction" / "scripts" / "validate_run.py"


def load_validator():
    spec = importlib.util.spec_from_file_location("validate_run", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_metrics(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    )


def test_screen_config_has_eight_fixed_cells():
    config = json.loads(CONFIG_PATH.read_text())
    implementations = {item["name"]: item for item in config["implementations"]}

    assert len(config["cells"]) == 8
    assert implementations["r2dreamer"]["rep_loss"] == "dreamer"
    assert config["protocol"]["dmc_proprio"]["steps"] == 500_000
    assert config["protocol"]["dmc_vision"]["steps"] == 1_000_000
    assert {cell["task"] for cell in config["cells"]} == {
        "dmc_walker_walk",
        "dmc_cheetah_run",
    }


def test_validate_main_walker_run_with_complete_milestones(tmp_path):
    validator = load_validator()
    run_dir = tmp_path / "run"
    checkpoint_dir = tmp_path / "checkpoints"
    run_dir.mkdir()
    checkpoint_dir.mkdir()
    (run_dir / "latest.pt").write_bytes(b"checkpoint")
    write_metrics(
        run_dir / "metrics.jsonl",
        [
            {"step": 500_000, "eval_return": 100.0, "eval_length": 1000.0, "eval_episodes": 10.0},
            {"step": 510_000, "train_return": 120.0, "train_length": 1000.0},
        ],
    )
    for step in (125_000, 250_000, 500_000):
        (checkpoint_dir / f"step_{step}.pt").write_bytes(b"checkpoint")

    result = validator.validate_run(
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        expected_steps=500_000,
        expected_task="dmc_walker_walk",
        expected_eval_episodes=10,
        checkpoint_policy="milestones",
    )

    assert result["status"] == "PASS"
    assert result["last_eval_return"] == 100.0
    assert result["checkpoint_count"] == 3


def test_validate_rejects_nonfinite_metrics(tmp_path):
    validator = load_validator()
    path = tmp_path / "metrics.jsonl"
    write_metrics(
        path,
        [{"step": 10, "eval_return": float("nan"), "eval_episodes": 10.0}],
    )

    result = validator.validate_run(
        run_dir=tmp_path,
        checkpoint_dir=tmp_path,
        expected_steps=10,
        expected_task="dmc_walker_walk",
        expected_eval_episodes=10,
        checkpoint_policy="milestones",
    )

    assert result["status"] == "INVALID_NONFINITE_METRICS"


def test_validate_rejects_incomplete_evaluation(tmp_path):
    validator = load_validator()
    run_dir = tmp_path / "run"
    checkpoint_dir = tmp_path / "checkpoints"
    run_dir.mkdir()
    checkpoint_dir.mkdir()
    (run_dir / "latest.pt").write_bytes(b"checkpoint")
    write_metrics(
        run_dir / "metrics.jsonl",
        [{"step": 500_000, "eval_return": 10.0, "eval_episodes": 9.0}],
    )
    for step in (125_000, 250_000, 500_000):
        (checkpoint_dir / f"step_{step}.pt").write_bytes(b"checkpoint")

    result = validator.validate_run(
        run_dir=run_dir,
        checkpoint_dir=checkpoint_dir,
        expected_steps=500_000,
        expected_task="dmc_walker_walk",
        expected_eval_episodes=10,
        checkpoint_policy="milestones",
    )

    assert result["status"] == "INVALID_INCOMPLETE_EVAL"


def test_screen_summary_requires_all_eight_passes():
    validator = load_validator()
    records = [
        {"cell_id": f"cell-{index}", "status": "PASS"}
        for index in range(7)
    ] + [{"cell_id": "cell-7", "status": "INVALID_MISSING_CHECKPOINT"}]

    summary = validator.summarize_records(records)

    assert summary["total"] == 8
    assert summary["passed"] == 7
    assert summary["status"] == "INVALID_INCOMPLETE_EVAL"
