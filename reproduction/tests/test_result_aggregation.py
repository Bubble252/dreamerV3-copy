import importlib.util
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "reproduction" / "scripts" / "compare_paper.py"


def load_compare():
    spec = importlib.util.spec_from_file_location("compare_paper", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_cell_is_invalid():
    compare = load_compare()

    assert compare.classify_coverage(89, 90) == "INVALID_INCOMPLETE_EVAL"
    assert compare.classify_coverage(90, 90) == "COMPLETE"


def test_zero_based_relative_error():
    compare = load_compare()

    assert compare.relative_error(880.0, 800.0) == 0.1
    assert compare.relative_error(0.0, 0.0) == 0.0
    with pytest.raises(ValueError):
        compare.relative_error(1.0, 0.0)


def test_seed_noise_marks_inconclusive():
    compare = load_compare()

    assert compare.classify_implementation_gap(0.5, seed_std=1.0) == "INCONCLUSIVE"
    assert (
        compare.classify_implementation_gap(2.0, seed_std=1.0)
        == "IMPLEMENTATION_DIFFERENCE"
    )


def test_task_scores_aggregate_mean_median_and_std():
    compare = load_compare()

    result = compare.aggregate_scores([10.0, 20.0, 30.0])

    assert result["mean"] == 20.0
    assert result["median"] == 20.0
    assert result["std"] == pytest.approx(8.16496580927726)


def test_domain_summary_reproduces_exact_paper_targets():
    compare = load_compare()
    cells = [
        {"task": "dmc_task_a", "seed": 0, "eval_return": 100.0, "status": "PASS"},
        {"task": "dmc_task_a", "seed": 1, "eval_return": 100.0, "status": "PASS"},
        {"task": "dmc_task_b", "seed": 0, "eval_return": 200.0, "status": "PASS"},
        {"task": "dmc_task_b", "seed": 1, "eval_return": 200.0, "status": "PASS"},
    ]
    targets = {
        "mean": 150.0,
        "median": 150.0,
        "tasks": {"dmc_task_a": 100.0, "dmc_task_b": 200.0},
    }

    result = compare.aggregate_domain(cells, targets, expected_cells=4)

    assert result["status"] == "REPRODUCED"
    assert result["coverage"] == 1.0
    assert result["tasks"]["dmc_task_a"]["mean"] == 100.0
    assert result["mean_relative_error"] == 0.0


def test_domain_summary_rejects_incomplete_cells():
    compare = load_compare()
    cells = [
        {"task": "dmc_task_a", "seed": 0, "eval_return": 100.0, "status": "PASS"}
    ]
    targets = {
        "mean": 100.0,
        "median": 100.0,
        "tasks": {"dmc_task_a": 100.0},
    }

    result = compare.aggregate_domain(cells, targets, expected_cells=2)

    assert result["status"] == "INVALID_INCOMPLETE_EVAL"


def test_domain_results_combine_to_one_conclusion():
    compare = load_compare()

    assert compare.combine_domain_status(["REPRODUCED", "REPRODUCED"]) == "REPRODUCED"
    assert compare.combine_domain_status(["REPRODUCED", "DATA_MISMATCH"]) == "DATA_MISMATCH"
    assert (
        compare.combine_domain_status(["REPRODUCED", "INVALID_INCOMPLETE_EVAL"])
        == "INVALID_INCOMPLETE_EVAL"
    )
