import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REDUCED_PATH = REPO_ROOT / "reproduction" / "configs" / "dmc_reduced_matrix.json"
TARGETS_PATH = REPO_ROOT / "reproduction" / "configs" / "dmc_paper_targets.json"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_reduced_profile_has_two_formal_cells():
    matrix = load_json(REDUCED_PATH)

    assert matrix["profile"] == "REDUCED_1SEED"
    assert matrix["seeds"] == [0]
    assert matrix["envs"] == 16
    assert matrix["eval_episode_num"] == 10
    assert matrix["domains"]["dmc_proprio"]["tasks"] == ["dmc_walker_walk"]
    assert matrix["domains"]["dmc_vision"]["tasks"] == ["dmc_walker_walk"]
    assert (
        len(matrix["domains"]["dmc_proprio"]["tasks"])
        + len(matrix["domains"]["dmc_vision"]["tasks"])
    ) * len(matrix["seeds"]) == 2


def test_reduced_tasks_exist_in_frozen_paper_targets():
    matrix = load_json(REDUCED_PATH)
    targets = load_json(TARGETS_PATH)["domains"]

    for domain in ("dmc_proprio", "dmc_vision"):
        assert set(matrix["domains"][domain]["tasks"]).issubset(
            set(targets[domain]["tasks"])
        )


def test_reduced_screen_keeps_only_four_walker_cells():
    matrix = load_json(REDUCED_PATH)
    cells = matrix["screen_cells"]

    assert len(cells) == 4
    assert {cell["task"] for cell in cells} == {"dmc_walker_walk"}
    assert {cell["implementation"] for cell in cells} == {
        "dreamerv3-torch",
        "r2dreamer",
    }
    assert {cell["domain"] for cell in cells} == {"dmc_proprio", "dmc_vision"}


def test_reduced_formal_reuses_two_main_walker_screens():
    matrix = load_json(REDUCED_PATH)
    formal_cells = matrix["formal_cells"]

    assert matrix["formal_run_policy"] == "REUSE_MAIN_SCREEN"
    assert {cell["cell_id"] for cell in formal_cells} == {
        "main-proprio-walker-walk-s0",
        "main-vision-walker-walk-s0",
    }
    assert all(cell["run_role"] == "screen_and_formal" for cell in formal_cells)


def test_reduced_screen_auto_finalizes_after_complete_coverage():
    matrix = load_json(REDUCED_PATH)

    assert matrix["post_screen_policy"] == "AUTO_VALIDATE_AND_REPORT"


def test_reduced_artifacts_require_explicit_cleanup_approval():
    matrix = load_json(REDUCED_PATH)

    assert matrix["retention_policy"] == "KEEP_UNTIL_USER_APPROVAL"


def test_reduced_failure_policy_is_explicit():
    matrix = load_json(REDUCED_PATH)

    assert matrix["failure_policy"]["same_config_retries"] == 1
    assert matrix["failure_policy"]["retry_policy"] == "MISSING_CELLS_ONLY"
    assert matrix["failure_policy"]["stall_after_seconds"] == 3600
    assert matrix["failure_policy"]["autoresearch_after_gate_failures"] == 2


def test_reduced_walker_acceptance_thresholds_are_fixed():
    matrix = load_json(REDUCED_PATH)
    thresholds = matrix["acceptance"]

    assert thresholds["relative_tolerance"] == 0.15
    assert thresholds["absolute_tolerance"] == 20
    assert thresholds["minimum_scores"] == {
        "dmc_proprio": 795.6,
        "dmc_vision": 816.85,
    }


def test_reduced_repository_push_policy_targets_user_copy():
    matrix = load_json(REDUCED_PATH)
    policy = matrix["git_policy"]

    assert policy["remote"] == "github"
    assert policy["repository"] == "https://github.com/Bubble252/dreamerV3-copy"
    assert policy["branch"] == "repro/dreamerv3-dmc"
    assert policy["push_to_origin"] is False


def test_reduced_representation_scope_is_walker_only():
    matrix = load_json(REDUCED_PATH)

    assert matrix["representation_scope"] == ["dmc_walker_walk"]
    assert matrix["include_cheetah_representation"] is False


def test_reduced_profile_allows_unattended_serial_execution():
    matrix = load_json(REDUCED_PATH)
    policy = matrix["unattended_run_policy"]

    assert policy["enabled"] is True
    assert policy["serial_single_gpu"] is True
    assert policy["continue_after_each_run"] is True
    assert policy["max_wall_seconds"] == 345600


def test_reduced_profile_saves_checkpoint_every_hundred_k():
    matrix = load_json(REDUCED_PATH)

    assert matrix["checkpoint_interval_steps"] == 100000


def test_reduced_runs_are_analyzed_before_next_run():
    matrix = load_json(REDUCED_PATH)
    policy = matrix["post_run_analysis"]

    assert policy["enabled"] is True
    assert policy["episodes"] == 10
    assert policy["checkpoint_policy"] == "ALL_CAPTURED_CHECKPOINTS"
    assert policy["hard_invalid_stops_queue"] is True
    assert policy["soft_learning_findings_continue"] is True
