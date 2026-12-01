import copy
import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = REPO_ROOT / "reproduction" / "scripts" / "check_matrix.py"
PROBE_PATH = REPO_ROOT / "reproduction" / "scripts" / "probe_dmc_tasks.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_matrix", CHECKER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_probe():
    spec = importlib.util.spec_from_file_location("probe_dmc_tasks", PROBE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_formal_matrix_uses_paper_protocol():
    checker = load_checker()
    matrix = checker.load_formal_matrix()

    assert matrix["screen_seed"] == 0
    assert matrix["formal_seeds"] == [0, 1, 2, 3, 4]
    assert matrix["envs"] == 16
    assert matrix["eval_episode_num"] == 10
    assert matrix["domains"]["dmc_proprio"]["steps"] == 500_000
    assert matrix["domains"]["dmc_proprio"]["action_repeat"] == 2
    assert matrix["domains"]["dmc_vision"]["steps"] == 1_000_000
    assert matrix["domains"]["dmc_vision"]["action_repeat"] == 2
    assert len(matrix["domains"]["dmc_proprio"]["tasks"]) == 18
    assert len(matrix["domains"]["dmc_vision"]["tasks"]) == 20


def test_ball_in_cup_uses_repository_task_name():
    checker = load_checker()
    proprio = checker.load_formal_matrix()["domains"]["dmc_proprio"]["tasks"]

    assert "dmc_cup_catch" in proprio
    assert "dmc_ball_in_cup_catch" not in proprio


def test_paper_targets_cover_every_matrix_task():
    checker = load_checker()
    matrix = checker.load_formal_matrix()
    targets = checker.load_paper_targets()

    for domain in ("dmc_proprio", "dmc_vision"):
        assert set(targets["domains"][domain]["tasks"]) == set(
            matrix["domains"][domain]["tasks"]
        )


def test_key_paper_targets_match_published_tables():
    checker = load_checker()
    targets = checker.load_paper_targets()["domains"]

    assert targets["dmc_proprio"]["mean"] == 871
    assert targets["dmc_proprio"]["median"] == 754
    assert targets["dmc_proprio"]["tasks"]["dmc_walker_walk"] == 936
    assert targets["dmc_proprio"]["tasks"]["dmc_cheetah_run"] == 614
    assert targets["dmc_vision"]["mean"] == 861
    assert targets["dmc_vision"]["median"] == 786
    assert targets["dmc_vision"]["tasks"]["dmc_walker_walk"] == 961
    assert targets["dmc_vision"]["tasks"]["dmc_cheetah_run"] == 836


def test_validator_rejects_wrong_env_count():
    checker = load_checker()
    matrix = copy.deepcopy(checker.load_formal_matrix())
    targets = checker.load_paper_targets()
    matrix["envs"] = 4

    errors = checker.validate_configuration(matrix, targets)

    assert any("envs" in error for error in errors)


def test_validator_rejects_duplicate_tasks():
    checker = load_checker()
    matrix = copy.deepcopy(checker.load_formal_matrix())
    targets = checker.load_paper_targets()
    tasks = matrix["domains"]["dmc_proprio"]["tasks"]
    tasks[-1] = tasks[0]

    errors = checker.validate_configuration(matrix, targets)

    assert any("duplicate" in error for error in errors)


def test_probe_maps_repository_task_names_to_mujoco_suite():
    probe = load_probe()

    assert probe.task_spec("dmc_walker_walk") == ("walker", "walk")
    assert probe.task_spec("dmc_cup_catch") == ("ball_in_cup", "catch")
    assert probe.task_spec("dmc_cartpole_balance_sparse") == (
        "cartpole",
        "balance_sparse",
    )
