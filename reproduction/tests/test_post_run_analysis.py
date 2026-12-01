import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "reproduction" / "scripts" / "analyze_completed_run.py"


def load_module():
    spec = importlib.util.spec_from_file_location("analyze_completed_run", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_steps_follow_domain_budget():
    module = load_module()

    assert module.checkpoint_steps("dmc_proprio") == [125_000, 250_000, 500_000]
    assert module.checkpoint_steps("dmc_vision") == [250_000, 500_000, 1_000_000]


def test_checkpoint_paths_are_explicit():
    module = load_module()

    paths = module.checkpoint_paths(Path("/tmp/checkpoints"), "dmc_proprio")

    assert paths == [
        Path("/tmp/checkpoints/step_125000.pt"),
        Path("/tmp/checkpoints/step_250000.pt"),
        Path("/tmp/checkpoints/step_500000.pt"),
    ]
