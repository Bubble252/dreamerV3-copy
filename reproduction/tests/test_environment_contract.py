import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER_PATH = REPO_ROOT / "reproduction" / "scripts" / "check_environment.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_environment", CHECKER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_required_packages_import():
    import dm_control
    import gym
    import torch

    assert dm_control is not None
    assert gym is not None
    assert torch is not None


def test_expected_versions():
    import gym
    import torch

    assert torch.__version__.split("+")[0] == "2.4.1"
    assert gym.__version__ == "0.22.0"


def test_environment_report_has_required_fields():
    checker = load_checker()
    report = checker.collect_environment()

    assert report["python"].startswith("3.11.")
    assert report["torch"].split("+")[0] == "2.4.1"
    assert report["gym"] == "0.22.0"
    assert report["dm_control"] == "1.0.9"
    assert report["cuda_available"] is True
