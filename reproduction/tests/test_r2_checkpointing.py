import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "reproduction" / "scripts" / "r2_checkpointing.py"


def load_module():
    spec = importlib.util.spec_from_file_location("r2_checkpointing", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_crossed_targets_returns_only_the_targets_passed_this_iteration():
    module = load_module()

    assert module.crossed_targets(
        previous_step=99_952,
        current_step=103_976,
        targets=[100_000, 125_000],
    ) == [100_000]


def test_final_target_is_saved_only_on_normal_training_exit():
    module = load_module()

    assert module.final_target_on_exit(
        pending_targets=[125_000, 250_000, 500_000],
        budget=500_000,
    ) == 500_000
    assert module.final_target_on_exit(
        pending_targets=[125_000, 250_000],
        budget=500_000,
    ) is None


def test_save_r2_checkpoint_writes_real_agent_and_optimizer_state(tmp_path):
    import torch

    module = load_module()

    class Agent:
        def state_dict(self):
            return {"model.weight": torch.tensor([1.0, 2.0])}

    class TrainingTools:
        @staticmethod
        def recursively_collect_optim_state_dict(agent):
            return {"optimizer": {"state": {}, "param_groups": []}}

    checkpoint = tmp_path / "step_100000.pt"
    capture = module.save_r2_checkpoint(
        agent=Agent(),
        training_tools=TrainingTools,
        checkpoint_path=checkpoint,
        requested_step=100_000,
        observed_step=103_976,
    )
    loaded = torch.load(checkpoint, map_location="cpu")

    assert loaded["agent_state_dict"]["model.weight"].tolist() == [1.0, 2.0]
    assert loaded["optims_state_dict"] == {
        "optimizer": {"state": {}, "param_groups": []}
    }
    assert capture == {
        "path": str(checkpoint),
        "requested_step": 100_000,
        "observed_step": 103_976,
    }
