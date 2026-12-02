import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import helmert
from scipy.special import softmax


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "reproduction" / "scripts"
CONFIG_PATH = REPO_ROOT / "reproduction" / "configs" / "diagnostics.json"
RESULT_MANIFEST_PATH = (
    REPO_ROOT
    / "reproduction"
    / "results"
    / "representations"
    / "representation_manifest.json"
)
R2_RESULT_MANIFEST_PATH = RESULT_MANIFEST_PATH.with_name(
    "r2_smoke_interface_manifest.json"
)
R2_VISION_MANIFEST_PATH = RESULT_MANIFEST_PATH.with_name(
    "r2_vision_smoke_interface_manifest.json"
)
RESULT_PACKAGE_ROOT = RESULT_MANIFEST_PATH.parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_capture():
    return load_module("capture", SCRIPTS / "capture_milestone_checkpoints.py")


def load_analyze():
    return load_module("analyze", SCRIPTS / "analyze_representations.py")


def load_extract():
    return load_module("extract", SCRIPTS / "extract_representations.py")


def test_checkpoint_milestones_match_domain():
    capture = load_capture()

    assert capture.milestones("dmc_proprio") == [125_000, 250_000, 500_000]
    assert capture.milestones("dmc_vision") == [250_000, 500_000, 1_000_000]


def test_checkpoint_targets_include_hundred_k_grid():
    capture = load_capture()

    assert capture.checkpoint_targets(
        "dmc_proprio", interval_steps=100_000
    ) == [100_000, 125_000, 200_000, 250_000, 300_000, 400_000, 500_000]
    assert capture.checkpoint_targets(
        "dmc_vision", interval_steps=100_000
    ) == [
        100_000,
        200_000,
        250_000,
        300_000,
        400_000,
        500_000,
        600_000,
        700_000,
        800_000,
        900_000,
        1_000_000,
    ]


def test_checkpoint_capture_only_accepts_milestones():
    capture = load_capture()

    assert capture.should_copy(125_000, [125_000, 250_000, 500_000]) is True
    assert capture.should_copy(123_000, [125_000, 250_000, 500_000]) is False


def test_checkpoint_capture_allows_step_quantization_tolerance():
    capture = load_capture()

    assert capture.should_copy(124_928, [125_000], tolerance=128) is True
    assert capture.should_copy(124_999, [125_000], tolerance=0) is False
    assert (
        capture.should_copy(
            254_984,
            [250_000],
            tolerance=128,
            max_overshoot=8_192,
        )
        is True
    )


def test_checkpoint_capture_rejects_a_late_checkpoint_as_an_earlier_target():
    capture = load_capture()

    assert (
        capture.should_copy(
            497_120,
            [100_000],
            tolerance=128,
            max_overshoot=8_192,
        )
        is False
    )


def test_checkpoint_monitor_can_use_latest_for_normal_final_exit():
    capture = load_capture()

    assert capture.final_target_on_exit(497_120, [500_000]) == 500_000
    assert capture.final_target_on_exit(300_000, [500_000]) is None


def test_checkpoint_monitor_can_detect_live_process():
    capture = load_capture()

    assert capture.pid_alive(os.getpid()) is True
    assert capture.pid_alive(2_147_483_647) is False


def test_extract_normalizes_torch_compile_wrapper_keys():
    extract = load_extract()
    marker = object()
    state_dict = {
        "_wm._orig_mod.encoder.weight": marker,
        "_task_behavior._orig_mod._world_model.dynamics.W": "value",
        "_expl_behavior.actor.weight": "plain",
    }

    normalized = extract.normalize_compiled_state_dict(state_dict)

    assert normalized == {
        "_wm.encoder.weight": marker,
        "_task_behavior._world_model.dynamics.W": "value",
        "_expl_behavior.actor.weight": "plain",
    }


def test_diagnostics_protocol_is_fixed():
    config = json.loads(CONFIG_PATH.read_text())

    assert config["episodes"] == 10
    assert config["context_steps"] == 5
    assert config["open_loop_horizons"] == [1, 5, 15, 45]
    assert config["action_sensitivity_deltas"] == [-0.5, 0.5]
    assert config["tasks"]["dmc_walker_walk"]["milestones"] == "domain"
    assert config["tasks"]["dmc_cheetah_run"]["milestones"] == "final"


def test_effective_rank_uses_singular_value_entropy():
    analyze = load_analyze()
    features = helmert(9, full=True)[:, 1:]

    assert np.isclose(analyze.effective_rank(features), 8.0, atol=0.02)
    assert analyze.effective_rank(np.ones((16, 8), dtype=np.float32)) == 0.0


def test_effective_rank_rejects_empty_matrix():
    analyze = load_analyze()

    assert analyze.effective_rank(np.empty((0, 8))) is None


def test_categorical_stats_reports_code_usage_and_dead_fraction():
    analyze = load_analyze()
    logits = np.zeros((2, 2, 4), dtype=np.float32)
    logits[:, :, 0] = 20.0

    stats = analyze.categorical_stats(logits)

    assert stats["usage"].shape == (2, 4)
    assert stats["dead_fraction"] == 0.75
    assert stats["entropy"].shape == (2,)


def test_calibration_bins_report_prediction_and_target_means():
    analyze = load_analyze()

    rows = analyze.calibration_bins(
        np.array([0.0, 0.2, 0.8, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        bins=2,
    )

    assert [row["count"] for row in rows] == [2, 2]
    assert [row["prediction_mean"] for row in rows] == [0.1, 0.9]
    assert [row["target_mean"] for row in rows] == [0.0, 1.0]


def test_raw_episode_array_contract_is_explicit():
    config = json.loads(CONFIG_PATH.read_text())
    arrays = config["raw_arrays"]

    assert arrays["post.logit"]["shape"] == ["T", 32, 32]
    assert arrays["feat"]["shape"] == ["T", 1536]
    assert arrays["action"]["shape"] == ["T", "A"]
    assert arrays["value"]["dtype"] == "float32"


def test_representation_manifest_records_smoke_array_shapes_and_dtype():
    manifest = json.loads(RESULT_MANIFEST_PATH.read_text())

    assert manifest["arrays"]["post.logit"]["shape"] == [500, 32, 32]
    assert manifest["arrays"]["post.stoch"]["shape"] == [500, 1024]
    assert manifest["arrays"]["deter"]["shape"] == [500, 512]
    assert manifest["arrays"]["feat"]["shape"] == [500, 1536]
    assert manifest["arrays"]["feat"]["dtype"] == "float32"
    assert manifest["learning_artifact"] is True
    assert manifest["paper_comparison"] is False


def test_r2_manifest_records_implementation_specific_shapes():
    manifest = json.loads(R2_RESULT_MANIFEST_PATH.read_text())

    assert manifest["implementation"] == "r2dreamer"
    assert manifest["arrays"]["post.logit"]["shape"] == [3, 32, 16]
    assert manifest["arrays"]["post.stoch"]["shape"] == [3, 512]
    assert manifest["arrays"]["deter"]["shape"] == [3, 2048]
    assert manifest["arrays"]["feat"]["shape"] == [3, 2560]
    assert manifest["paper_comparison"] is False


def test_r2_vision_manifest_records_image_and_open_loop_contracts():
    manifest = json.loads(R2_VISION_MANIFEST_PATH.read_text())

    assert manifest["domain"] == "dmc_vision"
    assert manifest["arrays"]["observation_image"]["shape"] == [20, 64, 64, 3]
    assert manifest["arrays"]["observation_image"]["dtype"] == "uint8"
    assert manifest["arrays"]["reconstruction_image"]["dtype"] == "float32"
    assert manifest["arrays"]["open_loop_mse_by_horizon"]["shape"] == [4]
    assert manifest["paper_comparison"] is False


def test_tracked_representation_packages_have_entrypoints():
    for package in ("main_smoke", "r2_proprio_smoke", "r2_vision_smoke"):
        root = RESULT_PACKAGE_ROOT / package
        assert (root / "index.html").is_file()
        assert (root / "metrics.csv").is_file()
        assert (root / "representation_manifest.json").is_file()
        assert (root / "plots" / "feature_pca.png").is_file()


def test_episode_recorder_returns_numpy_arrays_and_metadata():
    extract = load_extract()
    recorder = extract.EpisodeRecorder(["post.logit", "action", "value"])
    recorder.append("post.logit", np.zeros((2, 4), dtype=np.float32))
    recorder.append("action", np.ones((2, 3), dtype=np.float32))
    recorder.append("value", np.full((2,), 2.0, dtype=np.float32))

    arrays = recorder.finalize()

    assert arrays["post.logit"].shape == (1, 2, 4)
    assert arrays["action"].dtype == np.float32
    assert arrays["value"].tolist() == [[2.0, 2.0]]


def test_prepare_array_flattens_stochastic_state_to_contract_shape():
    extract = load_extract()
    value = np.zeros((2, 32, 32), dtype=np.float32)

    prepared = extract.prepare_array("post.stoch", value)

    assert prepared.shape == (2, 1024)
    assert prepared.dtype == np.float32


def test_analysis_writes_learning_package_deliverables(tmp_path):
    analyze = load_analyze()
    steps = 6
    logits = np.zeros((steps, 32, 32), dtype=np.float32)
    logits[:, :, 0] = 2.0
    probabilities = softmax(logits, axis=-1)
    arrays = {
        "post.logit": logits,
        "post.prob": probabilities,
        "post.stoch": np.random.default_rng(0).normal(size=(steps, 1024)).astype(np.float32),
        "prior.logit": logits,
        "prior.prob": probabilities,
        "prior.stoch": np.random.default_rng(1).normal(size=(steps, 1024)).astype(np.float32),
        "deter": np.random.default_rng(2).normal(size=(steps, 512)).astype(np.float32),
        "feat": np.random.default_rng(3).normal(size=(steps, 1536)).astype(np.float32),
        "action": np.linspace(-1, 1, steps * 3, dtype=np.float32).reshape(steps, 3),
        "action_logprob": np.linspace(-1, 0, steps, dtype=np.float32),
        "reward": np.linspace(0, 1, steps, dtype=np.float32),
        "discount": np.ones(steps, dtype=np.float32),
        "reward_pred": np.linspace(0.1, 0.9, steps, dtype=np.float32),
        "continuation_pred": np.full(steps, 0.9, dtype=np.float32),
        "value": np.linspace(0, 2, steps, dtype=np.float32),
        "is_first": np.array([True] + [False] * (steps - 1)),
        "is_last": np.array([False] * (steps - 1) + [True]),
        "is_terminal": np.zeros(steps, dtype=bool),
        "action_sensitivity_feature": np.zeros((steps, 3, 2), dtype=np.float32),
        "action_sensitivity_reward": np.zeros((steps, 3, 2), dtype=np.float32),
        "action_sensitivity_value": np.zeros((steps, 3, 2), dtype=np.float32),
        "open_loop_reward_mse_by_horizon": np.zeros(4, dtype=np.float32),
        "posterior_prior_kl_by_horizon": np.zeros(4, dtype=np.float32),
    }
    record = {
        "path": tmp_path / "episode_00.npz",
        "arrays": arrays,
        "metadata": {
            "episode": 0,
            "steps": steps,
            "task": "dmc_walker_walk",
            "domain": "dmc_proprio",
        },
    }
    (tmp_path / "representation_manifest.json").write_text(
        json.dumps(
            {
                "arrays": {
                    "feat": {"shape": [steps, 1536], "dtype": "float32"},
                },
                "checkpoint": "synthetic.pt",
                "implementation": "synthetic",
            }
        )
    )

    manifest = analyze.write_outputs(tmp_path, [record])

    assert (tmp_path / "metrics.csv").is_file()
    assert (tmp_path / "calibration.csv").is_file()
    assert (tmp_path / "checkpoint_metric_heatmap.csv").is_file()
    assert (tmp_path / "latent_dimension_stats.csv").is_file()
    assert (tmp_path / "representation_report.md").is_file()
    assert (tmp_path / "representation_report.html").is_file()
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "plots" / "latent_norms.png").is_file()
    assert (tmp_path / "plots" / "code_usage.png").is_file()
    assert (tmp_path / "plots" / "prediction_curves.png").is_file()
    assert (tmp_path / "plots" / "calibration.png").is_file()
    assert (tmp_path / "plots" / "action_curves.png").is_file()
    assert (tmp_path / "plots" / "action_sensitivity.png").is_file()
    assert (tmp_path / "plots" / "open_loop_horizons.png").is_file()
    assert manifest["arrays"]["feat"]["shape"] == [steps, 1536]
    assert manifest["checkpoint"] == "synthetic.pt"
    persisted = json.loads((tmp_path / "representation_manifest.json").read_text())
    assert persisted["arrays"]["feat"]["dtype"] == "float32"
    assert manifest["paper_comparison"] is False


def test_training_metrics_are_aggregated_without_reimplementation(tmp_path):
    analyze = load_analyze()
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 100, "model_loss": 2.0, "kl": 1.0, "fps": 10.0}),
                json.dumps({"step": 200, "model_loss": 1.0, "kl": 0.5, "fps": 12.0}),
            ]
        )
        + "\n"
    )

    manifest = analyze.write_training_metrics(tmp_path, metrics_path)

    assert (tmp_path / "training_metrics.csv").is_file()
    assert (tmp_path / "plots" / "training_health.png").is_file()
    assert manifest["rows"] == 2
    assert "model_loss" in manifest["columns"]
