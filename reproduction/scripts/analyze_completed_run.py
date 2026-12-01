#!/usr/bin/env python3
"""Validate, extract, and analyze one completed DMC screen run."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_STEPS = {
    "dmc_proprio": [125_000, 250_000, 500_000],
    "dmc_vision": [250_000, 500_000, 1_000_000],
}


def checkpoint_steps(domain: str) -> list[int]:
    return list(CHECKPOINT_STEPS[domain])


def checkpoint_paths(checkpoint_dir: Path, domain: str) -> list[Path]:
    return [
        checkpoint_dir / f"step_{step}.pt"
        for step in checkpoint_steps(domain)
    ]


def captured_checkpoint_paths(checkpoint_dir: Path) -> list[Path]:
    paths = []
    for path in checkpoint_dir.glob("step_*.pt"):
        if path.stat().st_size <= 0:
            continue
        try:
            int(path.stem.removeprefix("step_"))
        except ValueError:
            continue
        paths.append(path)
    return sorted(paths, key=lambda path: int(path.stem.removeprefix("step_")))


def run_logged(
    command: list[str],
    *,
    env: dict[str, str],
    log_path: Path,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        subprocess.run(
            command,
            check=True,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def load_validate():
    import importlib.util

    path = REPO_ROOT / "reproduction" / "scripts" / "validate_run.py"
    spec = importlib.util.spec_from_file_location("validate_run", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def append_log(log_path: Path, text: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write(text.rstrip() + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument(
        "--implementation",
        choices=["dreamerv3-torch", "r2dreamer"],
        required=True,
    )
    parser.add_argument(
        "--domain", choices=["dmc_proprio", "dmc_vision"], required=True
    )
    parser.add_argument("--task", default="dmc_walker_walk")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--main-python", type=Path, required=True)
    parser.add_argument("--r2-python", type=Path, required=True)
    parser.add_argument("--r2-root", type=Path, required=True)
    args = parser.parse_args()

    steps = 500_000 if args.domain == "dmc_proprio" else 1_000_000
    required_checkpoints = checkpoint_paths(args.checkpoint_dir, args.domain)
    checkpoints = captured_checkpoint_paths(args.checkpoint_dir)
    missing = [str(path) for path in required_checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing checkpoints: {missing}")
    if not checkpoints:
        raise FileNotFoundError(f"no captured checkpoints in {args.checkpoint_dir}")

    validate = load_validate()
    validation = validate.validate_run(
        run_dir=args.run_dir,
        checkpoint_dir=args.checkpoint_dir,
        expected_steps=steps,
        expected_task=args.task,
        expected_eval_episodes=10,
        checkpoint_policy=(
            "vision_milestones"
            if args.domain == "dmc_vision"
            else "milestones"
        ),
    )
    if validation["status"] != "PASS":
        print(json.dumps(validation, indent=2, sort_keys=True))
        return 1

    representation_root = args.run_dir / "representations"
    representation_root.mkdir(parents=True, exist_ok=True)
    log_path = representation_root / "post_run_analysis.log"
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "MPLBACKEND": "Agg",
            "TORCHDYNAMO_DISABLE": "1",
        }
    )
    manifests = {}
    for checkpoint in checkpoints:
        step = int(checkpoint.stem.removeprefix("step_"))
        output = representation_root / f"step_{step}"
        if output.is_dir() and any(output.glob("episode_*.npz")):
            append_log(log_path, f"reuse existing representation: {output}")
        else:
            if args.implementation == "dreamerv3-torch":
                command = [
                    str(args.main_python),
                    str(REPO_ROOT / "reproduction/scripts/extract_representations.py"),
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output),
                    "--domain",
                    args.domain,
                    "--task",
                    args.task,
                    "--seed",
                    str(args.seed),
                    "--episodes",
                    str(args.episodes),
                    "--device",
                    "cuda:0",
                ]
            else:
                command = [
                    str(args.r2_python),
                    str(
                        REPO_ROOT
                        / "reproduction/scripts/extract_r2dreamer_representations.py"
                    ),
                    "--checkpoint",
                    str(checkpoint),
                    "--output",
                    str(output),
                    "--source-root",
                    str(args.r2_root),
                    "--domain",
                    args.domain,
                    "--task",
                    args.task,
                    "--seed",
                    str(args.seed),
                    "--episodes",
                    str(args.episodes),
                    "--device",
                    "cuda:0",
                ]
            run_logged(command, env=env, log_path=log_path)
        manifest_path = output / "representation_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        manifests[str(step)] = json.loads(manifest_path.read_text())

    aggregate_manifest = {
        "cell_id": args.cell_id,
        "implementation": args.implementation,
        "domain": args.domain,
        "task": args.task,
        "seed": args.seed,
        "episodes_per_checkpoint": args.episodes,
        "checkpoint_manifests": manifests,
        "learning_artifact": True,
        "paper_comparison": False,
    }
    (representation_root / "representation_manifest.json").write_text(
        json.dumps(aggregate_manifest, indent=2, sort_keys=True) + "\n"
    )
    run_logged(
        [
            str(args.main_python),
            str(REPO_ROOT / "reproduction/scripts/analyze_representations.py"),
            "--root",
            str(representation_root),
            "--metrics-jsonl",
            str(args.run_dir / "metrics.jsonl"),
        ],
        env=env,
        log_path=log_path,
    )
    summary = {
        "status": "PASS",
        "validation": validation,
        "representation_root": str(representation_root),
        "checkpoint_steps": [
            int(path.stem.removeprefix("step_")) for path in checkpoints
        ],
        "episodes_per_checkpoint": args.episodes,
    }
    (args.run_dir / "post_run_analysis.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
