#!/usr/bin/env python3
"""Probe every frozen DMC task name, action space, and 64x64 render."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX = REPO_ROOT / "reproduction" / "configs" / "dmc_dual_domain_matrix.json"


def task_spec(name: str) -> tuple[str, str]:
    if not name.startswith("dmc_"):
        raise ValueError(f"not a DMC task name: {name}")
    domain, task = name.removeprefix("dmc_").split("_", 1)
    if domain == "cup":
        domain = "ball_in_cup"
    return domain, task


def probe_task(name: str, seed: int = 0) -> dict[str, Any]:
    from dm_control import suite

    domain, task = task_spec(name)
    env = suite.load(domain, task, task_kwargs={"random": seed})
    time_step = env.reset()
    image = env.physics.render(64, 64, camera_id=2 if domain == "quadruped" else 0)
    action_spec = env.action_spec()
    action = np.zeros(action_spec.shape, dtype=np.float64)
    next_step = env.step(action)
    return {
        "repository_name": name,
        "suite_domain": domain,
        "suite_task": task,
        "observation_keys": sorted(time_step.observation),
        "action_shape": list(action_spec.shape),
        "action_finite": bool(
            np.isfinite(action_spec.minimum).all()
            and np.isfinite(action_spec.maximum).all()
        ),
        "image_shape": list(image.shape),
        "image_dtype": str(image.dtype),
        "image_mean": float(image.mean()),
        "step_reward_finite": bool(
            next_step.reward is None or np.isfinite(next_step.reward)
        ),
    }


def unique_tasks(matrix: dict[str, Any]) -> list[str]:
    tasks = set()
    for domain in ("dmc_proprio", "dmc_vision"):
        tasks.update(matrix["domains"][domain]["tasks"])
    return sorted(tasks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    records = []
    failures = []
    for name in unique_tasks(matrix):
        try:
            records.append(probe_task(name))
        except Exception as error:
            failures.append({"task": name, "error": repr(error)})
    result = {
        "status": "PASS" if not failures else "FAIL",
        "task_count": len(records),
        "failures": failures,
        "tasks": records,
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
