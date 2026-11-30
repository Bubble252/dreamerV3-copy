#!/usr/bin/env python3
"""Validate the frozen DreamerV3 DMC task matrix and paper targets."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX = REPO_ROOT / "reproduction" / "configs" / "dmc_dual_domain_matrix.json"
DEFAULT_TARGETS = REPO_ROOT / "reproduction" / "configs" / "dmc_paper_targets.json"
EXPECTED_TASK_COUNTS = {"dmc_proprio": 18, "dmc_vision": 20}
EXPECTED_STEPS = {"dmc_proprio": 500_000, "dmc_vision": 1_000_000}


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_formal_matrix() -> dict[str, Any]:
    return load_json(DEFAULT_MATRIX)


def load_paper_targets() -> dict[str, Any]:
    return load_json(DEFAULT_TARGETS)


def validate_configuration(
    matrix: dict[str, Any], targets: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if matrix.get("screen_seed") != 0:
        errors.append("screen_seed must be 0")
    if matrix.get("formal_seeds") != [0, 1, 2, 3, 4]:
        errors.append("formal_seeds must be [0, 1, 2, 3, 4]")
    if matrix.get("envs") != 16:
        errors.append("formal envs must be 16")
    if matrix.get("eval_episode_num") != 10:
        errors.append("eval_episode_num must be 10")

    domains = matrix.get("domains", {})
    target_domains = targets.get("domains", {})
    for domain, expected_count in EXPECTED_TASK_COUNTS.items():
        config = domains.get(domain, {})
        tasks = config.get("tasks", [])
        if len(tasks) != expected_count:
            errors.append(f"{domain} must contain {expected_count} tasks")
        if len(tasks) != len(set(tasks)):
            errors.append(f"{domain} contains duplicate tasks")
        if not all(isinstance(task, str) and task.startswith("dmc_") for task in tasks):
            errors.append(f"{domain} task names must start with 'dmc_'")
        if "dmc_ball_in_cup_catch" in tasks:
            errors.append(f"{domain} uses invalid task dmc_ball_in_cup_catch")
        if "dmc_cup_catch" not in tasks:
            errors.append(f"{domain} is missing dmc_cup_catch")
        if config.get("steps") != EXPECTED_STEPS[domain]:
            errors.append(f"{domain} steps must be {EXPECTED_STEPS[domain]}")
        if config.get("action_repeat") != 2:
            errors.append(f"{domain} action_repeat must be 2")

        paper_tasks = target_domains.get(domain, {}).get("tasks", {})
        if set(tasks) != set(paper_tasks):
            errors.append(f"{domain} task coverage differs from paper targets")
        for task, score in paper_tasks.items():
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                errors.append(f"{domain}/{task} paper target must be finite")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    args = parser.parse_args()

    matrix = load_json(args.matrix)
    targets = load_json(args.targets)
    errors = validate_configuration(matrix, targets)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(
        json.dumps(
            {
                "status": "PASS",
                "envs": matrix["envs"],
                "formal_seeds": matrix["formal_seeds"],
                "tasks": {
                    domain: len(matrix["domains"][domain]["tasks"])
                    for domain in EXPECTED_TASK_COUNTS
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
