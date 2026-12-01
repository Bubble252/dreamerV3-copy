#!/usr/bin/env python3
"""Validate completed DMC screen runs and write small manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
SCREEN_CONFIG = REPO_ROOT / "reproduction" / "configs" / "r2dreamer_comparison_screen.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def nonfinite_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(nonfinite_count(item) for item in value.values())
    if isinstance(value, list):
        return sum(nonfinite_count(item) for item in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(not math.isfinite(float(value)))
    return 0


def eval_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    main = [row for row in records if "eval_return" in row]
    r2 = [row for row in records if "episode/eval_score" in row]
    rows = main or r2
    if not rows:
        return {}
    last = rows[-1]
    return {
        "last_eval_return": float(last.get("eval_return", last.get("episode/eval_score"))),
        "last_eval_length": float(
            last.get("eval_length", last.get("episode/eval_length", 0.0))
        ),
        "last_eval_episodes": float(last["eval_episodes"]) if "eval_episodes" in last else None,
        "eval_record_count": len(rows),
    }


def required_checkpoints(checkpoint_dir: Path, policy: str) -> list[Path]:
    if policy == "milestones":
        names = ("step_125000.pt", "step_250000.pt", "step_500000.pt")
    elif policy == "vision_milestones":
        names = ("step_250000.pt", "step_500000.pt", "step_1000000.pt")
    else:
        return []
    return [checkpoint_dir / name for name in names]


def validate_run(
    *,
    run_dir: Path,
    checkpoint_dir: Path,
    expected_steps: int,
    expected_task: str,
    expected_eval_episodes: int,
    checkpoint_policy: str,
    step_tolerance: int = 512,
) -> dict[str, Any]:
    records = read_jsonl(run_dir / "metrics.jsonl")
    result: dict[str, Any] = {
        "run_dir": str(run_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "expected_steps": expected_steps,
        "expected_task": expected_task,
        "checkpoint_policy": checkpoint_policy,
    }
    if not records:
        return {**result, "status": "INVALID_MISSING_METRICS"}
    nonfinite = sum(nonfinite_count(row) for row in records)
    if nonfinite:
        return {**result, "status": "INVALID_NONFINITE_METRICS", "nonfinite": nonfinite}

    summary = eval_summary(records)
    if not summary:
        return {**result, "status": "INVALID_INCOMPLETE_EVAL"}
    observed_episodes = summary["last_eval_episodes"]
    if observed_episodes is not None and observed_episodes < expected_eval_episodes:
        return {
            **result,
            **summary,
            "status": "INVALID_INCOMPLETE_EVAL",
            "expected_eval_episodes": expected_eval_episodes,
        }

    last_step = max(int(row.get("step", 0)) for row in records)
    min_step = expected_steps - step_tolerance
    if last_step < min_step:
        return {
            **result,
            **summary,
            "last_step": last_step,
            "status": "INVALID_SHORT_BUDGET",
        }

    latest = run_dir / "latest.pt"
    if not latest.is_file() or latest.stat().st_size <= 0:
        return {**result, **summary, "last_step": last_step, "status": "INVALID_MISSING_CHECKPOINT"}

    checkpoints = required_checkpoints(checkpoint_dir, checkpoint_policy)
    missing = [str(path) for path in checkpoints if not path.is_file()]
    if missing:
        return {
            **result,
            **summary,
            "last_step": last_step,
            "missing_checkpoints": missing,
            "status": "INVALID_MISSING_CHECKPOINT",
        }

    captured = checkpoints or [latest]
    return {
        **result,
        **summary,
        "last_step": last_step,
        "checkpoint_count": len(captured),
        "latest_sha256": sha256(latest),
        "checkpoint_sha256": {
            path.name: sha256(path) for path in captured
        },
        "status": "PASS",
    }


def load_cells(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    config = json.loads(path.read_text())
    return config, {cell["cell_id"]: cell for cell in config["cells"]}


def write_manifest(path: Path, record: dict[str, Any]) -> None:
    from ruamel.yaml import YAML

    path.parent.mkdir(parents=True, exist_ok=True)
    YAML().dump(record, path)


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(item.get("status") == "PASS" for item in records)
    return {
        "total": len(records),
        "passed": passed,
        "status": "PASS" if len(records) == 8 and passed == 8 else "INVALID_INCOMPLETE_EVAL",
        "runs": [
            {
                "cell_id": item.get("cell_id"),
                "implementation": item.get("implementation"),
                "domain": item.get("domain"),
                "task": item.get("task"),
                "status": item.get("status"),
                "last_step": item.get("last_step"),
                "last_eval_return": item.get("last_eval_return"),
                "checkpoint_count": item.get("checkpoint_count"),
            }
            for item in records
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", type=Path)
    group.add_argument("--run-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--manifest-root", type=Path)
    parser.add_argument("--matrix", type=Path, default=SCREEN_CONFIG)
    parser.add_argument("--expected-task", action="append", default=[])
    parser.add_argument("--expected-seed", type=int, default=0)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()

    _, cells = load_cells(args.matrix)
    run_dirs = [args.run_dir] if args.run_dir else sorted(
        path for path in args.run_root.iterdir() if path.is_dir()
    )
    records = []
    for run_dir in run_dirs:
        cell = cells.get(run_dir.name)
        if cell is None:
            continue
        if args.expected_task and cell["task"] not in args.expected_task:
            continue
        if args.checkpoint_root is None:
            parser.error("--checkpoint-root is required")
        domain = cell["domain"]
        policy = cell["checkpoint_policy"]
        if policy == "milestones" and domain == "dmc_vision":
            policy = "vision_milestones"
        protocol = json.loads(args.matrix.read_text())["protocol"][domain]
        record = validate_run(
            run_dir=run_dir,
            checkpoint_dir=args.checkpoint_root / run_dir.name,
            expected_steps=int(protocol["steps"]),
            expected_task=cell["task"],
            expected_eval_episodes=int(protocol["eval_episode_num"]),
            checkpoint_policy=policy,
        )
        record.update(
            {
                "cell_id": run_dir.name,
                "implementation": cell["implementation"],
                "domain": domain,
                "task": cell["task"],
                "seed": args.expected_seed,
                "source_commit": (
                    "6ef8646d807cd10ce0c88e10a7e943211e7fc44c"
                    if cell["implementation"] == "dreamerv3-torch"
                    else "becf3387a495e5291d2fc7af94763bebc2f9afef"
                ),
            }
        )
        records.append(record)
        if args.manifest_root is not None:
            write_manifest(args.manifest_root / f"{run_dir.name}.yaml", record)

    print(json.dumps(records, indent=2, sort_keys=True))
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(summarize_records(records), indent=2, sort_keys=True) + "\n"
        )
    return 0 if records and all(item["status"] == "PASS" for item in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
