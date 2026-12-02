#!/usr/bin/env python3
"""Capture checkpoint milestones without changing the training loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any


MILESTONES = {
    "dmc_proprio": [125_000, 250_000, 500_000],
    "dmc_vision": [250_000, 500_000, 1_000_000],
}


def milestones(domain: str) -> list[int]:
    return list(MILESTONES[domain])


def checkpoint_targets(domain: str, interval_steps: int = 0) -> list[int]:
    targets = set(milestones(domain))
    if interval_steps > 0:
        final_step = max(targets)
        targets.update(range(interval_steps, final_step + 1, interval_steps))
    return sorted(targets)


def should_copy(
    step: int,
    expected_steps: list[int],
    tolerance: int = 0,
    max_overshoot: int = 0,
) -> bool:
    return any(
        target - tolerance <= step <= target + max_overshoot
        for target in expected_steps
    )


def final_target_on_exit(
    observed_step: int,
    pending_targets: list[int],
    tolerance: int = 4_096,
) -> int | None:
    if not pending_targets:
        return None
    target = pending_targets[-1]
    if observed_step >= target - tolerance:
        return target
    return None


def checkpoint_name(step: int) -> str:
    return f"step_{step}.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_metric_steps(path: Path) -> list[int]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(int(json.loads(line)["step"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return records


def copy_checkpoint(source: Path, destination: Path) -> dict[str, Any]:
    if source.stat().st_size <= 0:
        raise ValueError(f"empty checkpoint: {source}")
    if destination.exists():
        source_hash = sha256(source)
        destination_hash = sha256(destination)
        if source_hash != destination_hash:
            raise FileExistsError(f"refusing to overwrite {destination}")
        return {
            "path": str(destination),
            "sha256": destination_hash,
            "copied": False,
        }

    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    return {
        "path": str(destination),
        "sha256": sha256(destination),
        "copied": True,
    }


def monitor(
    run_dir: Path,
    domain: str,
    output_root: Path,
    poll_seconds: float,
    timeout_seconds: int,
    tolerance_steps: int,
    max_overshoot_steps: int,
    final_exit_tolerance_steps: int,
    watch_pid: int | None,
    interval_steps: int,
) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.jsonl"
    checkpoint_path = run_dir / "latest.pt"
    output_root.mkdir(parents=True, exist_ok=True)
    requested = checkpoint_targets(domain, interval_steps)
    initial_observed = max(read_metric_steps(metrics_path), default=0)
    pending = []
    existing = []
    missed = []
    for target in requested:
        destination = output_root / checkpoint_name(target)
        if destination.is_file() and destination.stat().st_size > 0:
            existing.append(
                {
                    "path": str(destination),
                    "requested_step": target,
                    "sha256": sha256(destination),
                }
            )
        elif initial_observed > target + tolerance_steps:
            missed.append(
                {
                    "requested_step": target,
                    "observed_step_at_monitor_start": initial_observed,
                }
            )
        else:
            pending.append(target)
    state: dict[str, Any] = {
        "domain": domain,
        "run_dir": str(run_dir),
        "requested_milestones": requested,
        "captured": [],
        "existing": existing,
        "missed_before_monitor_start": missed,
        "status": "RUNNING",
    }
    deadline = time.monotonic() + timeout_seconds

    trainer_exited = False
    while pending and time.monotonic() < deadline:
        steps = read_metric_steps(metrics_path)
        observed = max(steps, default=0)
        if observed and checkpoint_path.is_file():
            target = pending[0]
            if observed > target + max_overshoot_steps:
                missed.append(
                    {
                        "requested_step": target,
                        "observed_step": observed,
                        "reason": "crossed_after_capture_window",
                    }
                )
                pending.pop(0)
                continue
            if should_copy(
                observed,
                [target],
                tolerance_steps,
                max_overshoot_steps,
            ):
                result = copy_checkpoint(
                    checkpoint_path, output_root / checkpoint_name(target)
                )
                result["requested_step"] = target
                result["observed_step"] = observed
                state["captured"].append(result)
                pending.pop(0)
        if watch_pid is not None and not pid_alive(watch_pid):
            trainer_exited = True
            break
        time.sleep(poll_seconds)

    if trainer_exited and pending and checkpoint_path.is_file():
        steps = read_metric_steps(metrics_path)
        observed = max(steps, default=0)
        final_target = final_target_on_exit(
            observed,
            pending,
            final_exit_tolerance_steps,
        )
        if final_target is not None:
            for target in pending[:-1]:
                missed.append(
                    {
                        "requested_step": target,
                        "observed_step": observed,
                        "reason": "no_checkpoint_before_training_exit",
                    }
                )
            result = copy_checkpoint(
                checkpoint_path,
                output_root / checkpoint_name(final_target),
            )
            result["requested_step"] = final_target
            result["observed_step"] = observed
            result["copied_on_normal_exit"] = True
            state["captured"].append(result)
            pending = []

    state["pending_milestones"] = pending
    state["status"] = (
        "COMPLETE"
        if not pending
        else "TRAINER_EXITED"
        if trainer_exited
        else "TIMEOUT"
    )
    (output_root / "checkpoint_capture.json").write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n"
    )
    return state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--domain", choices=sorted(MILESTONES), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=int, default=28_800)
    parser.add_argument("--tolerance-steps", type=int, default=0)
    parser.add_argument("--max-overshoot-steps", type=int, default=8_192)
    parser.add_argument("--final-exit-tolerance-steps", type=int, default=4_096)
    parser.add_argument("--watch-pid", type=int)
    parser.add_argument("--interval-steps", type=int, default=0)
    args = parser.parse_args()

    state = monitor(
        args.run_dir,
        args.domain,
        args.output_root,
        args.poll_seconds,
        args.timeout_seconds,
        args.tolerance_steps,
        args.max_overshoot_steps,
        args.final_exit_tolerance_steps,
        args.watch_pid,
        args.interval_steps,
    )
    print(json.dumps(state, indent=2, sort_keys=True))
    return 0 if state["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
