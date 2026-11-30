#!/usr/bin/env python3
"""Report and validate the local DreamerV3 reproduction environment."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys


def collect_environment() -> dict[str, object]:
    import gym
    import torch

    report: dict[str, object] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gym": gym.__version__,
        "dm_control": importlib.metadata.version("dm-control"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": None,
    }
    if torch.cuda.is_available():
        report["cuda_device"] = torch.cuda.get_device_name(0)
    return report


def validate_environment(report: dict[str, object]) -> list[str]:
    errors: list[str] = []
    if not str(report["python"]).startswith("3.11."):
        errors.append(f"expected Python 3.11.x, got {report['python']}")
    if str(report["torch"]).split("+")[0] != "2.4.1":
        errors.append(f"expected torch 2.4.1, got {report['torch']}")
    if report["gym"] != "0.22.0":
        errors.append(f"expected Gym 0.22.0, got {report['gym']}")
    if report["dm_control"] != "1.0.9":
        errors.append(f"expected dm_control 1.0.9, got {report['dm_control']}")
    if not report["cuda_available"]:
        errors.append("CUDA is not available")
    return errors


def main() -> int:
    report = collect_environment()
    errors = validate_environment(report)
    print(json.dumps(report, indent=2, sort_keys=True))
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
