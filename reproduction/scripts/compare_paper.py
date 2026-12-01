#!/usr/bin/env python3
"""Classify reproduced DMC results against frozen paper targets."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def classify_coverage(valid_cells: int, expected_cells: int) -> str:
    return "COMPLETE" if valid_cells == expected_cells else "INVALID_INCOMPLETE_EVAL"


def relative_error(reproduced: float, paper: float) -> float:
    if paper == 0:
        if reproduced == 0:
            return 0.0
        raise ValueError("relative error is undefined for a zero paper target")
    return abs(float(reproduced) - float(paper)) / abs(float(paper))


def classify_implementation_gap(gap: float, seed_std: float) -> str:
    return "INCONCLUSIVE" if abs(gap) < seed_std else "IMPLEMENTATION_DIFFERENCE"


def aggregate_scores(scores: list[float]) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        raise ValueError("scores must not be empty")
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
    }


def aggregate_domain(
    cells: list[dict],
    targets: dict,
    expected_cells: int,
) -> dict:
    valid = [
        cell
        for cell in cells
        if cell.get("status") == "PASS"
        and math.isfinite(float(cell.get("eval_return", float("nan"))))
    ]
    coverage = len(valid) / expected_cells if expected_cells else 0.0
    if len(valid) != expected_cells:
        return {
            "status": classify_coverage(len(valid), expected_cells),
            "coverage": coverage,
            "valid_cells": len(valid),
            "expected_cells": expected_cells,
        }

    grouped: dict[str, list[float]] = {}
    for cell in valid:
        grouped.setdefault(str(cell["task"]), []).append(float(cell["eval_return"]))
    task_summary = {
        task: aggregate_scores(scores) for task, scores in sorted(grouped.items())
    }
    task_names = set(task_summary)
    target_tasks = set(targets["tasks"])
    if task_names != target_tasks:
        return {
            "status": "INVALID_INCOMPLETE_EVAL",
            "coverage": coverage,
            "valid_cells": len(valid),
            "expected_cells": expected_cells,
            "missing_tasks": sorted(target_tasks - task_names),
            "unexpected_tasks": sorted(task_names - target_tasks),
        }

    task_means = [value["mean"] for value in task_summary.values()]
    benchmark_mean = float(np.mean(task_means))
    benchmark_median = float(np.median(task_means))
    mean_relative_error = relative_error(benchmark_mean, float(targets["mean"]))
    median_relative_error = relative_error(
        benchmark_median, float(targets["median"])
    )
    task_matches = {}
    for task, summary in task_summary.items():
        paper = float(targets["tasks"][task])
        task_matches[task] = abs(summary["mean"] - paper) <= max(20.0, 0.15 * paper)
    match_fraction = sum(task_matches.values()) / len(task_matches)
    reproduced = (
        mean_relative_error <= 0.10
        and median_relative_error <= 0.10
        and match_fraction >= 0.80
    )
    return {
        "status": "REPRODUCED" if reproduced else "DATA_MISMATCH",
        "coverage": coverage,
        "valid_cells": len(valid),
        "expected_cells": expected_cells,
        "benchmark_mean": benchmark_mean,
        "benchmark_median": benchmark_median,
        "mean_relative_error": mean_relative_error,
        "median_relative_error": median_relative_error,
        "task_match_fraction": match_fraction,
        "tasks": {
            task: {
                **summary,
                "paper": float(targets["tasks"][task]),
                "match": task_matches[task],
            }
            for task, summary in task_summary.items()
        },
    }


def combine_domain_status(statuses: list[str]) -> str:
    if "FAILED_RUNTIME" in statuses:
        return "FAILED_RUNTIME"
    if "INVALID_INCOMPLETE_EVAL" in statuses:
        return "INVALID_INCOMPLETE_EVAL"
    if statuses and all(status == "REPRODUCED" for status in statuses):
        return "REPRODUCED"
    return "DATA_MISMATCH"


def write_report(
    output: Path,
    domain_results: dict[str, dict],
    overall_status: str,
) -> None:
    lines = [
        "# DreamerV3 DMC Reproduction",
        "",
        f"**Status**: `{overall_status}`",
        "",
        "| domain | status | valid cells | paper mean | reproduced mean | relative error |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for domain, result in domain_results.items():
        lines.append(
            "| {domain} | {status} | {valid}/{expected} | {paper:.3f} | {repro:.3f} | {error:.6f} |".format(
                domain=domain,
                status=result["status"],
                valid=result.get("valid_cells", 0),
                expected=result.get("expected_cells", 0),
                paper=result.get("paper_mean", float("nan")),
                repro=result.get("benchmark_mean", float("nan")),
                error=result.get("mean_relative_error", float("nan")),
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proprio-summary", type=Path, required=True)
    parser.add_argument("--vision-summary", type=Path, required=True)
    parser.add_argument(
        "--targets",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "dmc_paper_targets.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    targets = json.loads(args.targets.read_text())["domains"]
    domain_results = {}
    summaries = {
        "dmc_proprio": json.loads(args.proprio_summary.read_text()),
        "dmc_vision": json.loads(args.vision_summary.read_text()),
    }
    for domain, summary in summaries.items():
        target = targets[domain]
        expected_cells = len(target["tasks"]) * 5
        result = aggregate_domain(
            summary["cells"],
            target,
            expected_cells=expected_cells,
        )
        result["paper_mean"] = float(target["mean"])
        result["paper_median"] = float(target["median"])
        domain_results[domain] = result
    overall_status = combine_domain_status(
        [result["status"] for result in domain_results.values()]
    )
    write_report(args.output, domain_results, overall_status)
    print(json.dumps({"status": overall_status, "domains": domain_results}, indent=2))
    return 0 if overall_status in {"REPRODUCED", "DATA_MISMATCH"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
