#!/usr/bin/env python3
"""Classify reproduced DMC results against frozen paper targets."""

from __future__ import annotations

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
