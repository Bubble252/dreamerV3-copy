#!/usr/bin/env python3
"""Checkpoint helpers called from the pinned r2dreamer training loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def crossed_targets(
    previous_step: int,
    current_step: int,
    targets: list[int],
) -> list[int]:
    return sorted(
        target
        for target in targets
        if previous_step < target <= current_step
    )


def final_target_on_exit(
    pending_targets: list[int],
    budget: int,
) -> int | None:
    if budget in pending_targets:
        return budget
    return None


def save_r2_checkpoint(
    *,
    agent: Any,
    training_tools: Any,
    checkpoint_path: Path,
    requested_step: int,
    observed_step: int,
) -> dict[str, Any]:
    import torch

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    items_to_save = {
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": training_tools.recursively_collect_optim_state_dict(
            agent
        ),
    }
    torch.save(items_to_save, temporary)
    temporary.replace(checkpoint_path)
    return {
        "path": str(checkpoint_path),
        "requested_step": requested_step,
        "observed_step": observed_step,
    }
