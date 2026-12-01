# Phase 4 Resource Blocker

**Date**: 2026-12-01<br>
**Status**: `BLOCKED_ON_EXTERNAL_GPU_CAPACITY`

## Current evidence

- Main Proprio Walker Walk is running normally on physical GPU 2.
- Latest complete evaluation: step `34,984`, return `391.3257`, 10 episodes.
- Latest observed logger step: about `35K / 500K`.
- Measured training rate: about `9.76 FPS` after compilation.
- The checkpoint monitor and queue are alive.
- The other seven GPUs have active compute processes owned by other users.
- Working tree and the remote branch are synchronized and clean.

## Capacity estimate

At the current rate:

- one 500K Proprio run: about `14.2` GPU-hours;
- one 1M Vision run: about `28.5` GPU-hours;
- remaining eight-cell screen: about `171` GPU-hours, or about `7.1` days serially;
- formal 90 Proprio + 100 Vision runs: about `4,127` GPU-hours;
- formal wall time with all eight GPUs: about `21.5` days, before failures/retries.

These estimates are engineering estimates, not paper results.

## Why work is blocked

The project contract forbids using GPUs that are obviously occupied by other users.
Only GPU 2 is exclusively free. Adding more screen runs on occupied GPUs would violate
that rule and risk other users' jobs.

Formal launch also requires explicit user approval after the Gate 4 report. That report
cannot be completed without the remaining seven screen runs.

## Safe continuation if capacity becomes available

1. Assign one exclusive GPU per remaining screen run.
2. Start from the latest committed harness.
3. Preserve all existing run and checkpoint directories.
4. Validate all eight cells and report the Gate 4 resource estimate.
5. Request separate approval before the 190-run formal matrix.

GPU 2 continues running the current attempt while this blocker is awaiting user input.
