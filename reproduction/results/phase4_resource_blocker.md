# Phase 4 Resource Blocker

**Date**: 2026-12-01<br>
**Status**: `RESOLVED_SCOPE_CHANGED_TO_REDUCED_1SEED`

## Current evidence

- Main Proprio Walker Walk is running normally on physical GPU 2.
- Latest complete evaluation: step `34,984`, return `391.3257`, 10 episodes.
- Latest observed logger step: about `35K / 500K`.
- Measured training rate: about `9.76 FPS` after compilation.
- The checkpoint monitor and queue are alive.
- The other seven GPUs have active compute processes owned by other users.
- Working tree and the remote branch are synchronized and clean.

## Capacity estimate

The user selected the reduced 1-seed profile after reviewing these full-matrix costs:

- one 500K Proprio run: about `14.2` GPU-hours;
- one 1M Vision run: about `28.5` GPU-hours;
- remaining eight-cell screen: about `171` GPU-hours, or about `7.1` days serially;
- formal 90 Proprio + 100 Vision runs: about `4,127` GPU-hours;
- formal wall time with all eight GPUs: about `21.5` days, before failures/retries.

Reduced profile estimate:

- 4 Walker screens: about `85.7` GPU-hours;
- 12 representative formal runs: about `257` GPU-hours;
- reduced total: about `343` GPU-hours;
- with 4 GPUs: about `3.6` days;
- with 8 GPUs: about `1.8` days;
- with only GPU 2: about `14.3` days.

These estimates are engineering estimates, not paper results.

## Why work is blocked

The project contract forbids using GPUs that are obviously occupied by other users.
Only GPU 2 is exclusively free. Adding more screen runs on occupied GPUs would violate
that rule and risk other users' jobs.

The user resolved the scope blocker by choosing the reduced matrix. Formal launch still
requires explicit approval after the reduced Gate 4 report.

## Safe continuation if capacity becomes available

1. Finish the remaining three Walker screens.
2. Validate all four Walker cells.
3. Request approval for 12 representative seed-0 formal runs.

GPU 2 continues running the current attempt while this blocker is awaiting user input.
