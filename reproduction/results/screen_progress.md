# DMC Phase 4 Screen Progress

**Updated**: 2026-12-01 13:33 +08:00<br>
**Status**: `RUNNING / REDUCED_SCOPE`; reduced Gate 4 not reached

Scope: [reduced 1-seed matrix](../configs/dmc_reduced_matrix.json). The full 190-run
matrix is not active under this profile.

## Main implementation: Proprio Walker Walk

| 字段 | 值 |
|---|---|
| run | `/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/main-proprio-walker-walk-s0` |
| upstream commit | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` |
| harness commit at launch | `902c84b0c9c64ffa570fdd9fc34d4586479a6639` |
| `configs.yaml` SHA-256 | `6ddfa13ed0f0329a7dd079a01c80ac5eca3cca2238ee01c5f6b2bf3b13762779` |
| physical GPU | 2 |
| process | alive |
| latest observed step | `55,016 / 500,000` |
| latest complete eval | step `54,984`, return `459.6328948974609`, 10 episodes |
| latest training episodes | 16-env batch at step `31,976`, finite |
| milestones captured | none yet |
| monitor | alive; exits when trainer exits |
| next screen queue | alive; waits for GPU 2 to be fully free |

Evaluation history:

| step | eval return | eval length | episodes |
|---:|---:|---:|---:|
| 5,000 | 24.6529 | 500 | 10 |
| 14,984 | 158.0833 | 500 | 10 |
| 25,000 | 338.2229 | 500 | 10 |
| 34,984 | 391.3257 | 500 | 10 |
| 54,984 | 459.6329 | 500 | 10 |

## Resources

Only physical GPU 2 is exclusively available to this reproduction. The other seven GPUs
have active processes owned by other users. The screen queue therefore remains serial
unless additional GPU capacity is explicitly assigned.

## DMC preflight

The full frozen matrix was instantiated successfully before formal launch:

- 20 unique tasks across the 18 Proprio and 20 Vision task lists;
- all task constructors loaded;
- all action spaces were finite;
- all rendered observations were `64x64x3 uint8`;
- one zero-action step completed for every task.

Evidence: `reproduction/results/dmc_task_probe.json`.

## Invalid attempts

- `main-proprio-walker-walk-s0-attempt1-cuda-leak`: stopped after physical GPU 0
  context leakage. Not eligible for Gate 4.
- `r2-proprio-walker-walk-s0-attempt1-overlap`: stopped after concurrent launch on
  GPU 2. Not eligible for Gate 4.

## Next

1. Capture `125K`, `250K`, and `500K` checkpoints when reached.
2. Validate the completed Walker run and add its YAML manifest.
3. Continue the remaining three Walker screens after GPU 2 is released.
4. Run 6 Proprio + 6 Vision representative tasks with seed 0.
5. Stop at reduced Gate 4 to report coverage and seed-0 results.
