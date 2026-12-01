# DMC Phase 4 Screen Progress

**Updated**: 2026-12-01 13:31 +08:00<br>
**Status**: `RUNNING`; Gate 4 not reached

## Main implementation: Proprio Walker Walk

| 字段 | 值 |
|---|---|
| run | `/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/main-proprio-walker-walk-s0` |
| physical GPU | 2 |
| process | alive |
| latest observed step | `34,984 / 500,000` |
| latest complete eval | step `25,000`, return `338.22293243408205`, 10 episodes |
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

## Resources

Only physical GPU 2 is exclusively available to this reproduction. The other seven GPUs
have active processes owned by other users. The screen queue therefore remains serial
unless additional GPU capacity is explicitly assigned.

## Invalid attempts

- `main-proprio-walker-walk-s0-attempt1-cuda-leak`: stopped after physical GPU 0
  context leakage. Not eligible for Gate 4.
- `r2-proprio-walker-walk-s0-attempt1-overlap`: stopped after concurrent launch on
  GPU 2. Not eligible for Gate 4.

## Next

1. Capture `125K`, `250K`, and `500K` checkpoints when reached.
2. Validate the completed Walker run and add its YAML manifest.
3. Continue queued r2/Cheetah/Vision screen cells after GPU 2 is released.
4. Stop at Gate 4 to report 8-run coverage and formal GPU-hour estimate.
