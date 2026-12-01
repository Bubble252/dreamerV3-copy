# DMC Phase 4 Screen Progress

**Updated**: 2026-12-01 21:57 +08:00<br>
**Status**: `RUNNING / REDUCED_SCOPE / DUAL_GPU_RUNNING`; reduced Gate 4 not reached

Scope: [reduced Walker-only matrix](../configs/dmc_reduced_matrix.json). The two main
Walker screens are also the two reduced formal cells; their role is
`screen_and_formal`. No duplicate formal training will be launched.

## Main implementation: Proprio Walker Walk

| 字段 | 值 |
|---|---|
| run | `/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/main-proprio-walker-walk-s0` |
| upstream commit | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` |
| harness commit at launch | `902c84b0c9c64ffa570fdd9fc34d4586479a6639` |
| `configs.yaml` SHA-256 | `6ddfa13ed0f0329a7dd079a01c80ac5eca3cca2238ee01c5f6b2bf3b13762779` |
| physical GPU | 2 |
| process | alive |
| latest observed step | `315,016 / 500,000` |
| latest complete eval | step `314,984`, return `928.8784545898437`, 10 episodes |
| latest training episodes | 16-env batch at step `314,984`, finite |
| milestones captured | `125K`, `250K`, `300K`（250K 实际观测为 274,984） |
| monitor | alive; exits when trainer exits |
| screen queue | alive; dual-GPU lanes, preserving both active trainers |

`step_125000.pt` SHA-256:
`61a2ce3299001990fcffa16c9784d6fe01586de0e4103efeb4c6b79fdbebf072`.

`step_250000.pt` SHA-256:
`5bbb3e9f960ff4a91f9bccf3c32276bcd571dec27dfd79dbc65a6f71cb850658`.

The earlier monitor only accepted steps near the target, so it missed the 250K crossing.
The fixed monitor now saves every 100K and records any pre-monitor misses explicitly.
For this run, 100K/200K were already missed; 300K onward use the new grid.

Evaluation history:

| step | eval return | eval length | episodes |
|---:|---:|---:|---:|
| 5,000 | 24.6529 | 500 | 10 |
| 14,984 | 158.0833 | 500 | 10 |
| 25,000 | 338.2229 | 500 | 10 |
| 34,984 | 391.3257 | 500 | 10 |
| 54,984 | 459.6329 | 500 | 10 |
| 94,984 | 884.0112 | 500 | 10 |
| 125,000 | 624.4088 | 500 | 10 |
| 165,000 | 932.7842 | 500 | 10 |
| 214,984 | 897.8379 | 500 | 10 |
| 245,000 | 939.4846 | 500 | 10 |
| 274,984 | 928.1820 | 500 | 10 |

## r2dreamer: Proprio Walker Walk

| 字段 | 值 |
|---|---|
| run | `/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/r2-proprio-walker-walk-s0` |
| upstream commit | `becf3387` |
| physical GPU | 3 |
| process | alive |
| trainer PID | `1291230` |
| checkpoint monitor PID | `1298726` |
| next cell after analysis | `r2-vision-walker-walk-s0` |

## Resources

The user initially assigned one RTX 4090 and later raised the limit to two. Physical
GPU 2 remains dedicated to the running main Proprio cell and then the main Vision
cell. Physical GPU 3 is reserved for the r2dreamer Proprio and Vision cells. Each run
still has exclusive use of its assigned GPU. The two-lane estimate for the remaining
three runs is about 1.8 days of wall-clock time.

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

1. Capture `400K` and `500K` checkpoints when reached.
2. Validate the completed Walker run and add its YAML manifest.
3. Complete and analyze the remaining three Walker screens on the audited two-GPU lanes.
4. Aggregate the two main Walker cells and produce the reduced final report.
