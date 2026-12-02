# DMC Phase 4 Screen Progress

**Updated**: 2026-12-02 13:27 +08:00<br>
**Status**: `RECOVERING / REDUCED_SCOPE / DUAL_GPU_RUNNING`; reduced Gate 4 not reached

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
| process | complete |
| latest observed step | `511,976 / 500,000` |
| final complete eval | step `505,000`, return `953.8377746582031`, 10 episodes |
| milestones captured | `125K`, `250K`, `300K`, `400K`, `500K` |
| monitor | complete |
| post-run analysis | running on GPU 2 |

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

## r2dreamer: Proprio Walker Walk retry

| 字段 | 值 |
|---|---|
| run | `/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/r2-proprio-walker-walk-s0` |
| upstream commit | `becf3387` |
| physical GPU | 3 |
| process | initializing on GPU 3 |
| retry count | `1 / 1` |
| checkpoints | written directly inside the training loop every real target |
| next cell after analysis | `r2-vision-walker-walk-s0` |

## Recovery incidents

### Main Proprio analysis: compiled checkpoint keys

The first post-run analysis attempted at 06:58 stopped when the extractor loaded a
`torch.compile` checkpoint as an uncompiled `Dreamer`. The stored keys contained
`_orig_mod`, while the fresh model did not. Commit `de7accb` normalizes those keys
before loading. A real 125K checkpoint extraction smoke then completed one 500-step
episode successfully.

### r2dreamer attempt 1: no historical checkpoints

The original r2dreamer entry point saved only `latest.pt` after training exited. The
external monitor therefore had no historical weights and incorrectly duplicated the
final weight under early target names. Those names are not valid time-series
checkpoints. The attempt was preserved without deletion at:

- run: `r2-proprio-walker-walk-s0-attempt1-no-historical-checkpoints`
- checkpoints: `.../checkpoints/.../r2-proprio-walker-walk-s0-attempt1-no-historical-checkpoints`

Commit `de7accb` adds a pinned-source checkpoint patch. The r2 training loop now
writes each crossed target directly, records the observed step, writes the final
budget checkpoint only after a normal exit, and emits `checkpoint_capture.json`.
An end-to-end smoke produced real `step_320.pt` and `step_640.pt` files plus a
`COMPLETE` manifest.

The retry uses the same task, seed, budget, environment count and evaluation protocol.
It is the one operationally permitted retry under D5.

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

1. Complete the main Proprio post-run analysis, then start main Vision on GPU 2.
2. Complete and analyze the r2 Proprio retry, then start r2 Vision on GPU 3.
3. Validate all four canonical Walker runs and aggregate the two main formal cells.
4. Produce the reduced final report and result manifest.
