# REPRO-DREAMERV3-DMC-REDUCED-1SEED：DMC 代表任务单 seed 复现

**日期**：2026-12-01<br>
**状态**：`IN_PROGRESS`<br>
**父 Goal**：`REPRO-DREAMERV3-DMC-P3P6`<br>
**结果文档**：`reproduction/results/repro_dreamerv3_dmc_reduced_result_20261201.md`

## 1. 目标

在保留 8×4090 工程链路和全部关键诊断的前提下，把计算量压到可执行范围：

- 只比较主实现与 r2dreamer 的 Walker Walk 1-seed screen；
- 只对每域 6 个代表任务做主实现 1-seed formal；
- 保留 Walker 25%/50%/100% checkpoint 表征分析；
- 用明确标签 `REDUCED_REPRODUCED` 或 `REDUCED_DATA_MISMATCH` 报告结果。

本 Goal 是缩小复现，不是论文 Table 11/12 的严格复现，不覆盖全部 18/20 任务，
也没有 5-seed 标准差。

## 2. 选择 B 的原因

完整矩阵是 `18×5 + 20×5 = 190` 个 formal run。在当前约 9.7 FPS 的单卡上，
screen 加 formal 需要数月；即使 8 张 GPU 全可用，formal 也预计约 21 天。

B 把总运行数从 198 降到 16，预计总 GPU 时间从约 4,300 小时降到约 342 小时。

## 3. 冻结任务

主实现 formal，每域 1 个 seed：

| Domain | Tasks |
|---|---|
| Proprio | `dmc_acrobot_swingup`, `dmc_cup_catch`, `dmc_cheetah_run`, `dmc_finger_spin`, `dmc_hopper_hop`, `dmc_walker_walk` |
| Vision | `dmc_acrobot_swingup`, `dmc_cup_catch`, `dmc_cheetah_run`, `dmc_hopper_hop`, `dmc_quadruped_run`, `dmc_walker_walk` |

Walker comparison screen：

| Cell | Implementation | Domain |
|---|---|---|
| `main-proprio-walker-walk-s0` | `dreamerv3-torch` | Proprio |
| `main-vision-walker-walk-s0` | `dreamerv3-torch` | Vision |
| `r2-proprio-walker-walk-s0` | `r2dreamer@becf3387` | Proprio |
| `r2-vision-walker-walk-s0` | `r2dreamer@becf3387` | Vision |

## 4. Research Contract

```yaml
autoresearch:
  required: true
  triggers:
    - gate_fail_twice
    - no_metric_movement_after_3_fixes
    - heldout_collapse
    - seed_noise_ambiguous
  ledger: research/LEDGER.jsonl
  blockers_dir: research/blockers/
  reading_dir: research/paper_reading/
  max_outer_loops: 3
  check_command: python3 /home/bubble/水下机器人/scripts/check_research_ledger.py --goal REPRO-DREAMERV3-DMC-REDUCED-1SEED --goal-doc docs/goals/repro_dreamerv3_dmc_reduced_1seed_20261201.md --strict
```

## 5. 判定

- 12/12 formal cells 有效、有限；
- 4/4 Walker screen 有完整评价和 milestone；
- 每任务允许误差：`abs(reproduced - paper) <= max(20, 0.15 * paper)`；
- 至少 5/6 任务通过；
- 子集 mean 和 median 相对误差均不超过 10%；
- 全部满足：`REDUCED_REPRODUCED`；
- 覆盖完整但阈值不满足：`REDUCED_DATA_MISMATCH`；
- 缺 cell 或非有限：`INVALID_INCOMPLETE_EVAL`；
- 入口/环境崩溃：`FAILED_RUNTIME`。

主实现与 r2dreamer 只有 seed 0，不能估计 seed 标准差；实现差异默认标为
`INCONCLUSIVE_NO_SEED_VARIANCE`，除非差异远大于训练/评价波动并写明证据。

## 6. 执行计划

### Task R1：冻结 reduced matrix

- [ ] 创建 `reproduction/configs/dmc_reduced_matrix.json`
- [ ] 创建 contract tests
- [ ] 运行矩阵 checker 和 pytest
- [ ] `git add` 上述文件，执行 `git diff --cached --check`
- [ ] commit：`feat(dreamer): freeze reduced DMC matrix`

### Task R2：完成四个 Walker screen

- [ ] 保留已运行的主实现 Proprio Walker Walk
- [ ] 在独占空闲 GPU 上完成主实现 Vision Walker Walk
- [ ] 在独占空闲 GPU 上完成 r2dreamer Proprio Walker Walk
- [ ] 在独占空闲 GPU 上完成 r2dreamer Vision Walker Walk
- [ ] 每个 run 使用独立目录，不覆盖失败结果
- [ ] Walker 保存 25%/50%/100% checkpoint
- [ ] 运行 `validate_run.py`，要求 4/4 PASS
- [ ] commit：`feat(dreamer): record reduced Walker screen`

### Task R3：12-cell formal

- [ ] 启动前再次审计 GPU、磁盘、worktree commit 和已有进程
- [ ] Proprio 6 tasks × seed 0 × 500K
- [ ] Vision 6 tasks × seed 0 × 1M
- [ ] 每 run 记录 config hash、commit、GPU、logdir 和 checkpoint hash
- [ ] 失败 run 保留日志，只按相同配置补缺失 cell
- [ ] 生成 `reproduction/results/reduced_proprio_summary.json`
- [ ] 生成 `reproduction/results/reduced_vision_summary.json`
- [ ] 运行 `compare_paper.py`，输出 `REDUCED_REPRODUCED` 或
      `REDUCED_DATA_MISMATCH`
- [ ] commit：`feat(dreamer): record reduced DMC formal results`

### Task R4：表征与最终报告

- [ ] 对两个实现、两个域的 Walker 25%/50%/100% checkpoint 提取固定 episode；
- [ ] 对主实现 Proprio/Vision Cheetah final checkpoint 提取表征；
- [ ] 生成 PCA、KL、code usage、open-loop、calibration、action sensitivity；
- [ ] 写明 `REDUCED_SCOPE`、缺失任务、缺失 seeds 和不可外推结论；
- [ ] 更新 `research/LEDGER.jsonl`；
- [ ] 运行：

```bash
.venv/bin/python -m pytest reproduction/tests -q
python3 /home/bubble/水下机器人/scripts/check_research_ledger.py \
  --goal REPRO-DREAMERV3-DMC-REDUCED-1SEED \
  --goal-doc docs/goals/repro_dreamerv3_dmc_reduced_1seed_20261201.md \
  --strict \
  --require-result
git diff --check
```

- [ ] commit：`docs(dreamer): report reduced DMC reproduction`

## 7. Git

- 允许自动 commit；
- 禁止 `git add -A`；
- 不自动 push；需要推送时使用 `server` remote，禁止向 `origin` push；
- checkpoint、TensorBoard、视频、日志和原始 `.npz` 留在服务器或 ignored `artifacts/`。
