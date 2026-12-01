# REPRO-DREAMERV3-DMC-REDUCED-1SEED：DMC 代表任务单 seed 复现

**日期**：2026-12-01<br>
**状态**：`IN_PROGRESS`<br>
**父 Goal**：`REPRO-DREAMERV3-DMC-P3P6`<br>
**结果文档**：`reproduction/results/repro_dreamerv3_dmc_reduced_result_20261201.md`
**决策台账**：`docs/goals/repro_dreamerv3_dmc_reduced_decisions_20261201.md`

## 0. 当前资源决定

用户于 2026-12-01 最初指定 1 张 RTX 4090，随后把上限改为最多 2 张。当前主实现
Proprio Walker Walk 继续在物理 GPU 2 上运行，不推倒重跑；物理 GPU 3 用于 r2dreamer
双域队列。每张 GPU 同时只跑一个训练或分析任务。

按实测约 9 FPS 估算：

- 主实现 Proprio 已超过 `300K / 500K`；
- 两个主实现 Walker screen 同时作为 reduced formal；
- 改用双卡后，剩余找齐 4 个 screen 的预计墙钟时间约 1.8 天；
- 这是 GPU 计算时间，不是 token 或人工操作时间；
- 期间不依赖 8 卡并行，但任何新增 GPU 都可以让排队任务并行缩短总墙钟时间。

## 1. 目标

在保留工程链路和关键诊断的前提下，把计算量压到可执行范围：

- 只使用 Walker Walk 一个共同任务；
- Proprio Walker Walk 和 Vision Walker Walk 各 1 个 seed-0 formal cell；
- 保留 Walker 25%/50%/100% checkpoint 表征分析；
- 用明确标签 `REDUCED_REPRODUCED` 或 `REDUCED_DATA_MISMATCH` 报告结果。

本 Goal 是单任务缩小复现，不是论文 Table 11/12 的严格复现，不覆盖其他任务，
也没有 5-seed 标准差。

## 2. 选择 B 的原因

完整矩阵是 `18×5 + 20×5 = 190` 个 formal run。在当前约 9.7 FPS 的单卡上，
screen 加 formal 需要数月；即使 8 张 GPU 全可用，formal 也预计约 21 天。

用户进一步把 formal 缩到一个共同任务 Walker Walk，并确认复用主实现
Proprio/Vision Walker screen 作为 2 个 reduced formal cell。预计总 GPU 时间约
85.7 小时。报告中必须写明每个主实现 cell 的 `run_role=screen_and_formal`。

## 3. 冻结任务

主实现 formal，Walker Walk，每域 1 个 seed：

| Domain | Tasks |
|---|---|
| Proprio | `dmc_walker_walk` |
| Vision | `dmc_walker_walk` |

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

- 2/2 formal cells 有效、有限；
- 4/4 Walker screen 有完整评价和 milestone；
- 每任务允许误差：`abs(reproduced - paper) <= max(20, 0.15 * paper)`；
- Proprio Walker Walk 和 Vision Walker Walk 都须满足论文任务误差阈值；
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

### Task R3：aggregate 2-cell formal

- [ ] 启动前再次审计 GPU、磁盘、worktree commit 和已有进程
- [ ] 用主实现 Proprio Walker screen 作为 formal cell
- [ ] 用主实现 Vision Walker screen 作为 formal cell
- [ ] 每 run 记录 config hash、commit、GPU、logdir 和 checkpoint hash
- [ ] 失败 run 保留日志，只按相同配置补缺失 cell
- [ ] 生成 `reproduction/results/reduced_proprio_summary.json`
- [ ] 生成 `reproduction/results/reduced_vision_summary.json`
- [ ] 运行 `compare_paper.py`，输出 `REDUCED_REPRODUCED` 或
      `REDUCED_DATA_MISMATCH`
- [ ] commit：`feat(dreamer): record reduced DMC formal results`

### Task R4：表征与最终报告

- [ ] 对两个实现、两个域的 Walker 25%/50%/100% checkpoint 提取固定 episode；
- [ ] 对 Walker 的 25%/50%/100% checkpoint 生成形态与实现对照；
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
- 自动 push 到用户指定的 `github` remote：
  `https://github.com/Bubble252/dreamerV3-copy`；
- 推送分支为 `repro/dreamerv3-dmc`；禁止向第三方 `origin` push；
- checkpoint、TensorBoard、视频、日志和原始 `.npz` 留在服务器或 ignored `artifacts/`。

## 8. 决策记录

### 已定

- [x] D1：Proprio/Vision 都只选择 Walker Walk，共 2 个 formal cells；
- [x] D2：复用主实现 Proprio/Vision Walker screen，run role 标为
      `screen_and_formal`，不重复训练；
- [x] D3：四个 screen 完成后自动验证、聚合和生成报告；异常才停止；
- [x] D4：所有训练产物保留，只有用户明确批准后才清理；
- [x] D5：失败 run 保留；仅同配置补跑缺失 cell 一次；60 分钟无 metric 为 stall；
      同一 Gate 两败进入 autoresearch；
- [x] D6：Proprio 最低 795.6、Vision 最低 816.85；两项都过才标
      `REDUCED_REPRODUCED`；
- [x] D7：自动推送到 `github/repro/dreamerv3-dmc`，不推第三方 origin；
- [x] D8：最终表征学习包只覆盖 Walker，不增加 Cheetah；
- [x] D9：允许连续无人值守最多 4 天；用户后来把 GPU 上限从 1 张改为 2 张；
- [x] D10：每个 run 完成后立即验证、提取全部已捕获 checkpoint 的表征并生成分析；
      不同 GPU 的 run 可以重叠；
- [x] D11：每 100K 保存 checkpoint，同时保留 25%/50%/100% milestone；
- [x] D12：GPU 2 跑主实现 Vision，GPU 3 依次跑 r2 Proprio、r2 Vision；
- [x] formal 只跑主实现，r2dreamer 只用于 Walker implementation screen；
- [x] formal seed 固定为 `0`；
- [x] 保留 `500K/1M`、`envs=16`、`eval_episode_num=10` 和 action repeat 2；
- [x] 最终状态只能标 `REDUCED_REPRODUCED` 或 `REDUCED_DATA_MISMATCH`，不能声称完整 Table 11/12；
- [x] 最多使用 2 张 4090；每个 run 独占一张卡，不并发占用同一张卡；
- [x] 当前有效的 Proprio Walker screen 继续，不从头重跑；
- [x] 失败 run 保留，只允许同配置补缺失 cell；
- [x] auto commit 允许，push 和 formal 长跑仍需单独确认。

### 待用户确认

- [x] 用户同意单卡连续无人值守运行约 3.6 天。

### 建议默认项（无异议即可执行）

- 保留 Walker 25%/50%/100% 三个 checkpoint；4 个 screen 共 12 个，约 2.8GB。
- formal 每个任务只保留预算末尾 `latest.pt`，复制为 `final.pt`，约 2.8GB。
- 训练日志、TensorBoard 和轨迹保留在远端，不进入 Git。
- 若单卡运行超过 24 小时仍无新 metric，则标记 runtime stall，不盲重试。
- 若同一 Gate 连续失败两次，按 Research Contract 进入 autoresearch。
