# Reduced DMC Reproduction Decision Register

**Date**: 2026-12-01<br>
**Parent**: `repro_dreamerv3_dmc_reduced_1seed_20261201.md`<br>
**Status**: `D1_PENDING`

本文件逐项记录会影响实验范围、结论强度、运行时间或数据保留的决定。每次只讨论一项；
用户确认后再把该项从 `PENDING` 改为 `DECIDED`，并同步到主 Goal 文档。

## 已固定

| ID | 决定 |
|---|---|
| F1 | 只使用一张 RTX 4090，所有 run 串行，不并发占用同一 GPU |
| F2 | 保留主实现 Proprio Walker Walk 当前 run，不从头重跑 |
| F3 | task/domain/implementation 的正式协议 seed 固定为 `0` |
| F4 | formal 只跑主实现；r2dreamer 只用于 Walker implementation screen |
| F5 | 协议参数保持 `envs=16`、`eval_episode_num=10`、action repeat 2 |
| F6 | formal 预算保持 Proprio 500K、Vision 1M |
| F7 | 结论必须标为 reduced scope，不能声称完整论文 Table 11/12 复现 |

## 待讨论

| ID | 决策 | 推荐 | 状态 |
|---|---|---|---|
| D1 | 每域保留几个 formal 任务 | 6/6 tasks | `PENDING` |
| D2 | 是否接受单卡约 14 天总运行时间 | 接受，并允许运行期间继续做分析 | `PENDING` |
| D3 | 4 个 Walker screen 后是否停下复核 | 停下复核，再批准 formal | `PENDING` |
| D4 | checkpoint/日志保留策略 | 保留 milestone、formal final 和全部日志 | `PENDING` |
| D5 | 失败与 stall 处理策略 | 同配置补一次；Gate 连续失败两次进入 research | `PENDING` |
| D6 | 判定阈值与结论标签 | 使用已冻结的 reduced thresholds 和 `REDUCED_*` 标签 | `PENDING` |
| D7 | 远端 branch push 权限 | 每次 push 单独确认 | `PENDING` |
| D8 | 最终学习包范围 | Walker main/r2 双域 + main Cheetah final | `PENDING` |

## D1：任务覆盖

### 选项

| 方案 | Proprio | Vision | formal cells | 单卡预计总时间 |
|---|---:|---:|---:|---:|
| 6/6 | 6 | 6 | 12 | 约 14.3 天 |
| 5/5 | 5 | 5 | 10 | 约 12.5 天 |
| 4/4 | 4 | 4 | 8 | 约 10.7 天 |

### 影响

- 6/6 保留更多任务族和更可信的代表性；
- 5/5 可省约 1.8 天，但必须删掉两个已冻结任务；
- 4/4 可省约 3.6 天，但只剩 8 个 formal cells，结论更弱；
- 每个方案都要保留 4 个 Walker screen，因此 screen 成本不变。

### 推荐

保持 6/6：用户已经选择 reduced B，继续砍任务会进一步削弱对任务覆盖和实现差异的解释。

### 用户决定

`PENDING`
