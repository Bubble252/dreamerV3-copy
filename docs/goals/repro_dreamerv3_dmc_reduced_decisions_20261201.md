# Reduced DMC Reproduction Decision Register

**Date**: 2026-12-01<br>
**Parent**: `repro_dreamerv3_dmc_reduced_1seed_20261201.md`<br>
**Status**: `D1_DECIDED / D2_DECIDED / D3_DECIDED / D4_DECIDED / D5_DECIDED / D6_DECIDED / D7_DECIDED / D8_DECIDED / D9_DECIDED / D10_DECIDED / D11_DECIDED / D12_DECIDED / D13_DECIDED / D14_DECIDED`

本文件逐项记录会影响实验范围、结论强度、运行时间或数据保留的决定。每次只讨论一项；
用户确认后再把该项从 `PENDING` 改为 `DECIDED`，并同步到主 Goal 文档。

## 已固定

| ID | 决定 |
|---|---|
| F1 | 最多使用两张 RTX 4090；每个 run 独占一张 GPU，同一 GPU 不并发 |
| F2 | 保留主实现 Proprio Walker Walk 当前 run，不从头重跑 |
| F3 | task/domain/implementation 的正式协议 seed 固定为 `0` |
| F4 | formal 只跑主实现；r2dreamer 只用于 Walker implementation screen |
| F5 | 协议参数保持 `envs=16`、`eval_episode_num=10`、action repeat 2 |
| F6 | formal 预算保持 Proprio 500K、Vision 1M |
| F7 | 结论必须标为 reduced scope，不能声称完整论文 Table 11/12 复现 |

## 待讨论

| ID | 决策 | 推荐 | 状态 |
|---|---|---|---|
| D1 | 每域保留几个 formal 任务 | 每域只保留 Walker Walk，共 2 cells | `DECIDED` |
| D2 | screen 与 formal 是否复用 run | 复用主实现 screen，标记 `screen_and_formal` | `DECIDED` |
| D3 | 4 个 Walker screen 后是否停下复核 | 自动验证并生成结果，异常才停 | `DECIDED` |
| D4 | checkpoint/日志保留策略 | 全部保留，清理前需用户批准 | `DECIDED` |
| D5 | 失败与 stall 处理策略 | 同配置补一次；60 分钟 stall；Gate 两败进入 research | `DECIDED` |
| D6 | 判定阈值与结论标签 | Proprio ≥795.6、Vision ≥816.85 | `DECIDED` |
| D7 | 远端 branch push 权限 | 自动推送到用户 GitHub copy | `DECIDED` |
| D8 | 最终学习包范围 | 仅 Walker main/r2 双域 | `DECIDED` |
| D9 | 连续运行窗口 | 最多 4 天，自动继续；现允许最多两张 GPU | `DECIDED` |
| D10 | 每个 run 的分析时机 | 每条 run 结束后立即验证、提取和分析；允许不同 GPU 的 run 重叠 | `DECIDED` |
| D11 | checkpoint 保存间隔 | 每 100K 一次，并保留 25%/50%/100% milestone | `DECIDED` |
| D12 | 双卡执行拓扑 | GPU 2：主实现 Vision；GPU 3：r2 Proprio → r2 Vision | `DECIDED` |
| D13 | checkpoint provenance | 拒绝把晚期权重补标成早期节点；r2 在训练循环内真实保存 | `DECIDED` |
| D14 | 捕获故障后的补跑 | 原 run 保留，r2 Proprio 按原配置只补跑一次 | `DECIDED` |

## D1：任务覆盖

### 选项

| 方案 | Proprio | Vision | formal cells | 单卡预计总时间 |
|---|---:|---:|---:|---:|
| 1/1 | 1 | 1 | 2 | 见 D2 |

### 影响

- 用户已经选择 Proprio/Vision 各一个共同任务：Walker Walk；
- 2 个 formal cells 是 Proprio Walker Walk 和 Vision Walker Walk；
- 这已经是可比较的最小双域集合。

### 推荐

每个域使用 Walker Walk。

### 用户决定

`DECIDED (2026-12-01): Proprio Walker Walk + Vision Walker Walk`

## D2：screen 与 formal 是否复用训练 run

### 选项

| 方案 | Run 数 | 单卡剩余预计 | 结论 |
|---|---:|---:|---|
| 独立 screen + formal | 4 screen + 2 formal | 约 5.4 天 | 严格保持 screen/formal provenance 分离 |
| 复用两个 main screen | 4 screen | 约 3.6 天 | screen 同时承担 reduced formal，需明确标注 `screen_and_formal` |
| 只跑主实现两个任务 | 2 | 约 1.8 天 | 节省最多，但取消 r2dreamer 对照 |

### 推荐

复用两个主实现 Walker screen：这两个 run 已经使用完整 500K/1M、seed 0、
`envs=16` 和 10 episodes，与 reduced formal 协议相同。报告必须写明它们同时承担
screen 和 reduced formal，不能伪装为独立复验。

### 用户决定

`DECIDED (2026-12-01): reuse main-proprio and main-vision Walker screens as formal`

## D3：四屏完成后自动收口

`DECIDED (2026-12-01): AUTO_VALIDATE_AND_REPORT`

四个 Walker screen 完成后自动执行 `validate_run.py`、聚合两个 formal cells、提取表征并
生成最终报告。只有缺 cell、NaN/Inf、进程失败或协议 hash 不一致时才停下。

## D4：训练产物保留

`DECIDED (2026-12-01): KEEP_UNTIL_USER_APPROVAL`

- 所有 checkpoint、日志、metrics、TensorBoard 和 episode 产物保留；
- Git 只提交小型 manifest、summary、图和报告；
- 最终完成后生成 SHA-256 清单；
- 任何删除或压缩操作必须先取得用户批准。

## D5：失败与 stall

`DECIDED (2026-12-01)`

- 原失败 run 保留，不覆盖；
- 只补缺失 cell，使用原 config、task、seed、预算和评价协议；
- 每个 cell 最多同配置补跑一次；
- 60 分钟没有新 metric 标记 `runtime stall`；
- 同一 Gate 连续失败两次进入 Research Contract 的 autoresearch；
- 禁止通过换 seed、加预算或修改评价阈值来救结果。

## D6：最终判定

`DECIDED (2026-12-01)`

- Proprio Walker Walk 最低通过分：`795.6`；
- Vision Walker Walk 最低通过分：`816.85`；
- 两个都通过：`REDUCED_REPRODUCED`；
- 数据完整但任一未过：`REDUCED_DATA_MISMATCH`；
- 缺数据或 NaN/Inf：`INVALID_INCOMPLETE_EVAL`；
- 无法补齐的运行崩溃：`FAILED_RUNTIME`；
- 两实现只有 seed 0，比较标签固定为 `INCONCLUSIVE_NO_SEED_VARIANCE`。

## D7：代码推送

`DECIDED (2026-12-01)`

- 用户指定公开代码副本：
  `https://github.com/Bubble252/dreamerV3-copy`；
- 本地 remote 名称：`github`；
- 推送分支：`repro/dreamerv3-dmc`；
- 禁止向第三方上游 remote `origin` 推送；
- 代码和试验记录可自动 commit、push；checkpoint、日志、TensorBoard 和原始
  `.npz` 不推送。
- 首次成功推送：commit `49c2cf4`，分支 `repro/dreamerv3-dmc`。

## D8：最终学习包范围

### 选项

| 方案 | 额外训练 | 内容 |
|---|---:|---|
| 只做 Walker | 无 | main/r2 × proprio/vision 的 25%/50%/100% 表征 |
| 加 main Cheetah | 2 runs | 再加 Proprio/Vision Cheetah 最终 checkpoint |
| 加四组 Cheetah | 4 runs | main/r2 × proprio/vision Cheetah，约多 3.6 天 |

### 推荐

只做 Walker。当前 formal 和 screen 都只包含 Walker；额外增加 Cheetah 会重新扩大范围，
而现有四个 Walker run 已足以检查：

- 同一任务在 Proprio/Vision 下的表征差异；
- 主实现与 r2dreamer 的实现差异；
- 训练早/中/晚期的 PCA、KL、code usage、open-loop 和 action sensitivity 变化。

### 用户决定

`DECIDED (2026-12-01): Walker only; no additional Cheetah training`

## D9：无人值守运行窗口

按当前实测速度，剩余 4-run reduced screen/formal 约需 3.3–3.6 天。需要确认 GPU 2
是否允许队列连续占用该时长，以及是否允许故障后自动按 D5 补缺失 cell。

### 推荐

允许连续占用到全部 4 个 run 完成；保留自动 progress、stall 和失败记录，
不需要每天人工确认。

### 用户决定

`DECIDED (2026-12-01): allow up to 345600 seconds (4 days) of unattended
execution. Later on 2026-12-01 the user raised the allocation to at most two GPUs.`

## D10：逐 run 分析

`DECIDED (2026-12-01)`

每个 Walker run 结束后立即执行；不同 GPU 上的 run 可以重叠，但同一个 GPU 仍只跑
一个训练或分析任务：

1. 验证 run 完整性、有限指标、10 个评价 episode 和三个 milestone；
2. 对所有已捕获的 100K/milestone checkpoints 各跑固定 10 个评价 episode；
3. 提取 posterior、prior、deter、stoch、feat、action、reward、value；
4. Vision 额外提取图像、重建和 open-loop；
5. 生成该 run 的指标、图、manifest 和中文报告；
6. 硬错误停止队列；表征现象异常但数据完整时记录并继续。

`DECIDED (2026-12-01): per-run analysis remains mandatory; cross-GPU overlap is
allowed after the user expanded the allocation from one to at most two GPUs.`

## D11：100K checkpoint 网格

`DECIDED (2026-12-01): checkpoint every 100000 environment steps`

- 新增 `100K, 200K, ..., 预算末尾` 常规 checkpoint；
- 同时保留原始 25%/50%/100% milestone；
- 已经越过且没有保存的 100K/200K 作为 `missed_before_monitor_start` 记录；
- 当前 run 从 300K 开始按新网格保存。

## D12：双卡执行拓扑

用户把 GPU 上限从 1 张改为 2 张。为避免等待主实现 Proprio 结束后再启动全部任务：

- GPU 2：主实现 Proprio 收尾并分析，然后启动主实现 Vision；
- GPU 3：并行启动 r2dreamer Proprio，完成后分析并启动 r2dreamer Vision；
- 每条 run 仍独占一张物理 GPU；
- 同一 run 的 checkpoint monitor 直接绑定训练 PID，不因换 GPU 而重新训练；
- 双卡只改变排队拓扑，不改变 task、seed、预算、评价 episode 数或判定阈值。

`DECIDED (2026-12-01): use physical GPUs 2 and 3; two lanes, one run per GPU`

## D13：checkpoint 来源完整性

主实现 checkpoint 由 `torch.compile` 保存，表征提取前必须移除 `_orig_mod`
包装前缀。外部 monitor 只能在目标附近复制真实权重；若观测步骤已远晚于早期
目标，该目标记为 missed，不能把最终权重伪装成早期权重。

r2dreamer 原入口只在训练结束时保存 `latest.pt`。因此使用固定源码补丁，在训练
循环跨过每个目标时直接保存 `step_<target>.pt`，并记录实际观测步骤。

`DECIDED (2026-12-02): true checkpoint provenance is a hard validity requirement`

## D14：r2 Proprio 捕获故障补跑

r2 Proprio attempt 1 训练正常退出，但训练中没有历史 checkpoint，外部 monitor
只能得到最终权重。该 attempt 已原样改名保留。按 D5 使用相同 task、seed、500K
预算、`envs=16` 和 10 个 evaluation episodes 补跑一次。

若 attempt 2 仍不能生成完整的真实 checkpoint 网格，按 `FAILED_RUNTIME` 处理，
不再自动补跑第三次。

`DECIDED (2026-12-02): one identical retry, preserve attempt 1, no third automatic retry`
