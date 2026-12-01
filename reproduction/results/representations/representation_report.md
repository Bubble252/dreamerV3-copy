# DreamerV3 中间表征接口报告

**日期**：2026-12-01<br>
**数据来源**：`dreamerv3-torch` 本地 3K-step smoke checkpoint<br>
**状态**：`GATE_3C_PASS`；`learning_artifact=true`、`paper_comparison=false`

## 1. 这次验证了什么

从现有 Walker Walk smoke checkpoint 加载 policy，并在固定 `seed=0` 的 500-step
评价 episode 中提取 RSSM 中间量。结果证明以下链路可运行：

- 加载 `latest.pt`；
- 跑固定评价 episode；
- 保存 posterior/prior 的 logit、probability 和 stochastic state；
- 保存 deterministic state、联合 feature、action、reward、discount/value；
- 生成压缩 `.npz`、shape/dtype JSON manifest；
- 生成 PCA 与 posterior-prior KL 图。

该 checkpoint 只有最终状态，不能用于 25%/50%/100% 训练阶段比较。

## 2. 符号

| 名称 | 含义 |
|---|---|
| `deter` | GRU 循环状态，保存历史动作和观测压缩后的记忆 |
| `post.stoch` | 看过当前观测后采样得到的离散随机状态 |
| `prior.stoch` | 只看历史、在动作之后预测出的随机状态 |
| `post.prob` / `prior.prob` | 每个 `[category, code]` 的概率 |
| `feat` | actor、critic 和预测头实际读取的联合特征 |
| KL | posterior 与 prior 的差异；过大表示当前观测带来的更新很强烈 |

## 3. 本次可观察现象

500-step episode 的接口结果为：

| 指标 | 数值 |
|---|---:|
| effective rank | 317.985 |
| stable rank | 5.102 |
| posterior entropy mean | 0.760 |
| prior entropy mean | 0.980 |
| dead code fraction | 0.836 |
| posterior-prior KL mean | 22.671 |
| deter norm mean | 6.168 |
| stoch norm mean | 5.657 |
| action saturation | 0.394 |
| action smoothness | 2.190 |
| action-sensitivity feature mean | 5.663 |
| action-sensitivity abs reward mean | 0.047 |
| action-sensitivity abs value mean | 0.083 |
| reward prediction MAE | 0.200 |
| value/offline-discount-return MAE | 31.738 |

这些数值只描述该 smoke model，不能解释为 DreamerV3 的训练结论。PCA 邻接也不代表
因果或语义等价。

## 4. 怎么读图

- PCA：每个点是一个环境 step 的 `feat`；相邻点更近只说明在选定线性子空间内更相似。
- KL 曲线：尖峰表示当前观测使 posterior 明显偏离 prior；持续为大值需要结合训练阶段
  和 code usage 检查是否出现后验过拟合。
- dead fraction：该 smoke checkpoint 在 32 个离散 code 中有较大部分未达到均匀使用
  阈值，是后续 milestone 诊断需要复核的现象。

## 5. 下一步可证伪检查

1. 若 25%→50%→100% 的 dead fraction 持续下降，则当前高 dead fraction 更像是早期
   训练现象；若不变，则说明离散 code 容量未被利用。
2. 若 Walker 与 Cheetah 的 effective rank、KL 和 code usage 分布差异明显，则表征可能
   存在任务形态偏置；若相近，则不能据此声称形态泛化，只能说明统计分布相近。
3. 若 vision reconstruction/open-loop error 随 horizon 单调恶化，则模型具备可解释的
   短期预测退化；若没有单调关系，应优先检查评价 episode 和图像预处理。

## 6. 产物

- 原始数组：`artifacts/representations/20261130-smoke-main-walker-walk-s0/3000-klhorizon-full1/episode_00.npz`
- 数组契约：`reproduction/results/representations/representation_manifest.json`
- PCA：`artifacts/representations/20261130-smoke-main-walker-walk-s0/3000/plots/feature_pca.png`
- KL：`artifacts/representations/20261130-smoke-main-walker-walk-s0/3000/plots/posterior_prior_kl.png`
- 主实现 learning package：[`main_smoke/index.html`](main_smoke/index.html)
- r2 Proprio learning package：[`r2_proprio_smoke/index.html`](r2_proprio_smoke/index.html)
- r2 Vision learning package：[`r2_vision_smoke/index.html`](r2_vision_smoke/index.html)

## 7. r2dreamer 接口检查

r2dreamer smoke checkpoint 也已通过 500-step 提取和分析，但其默认 12M 配置的内部宽度
与主实现不同：

| 数组 | 主实现 | r2dreamer smoke |
|---|---|---|
| stochastic logits | `[T, 32, 32]` | `[T, 32, 16]` |
| flattened stochastic state | `[T, 1024]` | `[T, 512]` |
| deterministic state | `[T, 512]` | `[T, 2048]` |
| joint feature | `[T, 1536]` | `[T, 2560]` |

因此两实现不能按 array element 直接配对，也不应把维度差异解释成方法优劣。后续比较只在
同一任务、checkpoint 和评价 episode 的指标层进行，并单独记录这种实现差异。

完整 500-step smoke episode 的可观察差异为：

| 指标 | 主实现 | r2dreamer |
|---|---:|---:|
| effective rank | 316.900 | 390.385 |
| stable rank | 4.693 | 1.729 |
| dead code fraction | 0.838 | 0.689 |
| posterior-prior KL mean | 21.337 | 6.424 |
| action saturation | 0.394 | 0.000 |
| action-sensitivity feature mean | 5.642 | 7.628 |
| action-sensitivity abs reward mean | 0.052 | 0.0003 |
| action-sensitivity abs value mean | 0.066 | 0.0004 |
| reward prediction MAE | 0.192 | 0.028 |
| value/return MAE | 26.862 | 9.435 |
| open-loop reward error @1 | 0.213 | 0.028 |
| open-loop reward error @5 | 0.340 | 0.026 |
| open-loop reward error @15 | 0.391 | 0.023 |
| open-loop reward error @45 | 0.355 | 0.023 |
| posterior-prior KL @1 | 21.317 | 6.436 |
| posterior-prior KL @5 | 30.788 | 6.397 |
| posterior-prior KL @15 | 36.469 | 6.312 |
| posterior-prior KL @45 | 35.570 | 6.275 |

两边的 checkpoint 都来自约 1K–3K 步 smoke，不能用于判定实现优劣。该表只证明同一套
离线提取契约能区分不同实现的内部状态、code 使用和策略饱和行为。

Vision 接口另用本地 200-step r2dreamer smoke 验证：固定 20-step episode 成功保存
`observation_image [20,64,64,3] uint8`、`reconstruction_image [20,64,64,3] float32`、
horizon open-loop MSE 和原图/重建图。200-step 模型重建仍然模糊，仅证明图像链路可用，
不能用于判断视觉世界模型质量。

当前主实现和 r2dreamer 的 `metrics.jsonl` 都没有单独的 AGC clip fraction 字段，因此
训练健康报告标记 `TELEMETRY_MISSING: agc_clip_fraction`。已有 loss、gradient norm、
KL、entropy、update count、dataset size 和 FPS 均原样汇总，不为该缺失字段修改训练核心。
