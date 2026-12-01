# REPRO-DREAMERV3-DMC-P3P6：完成 r2dreamer 对照、远端 screen、DMC formal 与论文对照

**日期**：2026-11-30<br>
**状态**：`IN_PROGRESS / PHASE_4_SCREEN_RUNNING`<br>
**仓库**：`dreamerv3-torch`<br>
**父 Goal**：`REPRO-DREAMERV3-DMC`

```yaml
goal_id: REPRO-DREAMERV3-DMC-P3P6
repo: dreamerv3-torch
status: IN_PROGRESS
phase: EXECUTION
created: 2026-11-30
updated: 2026-12-01
parents:
  - REPRO-DREAMERV3-DMC
result_doc: reproduction/results/repro_dreamerv3_dmc_result_20261130.md
matrix: reproduction/configs/dmc_dual_domain_matrix.json
legacy: false
```

> **For agentic workers:** 执行时使用 `executing-plans`。按 Task 顺序推进；Gate 4
> 只允许 1-seed screen。启动 190 个 formal run 前必须向用户报告 screen 和预计资源，
> 并获得明确启动批准。

> **Scope change（2026-12-01）：** 用户选择 reduced B，不再执行 190-run full formal。
> 当前有效执行计划为
> [`repro_dreamerv3_dmc_reduced_1seed_20261201.md`](repro_dreamerv3_dmc_reduced_1seed_20261201.md)。
> 本文件保留为完整矩阵来源和工程契约；4 个 Walker screen 后的 12-run seed-0 矩阵
> 仍需新的 formal 启动批准。

**Goal:** 从已通过的 Phase 2 smoke 继续，完成固定 `r2dreamer` 对照、8×4090
screen、DMC Proprio 18×5 与 DMC Vision 20×5 formal，并生成与论文 Table 11/12
可追溯的复现报告；同时对代表性任务采集 25%/50%/100% checkpoint 的中间表征，
形成可供学习 RSSM 内部工作原理的中文图解和原始数组。

**Architecture:** 指定 `dreamerv3-torch` 仍是主实现，`r2dreamer@becf3387` 只作为
当前实现对照。本地负责源码、环境、配置和轻量 smoke；服务器负责 screen 和 formal。
所有运行使用独立 run 目录、manifest、seed 和 config hash。

**Tech Stack:** Python 3.11、PyTorch、dm_control、MuJoCo、Gym/Gymnasium、
Xvfb/OSMesa/EGL、uv、pytest、TensorBoard、8×RTX 4090。

**Spec:**
- [项目背景](../reproduction/00_项目背景.md)
- [技术栈](../reproduction/01_技术栈.md)
- [总执行计划](../reproduction/02_执行计划.md)

## Research Contract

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
  check_command: python3 /home/bubble/水下机器人/scripts/check_research_ledger.py --goal REPRO-DREAMERV3-DMC-P3P6 --goal-doc docs/goals/repro_dreamerv3_dmc_phase3_6_20261130.md --strict
```

依赖缺失、OpenGL 配置、一次性 smoke 失败和明确路径错误不直接触发 autoresearch。
同一 Gate 连续失败两次、连续三次修复指标不动、两实现差异落在 seed 噪声内，或现有
假设无法解释失败时，进入 Research Escalation。

## 1. 已完成基线

| 项目 | 当前证据 |
|---|---|
| 主实现 | `dreamerv3-torch@6ef8646d807cd10ce0c88e10a7e943211e7fc44c` |
| 对照实现 | `r2dreamer@becf3387a495e5291d2fc7af94763bebc2f9afef` |
| 本地环境 | Python 3.11.13、Torch 2.4.1+cu121、dm_control 1.0.9 |
| smoke | `dmc_walker_walk` 正常退出，3 次评价，最近 `eval_return=145.6586` |
| checkpoint | `artifacts/smoke/20261130-smoke-proprio-walker-walk-s0-retry1/latest.pt` |
| tests | `6 passed` |
| 源码状态 | 上游关键文件 hash 未变 |

Phase 2 的 smoke 只证明代码链路可运行，不是论文复现结果。

## 1.1 本次执行进度（2026-12-01）

- [x] Phase 3 矩阵、r2dreamer 快照和双实现 smoke 完成；
- [x] 8×4090 独立 worktree、两套环境、CUDA/OSMesa 和 Gate 3B 完成；
- [x] 中间表征基础接口、r2dreamer/Vision 接口和中文 learning package 完成；
- [x] 8-cell screen 配置、run validator 和 coverage summary 完成；
- [ ] Gate 4：8 个 screen 尚未完成；
- [ ] Proprio/Vision formal；
- [ ] Table 11/12 最终对照。

当前只有物理 GPU 2 完全空闲，其余 7 张均有其他用户 compute process。主实现
Proprio Walker Walk screen 正使用 GPU 2，独立队列会等待其结束后继续 7 个 screen。
当前进度保存在
`/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-screen/`。早期两次
GPU 隔离问题产生的 attempt 已保留并标为 invalid，见
`reproduction/manifests/screen/attempts.yaml`。

## 2. 目标与非目标

### 目标

- 创建无 `.git`、固定 commit、MIT provenance 完整的 `r2dreamer` 可运行快照；
- 在相同 `dmc_walker_walk` 配置上跑通 `r2dreamer`，明确设置
  `model.rep_loss=dreamer`；
- 建立服务器 bare repo、独立 worktree、Python 环境和 run 目录；
- 完成主实现与 r2dreamer 各两组 1-seed screen：
  - Proprio Walker Walk，500K；
  - Vision Walker Walk，1M；
- 为观察不同动力学，再完成四个 Cheetah Run 最终 checkpoint screen：
  - 主实现/r2dreamer × Proprio/Vision；
- 在 screen 和全部 DMC 任务名 preflight 通过后，完成：
  - Proprio 18 tasks × seeds `0,1,2,3,4`；
  - Vision 20 tasks × seeds `0,1,2,3,4`；
- 与论文 Table 11/12 比较 task mean、task median、逐任务分数和 coverage；
- 对代表性 Walker Walk 保存 25%/50%/100% checkpoint，并离线提取固定评价 episode
  的 posterior、prior、deterministic state、stochastic state、feature、action、
  reward、continuation、value、视觉重建和 open-loop prediction；
- 增加潜空间健康度、时序预测、奖励/价值校准、策略行为、训练健康和实现差异指标；
- 对 Cheetah Run 只做最终 checkpoint 分析，用来检查表征是否只适用于 Walker 形态；
- 生成中间表征学习包：压缩 `.npz`、索引 JSON/CSV、PCA/轨迹图、KL/重建误差曲线、
  指标热力图、校准图、中文 Markdown/HTML 解读和本地交互页面；
- 生成 `REPRODUCED` / `DATA_MISMATCH` / `INVALID_INCOMPLETE_EVAL` /
  `FAILED_RUNTIME` 结论。

### 非目标

- 不跑 Atari、ProcGen、DMLab、Minecraft、Crafter 或 Memory Maze；
- 不把 r2dreamer 当主实现；
- 不修改旧仓库的 Dreamer 核心算法；
- 不启动水下环境适配或长训练；
- 不为 190 个 formal run 全量保存逐 step latent；
- 不把中间表征当作新的训练目标或修改 actor/critic 输入；
- 不用 smoke/screen 冒充 formal；
- 不换 seed、补预算或回调阈值救失败结果；
- 不自动 push；正式矩阵启动前另设用户确认 Gate。

## 3. 可证伪假设

### H1：旧实现与 r2dreamer 在匹配 smoke/screen 上均可运行

- 支持：旧仓库和 r2dreamer 在 Walker Walk 对应域完成评价，metrics 有限，进程退出 0。
- 否定：任一实现无法在固定 commit 下完成 smoke/screen，或需要修改核心算法才能运行。

### H2：旧实现偏差可归因于实现过时，而不是 DreamerV3 方法失败

- 支持：r2dreamer `model.rep_loss=dreamer` 在同任务同预算下运行稳定，并解释旧仓库
  的工程性差异。
- 否定：r2dreamer 也不能运行，或两实现差异方向在不同 seed 下不稳定。

### H3：旧实现可完成 DMC 双域 formal

- 支持：Proprio 90/90、Vision 100/100 有效 cell；mean/median 和逐任务对照满足阈值。
- 否定：出现不完整矩阵、系统性 NaN、任务名无法构造或结果无法解释。

## 4. 文件结构

```text
reproduction/
├── configs/
│   ├── dmc_dual_domain_matrix.json
│   ├── dmc_paper_targets.json
│   ├── dmc_eligible_cells.jsonl
│   ├── r2dreamer_comparison_screen.json
│   └── diagnostics.json
├── scripts/
│   ├── check_matrix.py
│   ├── probe_dmc_tasks.py
│   ├── run_matrix.py
│   ├── validate_run.py
│   ├── capture_milestone_checkpoints.py
│   ├── extract_representations.py
│   ├── analyze_representations.py
│   └── compare_paper.py
├── tests/
│   ├── test_matrix_contract.py
│   ├── test_matrix_runner.py
│   ├── test_representation_contract.py
│   └── test_result_aggregation.py
├── manifests/
│   ├── r2dreamer_SOURCE.json
│   ├── r2dreamer_identity.md
│   ├── screen/
│   └── formal/
└── results/
    ├── screen_summary.json
    ├── proprio_summary.json
    ├── vision_summary.json
    ├── representations/
    └── repro_dreamerv3_dmc_result_20261130.md
```

运行产物仍写入 `artifacts/` 或服务器 `runs/`，不进入 Git。

## 5. Global Constraints

- 主实现固定为 `6ef8646d807cd10ce0c88e10a7e943211e7fc44c`；
- r2dreamer 固定为 `becf3387a495e5291d2fc7af94763bebc2f9afef`；
- r2dreamer 对照必须显式设置 `model.rep_loss=dreamer`；
- Proprio：18 tasks、500K steps、action repeat 2、5 seeds；
- Vision：20 tasks、1M steps、action repeat 2、5 seeds；
- formal seeds 固定为 `0,1,2,3,4`；
- formal `envs=16`，`eval_episode_num=10`；
- screen seed 固定为 `0`；
- 论文任务 `Ball In Cup Catch` 在本仓库中写作 `dmc_cup_catch`；
- 每个 run 必须有独立 `run_id`、logdir、config hash、commit 和 GPU 记录；
- checkpoint 选择规则固定为预算末尾 `latest.pt`；
- 中间表征只采集代表性 Walker Walk，不扩成 190-run 全量；
- 中间表征 checkpoint：Proprio `125K/250K/500K`，Vision `250K/500K/1M`；
- 中间表征固定 `seed=0`、相同 10 个评价 episode、主实现与 r2dreamer 各一套；
- Cheetah Run 只分析最终 checkpoint，不保存中间 milestone；
- 诊断配置统一写入 `reproduction/configs/diagnostics.json`；
- open-loop 固定 context 5、horizons `1/5/15/45`；
- action sensitivity 固定每维扰动 `-0.5/+0.5`，不改变训练动作；
- 学习诊断只读取 checkpoint、评价数据和已有 metrics，不改变 actor/critic 输入；
- 原始表征使用 `.npz`，不保存 pickle 对象；所有 array 必须在 manifest 写 shape/dtype；
- 正式矩阵启动前冻结任务、配置、seed 和输出目录；
- 失败结果保留，不覆盖已存在 run；
- 自动 commit 允许，自动 push 不允许。

## 6. Review Focus

- `envs=4` 被当成论文协议：矩阵测试必须拒绝，formal 必须为 16。
- `dmc_ball_in_cup_catch` 被当成有效任务名：矩阵测试必须拒绝，仓库名必须是
  `dmc_cup_catch`。
- r2dreamer 默认 `r2dreamer` representation loss 被误当成 DreamerV3：对照配置测试
  必须要求 `model.rep_loss=dreamer`。
- 缺少某个 task/seed cell 仍被汇总：结果测试必须返回
  `INVALID_INCOMPLETE_EVAL`。
- 日志或 checkpoint 复用旧 run：runner 必须拒绝非空 run root。
- 两实现差异小于 seed 标准差：结果必须写 `INCONCLUSIVE`，不能选 winner。
- 预算末尾循环多执行一次不等于协议变更：manifest 同时记录请求预算和实际 logger 步数。
- milestone checkpoint 被覆盖或 episode 不一致：表征结果无效，不能比较训练阶段。

---

## Phase 3：对照实现与契约硬化

### Task 1：冻结 DMC 矩阵和论文目标

**Files:**
- Create: `reproduction/configs/dmc_dual_domain_matrix.json`
- Create: `reproduction/configs/dmc_paper_targets.json`
- Create: `reproduction/scripts/check_matrix.py`
- Create: `reproduction/tests/test_matrix_contract.py`

**Interfaces:**
- Consumes: [01_技术栈.md](../reproduction/01_技术栈.md) 中的 18/20 任务列表。
- Produces: `load_formal_matrix() -> dict` 和可执行矩阵 checker。

- [x] **Step 1: 写失败测试**

```python
def test_formal_matrix_uses_paper_protocol():
    matrix = load_formal_matrix()
    assert matrix["envs"] == 16
    assert matrix["eval_episode_num"] == 10
    assert matrix["formal_seeds"] == [0, 1, 2, 3, 4]
    assert len(matrix["domains"]["dmc_proprio"]["tasks"]) == 18
    assert len(matrix["domains"]["dmc_vision"]["tasks"]) == 20


def test_ball_in_cup_mapping():
    tasks = load_formal_matrix()["domains"]["dmc_proprio"]["tasks"]
    assert "dmc_cup_catch" in tasks
    assert "dmc_ball_in_cup_catch" not in tasks
```

- [x] **Step 2: 运行测试确认失败**

```bash
.venv/bin/python -m pytest reproduction/tests/test_matrix_contract.py -q
```

期望：因矩阵/加载器不存在而失败。

- [x] **Step 3: 创建矩阵、论文目标和 checker**

矩阵必须冻结：

```text
screen_seed = 0
formal_seeds = [0,1,2,3,4]
envs = 16
eval_episode_num = 10
dmc_proprio = 18 tasks, 500000 steps, action_repeat 2
dmc_vision = 20 tasks, 1000000 steps, action_repeat 2
```

- [x] **Step 4: 运行测试和 checker**

```bash
.venv/bin/python -m pytest reproduction/tests/test_matrix_contract.py -q
.venv/bin/python reproduction/scripts/check_matrix.py \
  --matrix reproduction/configs/dmc_dual_domain_matrix.json
```

期望：测试通过，checker 退出码 0。

- [x] **Step 5: Commit**

```bash
git add \
  reproduction/configs/dmc_dual_domain_matrix.json \
  reproduction/configs/dmc_paper_targets.json \
  reproduction/scripts/check_matrix.py \
  reproduction/tests/test_matrix_contract.py
git diff --cached --check
git commit -m "feat(dreamer): freeze DMC reproduction matrix"
```

### Task 2：固定并验证 r2dreamer 快照

**Files:**
- Create outside Git: `/home/bubble/水下机器人/third_party/reference/r2dreamer_becf3387/`
- Create: `reproduction/manifests/r2dreamer_SOURCE.json`
- Create: `reproduction/manifests/r2dreamer_identity.md`
- Create: `reproduction/tests/test_r2dreamer_identity.py`

**Interfaces:**
- Consumes: `r2dreamer@becf3387`，MIT license，`model.rep_loss` 开关。
- Produces: 无 `.git` 的可运行快照、文件 hash、对照身份 manifest。

- [ ] **Step 1: 写失败测试**

测试 `SOURCE.json` 的 repository/commit/license 和
`model.rep_loss=dreamer` 对照命令配置。

- [ ] **Step 2: 创建固定快照**

```bash
snapshot=/home/bubble/水下机器人/third_party/reference/r2dreamer_becf3387
staging=/tmp/r2dreamer-becf3387
git -c http.proxy=http://127.0.0.1:7897 \
  -c https.proxy=http://127.0.0.1:7897 \
  clone https://github.com/NM512/r2dreamer.git "$staging"
git -C "$staging" checkout becf3387a495e5291d2fc7af94763bebc2f9afef
mkdir -p "$snapshot"
git -C "$staging" archive \
  becf3387a495e5291d2fc7af94763bebc2f9afef | tar -xf - -C "$snapshot"
```

若目标目录已存在，先只读核对 SOURCE；不得覆盖已有不同 commit 快照。

- [ ] **Step 3: 写 SOURCE 和本地 README**

`SOURCE.json` 至少包含 repository、commit、retrieved_at、MIT license、关键文件
SHA-256、purpose。确认快照不包含 `.git/`。

- [ ] **Step 4: 创建独立 r2dreamer 环境**

```bash
uv venv --python 3.11 /home/bubble/水下机器人/.venvs/r2dreamer-becf3387
cd /home/bubble/水下机器人/third_party/reference/r2dreamer_becf3387
uv pip install \
  --python /home/bubble/水下机器人/.venvs/r2dreamer-becf3387/bin/python \
  -e ".[dmc]"
```

- [ ] **Step 5: 跑匹配 smoke**

```bash
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  /home/bubble/水下机器人/.venvs/r2dreamer-becf3387/bin/python train.py \
  env=dmc_proprio \
  env.task=dmc_walker_walk \
  seed=0 \
  device=cuda:0 \
  model.rep_loss=dreamer \
  env.env_num=1 \
  trainer.steps=2000 \
  trainer.eval_every=1000 \
  trainer.eval_episode_num=1 \
  logdir=artifacts/smoke/r2dreamer-20261130-proprio-walker-walk-s0
```

期望：进程退出 0，存在 `latest.pt`、TensorBoard/console 日志和有限评价指标。

- [ ] **Step 6: 提交身份和测试**

```bash
git add \
  reproduction/manifests/r2dreamer_SOURCE.json \
  reproduction/manifests/r2dreamer_identity.md \
  reproduction/tests/test_r2dreamer_identity.py
git diff --cached --check
git commit -m "test(dreamer): pin r2dreamer comparison snapshot"
```

**Gate 3A:** 主实现和 r2dreamer 均能以相同 Walker Walk 任务完成 smoke；否则记录
实现差异，不进入 screen。

---

## Phase 4：服务器环境与 1-seed screen

### Task 3：建立远端独立运行环境

**Files:**
- Create remotely: `/data/yhx/underwater-robotics/git/dreamerv3-torch.git`
- Create remotely: `/data/yhx/underwater-robotics/worktrees/dreamerv3-torch/`
- Create remotely: `/data/yhx/underwater-robotics/envs/dreamerv3-torch-py311/`
- Create: `reproduction/manifests/server_environment.md`

**Interfaces:**
- Consumes: 本地 clean commit 和 Phase 2 smoke 命令。
- Produces: 固定 commit 的独立服务器 worktree 与可运行环境。

- [ ] **Step 1: 只读检查服务器**

```bash
ssh -p 43127 yhx@152.136.183.51 \
  'hostname; nvidia-smi; df -h /data; df -i /data; ps -eo pid,etime,pcpu,pmem,cmd | grep dreamer.py | grep -v grep || true'
```

记录空闲 GPU、磁盘和已有 run。不得使用明显被其他用户占用的 GPU。

- [ ] **Step 2: 创建 bare repo**

只在用户明确批准远端写入后执行：

```bash
ssh -p 43127 yhx@152.136.183.51 \
  'test ! -e /data/yhx/underwater-robotics/git/dreamerv3-torch.git && mkdir -p /data/yhx/underwater-robotics/git && git init --bare /data/yhx/underwater-robotics/git/dreamerv3-torch.git'
```

- [ ] **Step 3: 配置 remote 并请求 push**

```bash
git remote add server \
  ssh://yhx@152.136.183.51:43127/data/yhx/underwater-robotics/git/dreamerv3-torch.git
git push server repro/dreamerv3-dmc
```

`git push` 必须单独获得用户明确批准。`origin` 是第三方上游，不得推送。

- [ ] **Step 4: 创建 worktree 和环境**

服务器从固定 branch 建立独立 worktree，环境装到 `/data/.../envs/`，不得修改旧
`src/plan_p1`。安装后记录 Python、Torch、GPU、OSMesa/EGL、git commit 和 clean 状态。

- [ ] **Step 5: 服务器 smoke**

在服务器用 2K-step Walker Walk smoke 验证：

- commit hash；
- CUDA 与显存；
- dm_control/MuJoCo；
- 日志、checkpoint、clean worktree；
- 实际 GPU 号和吞吐。

- [ ] **Step 6: Commit server manifest**

```bash
git add reproduction/manifests/server_environment.md
git diff --cached --check
git commit -m "docs(dreamer): record server reproduction environment"
```

**Gate 3B:** 服务器 smoke 正常退出，worktree clean，commit 固定。

### Task 3C：建立中间表征 artifact pipeline

**Files:**
- Create: `reproduction/configs/diagnostics.json`
- Create: `reproduction/scripts/capture_milestone_checkpoints.py`
- Create: `reproduction/scripts/extract_representations.py`
- Create: `reproduction/scripts/analyze_representations.py`
- Create: `reproduction/tests/test_representation_contract.py`
- Create: `reproduction/results/representations/representation_report.md`
- Create: `reproduction/results/representations/representation_manifest.json`

**Interfaces:**
- Consumes: 主实现/r2dreamer 的 Walker Walk screen，固定评价 episode 和 milestone steps。
- Produces: 供人工学习 RSSM 的原始数组、统计 CSV、图片和中文解释；不改变训练输入。

- [ ] **Step 1: 写失败测试**

```python
def test_checkpoint_milestones_match_domain():
    assert milestones("dmc_proprio") == [125_000, 250_000, 500_000]
    assert milestones("dmc_vision") == [250_000, 500_000, 1_000_000]


def test_representation_manifest_requires_shapes_and_dtype():
    manifest = load_representation_manifest()
    assert manifest["arrays"]["post_logit"]["shape"] == [500, 32, 32]
    assert manifest["arrays"]["post_logit"]["dtype"] == "float32"


def test_checkpoint_capture_rejects_non_milestone():
    assert should_copy(123_000, [125_000, 250_000, 500_000]) is False


def test_diagnostics_protocol_is_fixed():
    config = load_diagnostics_config()
    assert config["episodes"] == 10
    assert config["context_steps"] == 5
    assert config["open_loop_horizons"] == [1, 5, 15, 45]
    assert config["action_sensitivity_deltas"] == [-0.5, 0.5]


def test_effective_rank_rejects_empty_matrix():
    assert effective_rank(np.empty((0, 8))) is None
```

- [ ] **Step 2: 运行测试确认失败**

```bash
.venv/bin/python -m pytest reproduction/tests/test_representation_contract.py -q
```

- [ ] **Step 3: 实现 milestone checkpoint 捕获**

`capture_milestone_checkpoints.py` 监控 `metrics.jsonl` 和 `latest.pt`，在到达
`125K/250K/500K` 或 `250K/500K/1M` 时复制 checkpoint：

```text
artifacts/checkpoints/<run_id>/step_<step>.pt
```

只复制，不修改训练循环。目标文件已存在且 hash 不同则拒绝覆盖。

- [ ] **Step 4: 实现离线表征提取**

固定：

```text
seed = 0
episodes = 10
policy = eval/mode()
implementations = dreamerv3-torch, r2dreamer
walker_walk = 25%, 50%, 100% checkpoints
cheetah_run = final checkpoint only
```

每个 checkpoint 和每个 episode 保存：

```text
post.logit      [T, 32, 32]
post.stoch      [T, 1024]
post.mean       [T, 1024]
post.std        [T, 1024]
prior.logit     [T, 32, 32]
deter           [T, 512]
feat            [T, 1536]
action          [T, A]
action_logprob  [T]
reward          [T]
continuation    [T]
value           [T]
```

Vision 额外保存：

```text
observation_image        [T, 64, 64, 3]
reconstruction_image     [T, 64, 64, 3]
open_loop_prediction     [T, 64, 64, 3]
reconstruction_mse       [T]
open_loop_mse_by_horizon [H]
```

原始数组写入压缩 `.npz`：

```text
artifacts/representations/<run_id>/<checkpoint_step>/episode_<id>.npz
```

`.npz` 禁止保存 Python object；array 名、shape、dtype、单位和语义写入
`episode_<id>.json`。

- [ ] **Step 5: 生成学习用派生结果**

`analyze_representations.py` 生成：

- `feat` 的 PCA 二维轨迹，按 episode 和 checkpoint 着色；
- `feat` 的 effective rank 和 stable rank；
- `deter`、`stoch`、`feat` 的 mean/variance 和逐维 activation；
- `deter`/`stoch` 的 norm 随环境 step 变化；
- posterior 与 prior 的 KL；
- 每个 categorical code 的使用率、posterior entropy 和 dead category 比例；
- posterior-prior KL 随 rollout horizon 的变化；
- open-loop observation/reward error 在 `1/5/15/45` 步 horizon 的曲线；
- action 每维 `-0.5/+0.5` 扰动引起的 feature/reward/value 变化；
- action、reward、continuation、value 曲线；
- reward prediction error/calibration、continuation calibration、value prediction error；
- value 对离线 discounted return 的散点图和 one-step Bellman residual；
- action mean/std、saturation rate 和 temporal smoothness；
- 从 `metrics.jsonl` 提取的 loss、gradient norm、AGC clip、KL、entropy、UTD 和 FPS；
- 主实现与 r2dreamer 在同一 task/checkpoint/episode 上的指标差；
- Vision reconstruction 和 open-loop MSE；
- 多 step 原图/重建/open-loop 对照图。

已有 `metrics.jsonl` 必须原样汇总，不重复实现。至少包括：

```text
model_loss, height_loss, orientations_loss, velocity_loss,
reward_loss, cont_loss, kl, dyn_loss, rep_loss,
prior_ent, post_ent, actor_entropy, actor_loss, actor_grad_norm,
value_loss, value_grad_norm, imag_reward_* , imag_action_*,
target_* , value_* , update_count, dataset_size, fps
```

AGC clip fraction 若现有 telemetry 没有，记录 `TELEMETRY_MISSING`，不为学习报告修改
训练核心；UTD 可从 `update_count/dataset_size` 派生。reward/continuation calibration
使用固定 bin 的预测均值、真实均值、MAE 和 correlation；continuation 同时报告 Brier
score。value calibration 使用预测值与离线 discounted return 的 MAE、correlation
和 one-step Bellman residual。

effective rank 定义为中心化 `feat` 协方差矩阵奇异值 `s_i` 的熵指数：

```text
p_i = s_i / sum(s)
effective_rank = exp(-sum(p_i * log(p_i)))
```

categorical code 使用率按每个 `[category, code]` 的平均 posterior probability 计算；
当平均概率低于 `1/32` 时，该 code 在该 checkpoint 标记为 dead。

输出到：

```text
reproduction/results/representations/
├── plots/
├── index.html
├── checkpoint_metric_heatmap.csv
├── calibration.csv
├── metrics.csv
├── representation_report.md
├── representation_report.html
└── representation_manifest.json
```

- [ ] **Step 6: 写中文学习说明**

报告必须逐项解释：

- `deter`：循环状态记住了什么；
- `stoch`：当前离散随机潜变量；
- `posterior`：看过当前观测后的状态；
- `prior`：只根据历史动作预测的状态；
- `feat`：actor/critic/reward heads 实际读取的表征；
- KL：预测与实际观测之间的差异；
- posterior entropy/code usage：模型是否只使用少数离散 latent；
- effective rank：高维 feature 是否实际利用了多个方向；
- open-loop error：想象预测随 horizon 增加如何退化；
- reward/continue/value calibration：预测头是否只在训练分布内可靠；
- action sensitivity：改变动作时世界模型是否产生一致且有区分度的响应；
- Walker 与 Cheetah：表征是否只适配单一行走形态；
- 25%→50%→100%：哪些量趋于稳定，哪些仍变化。

报告不得把 PCA 接近解释成因果或语义等价，只写可观察现象、可能解释和证伪方式。

- [ ] **Step 7: 用现有 smoke checkpoint 做本地接口测试**

现有 smoke 只有最终 checkpoint。先以 `checkpoint_step=3000`、1 episode、
`seed=0` 跑通提取和绘图链路；该结果标记：

```text
learning_artifact: true
paper_comparison: false
```

- [ ] **Step 8: Commit**

```bash
git add \
  reproduction/configs/diagnostics.json \
  reproduction/scripts/capture_milestone_checkpoints.py \
  reproduction/scripts/extract_representations.py \
  reproduction/scripts/analyze_representations.py \
  reproduction/tests/test_representation_contract.py \
  reproduction/results/representations/representation_report.md \
  reproduction/results/representations/representation_manifest.json
git diff --cached --check
git commit -m "feat(dreamer): add intermediate representation artifacts"
```

原始 `.npz`、checkpoint、视频和大图不提交 Git。

**Gate 3C:** 测试通过；从现有 smoke checkpoint 成功提取固定 episode 的
posterior/prior/deter/stoch/feat，并能生成 PCA、KL 和中文报告。

### Task 4：运行主实现和 r2dreamer 的 1-seed screen

**Files:**
- Create: `reproduction/configs/r2dreamer_comparison_screen.json`
- Create: `reproduction/scripts/validate_run.py`
- Create: `reproduction/manifests/screen/*.yaml`
- Create: `reproduction/results/screen_summary.json`

**Interfaces:**
- Consumes: 冻结矩阵、主实现和 r2dreamer 环境。
- Produces: Walker 的四组演化 screen、Cheetah 的四组最终 checkpoint screen，
  共八个 run 和实现差异摘要。

- [ ] **Step 1: 运行主实现 Proprio Walker Walk**

```bash
: "${DREAMER_GPU:?set to the exact free GPU id from the immediately preceding audit}"
export SCREEN_RUN_ROOT=/data/yhx/underwater-robotics/runs/dreamerv3-torch/20261130-screen
export SCREEN_CHECKPOINT_ROOT=/data/yhx/underwater-robotics/checkpoints/dreamerv3-torch/20261130-screen
.venv/bin/python reproduction/scripts/capture_milestone_checkpoints.py \
  --run-dir "$SCREEN_RUN_ROOT/proprio-walker-walk-s0" \
  --domain dmc_proprio \
  --output-root "$SCREEN_CHECKPOINT_ROOT/proprio-walker-walk-s0" &
capture_pid=$!
xvfb-run -a .venv/bin/python dreamer.py \
  --configs dmc_proprio \
  --task dmc_walker_walk \
  --seed 0 \
  --steps 500000 \
  --eval_episode_num 10 \
  --envs 16 \
  --device "cuda:$DREAMER_GPU" \
  --logdir "$SCREEN_RUN_ROOT/proprio-walker-walk-s0"
wait "$capture_pid"
```

- [ ] **Step 2: 运行主实现 Vision Walker Walk**

同协议改成：

```text
--configs dmc_vision
--steps 1000000
```

Vision run 前同样启动 checkpoint monitor，milestones 为 `250K/500K/1M`。

- [ ] **Step 3: 运行 r2dreamer Proprio/Vision Walker Walk**

分别使用：

```text
model.rep_loss=dreamer
env=dmc_proprio | dmc_vision
env.task=dmc_walker_walk
env.env_num=16
seed=0
trainer.eval_episode_num=10
```

不覆盖主实现结果，使用独立 logdir。每个 run 同时启动 checkpoint monitor，
milestones 必须与对应旧实现完全相同。

- [ ] **Step 3B: 运行 Cheetah Run 最终 checkpoint screen**

对主实现和 r2dreamer 分别运行：

```text
dmc_proprio: task=dmc_cheetah_run, steps=500000
dmc_vision:  task=dmc_cheetah_run, steps=1000000
seed = 0
envs = 16
eval_episode_num = 10
```

Cheetah 只保留最终 checkpoint，不启动 milestone monitor。其他配置与 Walker 对应域
完全一致。

- [ ] **Step 4: 验证 run**

```bash
.venv/bin/python reproduction/scripts/validate_run.py \
  --run-root "$SCREEN_RUN_ROOT" \
  --manifest-root reproduction/manifests/screen \
  --expected-task dmc_walker_walk \
  --expected-task dmc_cheetah_run \
  --expected-seed 0
```

验证 checkpoint、有限 metrics、complete evaluation 和 manifest。
同时检查 Walker milestone checkpoint 数量和 SHA-256，以及 Cheetah 最终 checkpoint。

- [ ] **Step 5: 汇总 screen**

`screen_summary.json` 记录八个 run 的实际 steps、wall time、FPS、GPU、显存、
eval episode 数、最近 eval return、实现来源和 checkpoint manifest。

- [ ] **Step 6: Commit**

```bash
git add \
  reproduction/configs/r2dreamer_comparison_screen.json \
  reproduction/scripts/validate_run.py \
  reproduction/manifests/screen \
  reproduction/results/screen_summary.json
git diff --cached --check
git commit -m "feat(dreamer): record DMC implementation screen"
```

**Gate 4:** 八个 screen（Walker 4 + Cheetah 4）都有完整评价且无 NaN/Inf；
Walker milestone 完整，Cheetah 最终 checkpoint 存在；主实现与 r2dreamer 的
吞吐/显存可解释。此时停止，向用户报告预计 formal GPU 小时并请求正式矩阵启动批准。

---

## Phase 5：DMC formal 双域

### Task 5：实现有保护的矩阵 runner

**Files:**
- Create: `reproduction/scripts/run_matrix.py`
- Create: `reproduction/configs/dmc_eligible_cells.jsonl`
- Create: `reproduction/tests/test_matrix_runner.py`

**Interfaces:**
- Consumes: `dmc_dual_domain_matrix.json` 和 screen 结果。
- Produces: 可恢复、拒绝覆盖、逐 cell 记录 GPU/config/seed 的 runner。

- [ ] **Step 1: 写失败测试**

测试至少包括：

```python
def test_runner_expands_all_proprio_cells():
    cells = expand_cells(load_formal_matrix(), "dmc_proprio")
    assert len(cells) == 18 * 5


def test_runner_rejects_nonempty_run_root(tmp_path):
    (tmp_path / "existing").write_text("x")
    assert run_guard(tmp_path) == "REFUSE_NONEMPTY"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
.venv/bin/python -m pytest reproduction/tests/test_matrix_runner.py -q
```

- [ ] **Step 3: 实现 runner**

runner 只负责展开矩阵、选择空闲 GPU、启动固定命令、记录 PID、日志和 manifest；
不得修改 task、seed、预算或成功定义。每次最多一个 run 占一张 GPU。

- [ ] **Step 4: 跑 3-cell dry run**

只选择 Proprio 3 个 `(task, seed=0)` cell，1K steps，验证恢复、拒绝覆盖和 manifest。
该 dry run 标记 `dry_run`，不能进入正式结果。

- [ ] **Step 5: Commit**

```bash
git add \
  reproduction/scripts/run_matrix.py \
  reproduction/configs/dmc_eligible_cells.jsonl \
  reproduction/tests/test_matrix_runner.py
git diff --cached --check
git commit -m "feat(dreamer): add guarded DMC matrix runner"
```

### Task 6：运行 Proprio 18×5

**Files:**
- Create: `reproduction/manifests/formal/proprio/*.yaml`
- Create: `reproduction/results/proprio_summary.json`
- Create: `reproduction/results/proprio_summary.csv`

**Interfaces:**
- Consumes: Gate 4 的正式启动批准和 guarded runner。
- Produces: 90 个有效 formal cells。

- [ ] **Step 1: 启动前冻结配置**

固定 tasks、seeds `0..4`、500K、envs 16、eval 10、checkpoint=`latest.pt`、GPU 列表
和 run root，生成 `eligible_cells.jsonl` 的 sha256。

- [ ] **Step 2: 再次审计服务器**

重新运行 GPU、磁盘、worktree clean、commit 和已有进程检查。

- [ ] **Step 3: 启动 90 runs**

按空闲 GPU 分配，不覆盖目录；失败 run 保留日志，只按同配置重跑缺失 cell。

- [ ] **Step 4: 汇总 18 tasks × 5 seeds**

输出每 task mean/std、总体 mean/median 和完整 coverage。

- [ ] **Step 5: 验证**

```bash
.venv/bin/python reproduction/scripts/validate_run.py \
  --matrix reproduction/configs/dmc_dual_domain_matrix.json \
  --domain dmc_proprio \
  --manifest-root reproduction/manifests/formal/proprio
```

期望：90/90；否则 `INVALID_INCOMPLETE_EVAL`。

- [ ] **Step 6: Commit 小型摘要**

只提交 manifest 索引、summary JSON/CSV 和结果说明；checkpoint、日志、TensorBoard
和视频留在服务器。

### Task 7：运行 Vision 20×5

**Files:**
- Create: `reproduction/manifests/formal/vision/*.yaml`
- Create: `reproduction/results/vision_summary.json`
- Create: `reproduction/results/vision_summary.csv`

**Interfaces:**
- Consumes: Proprio 完成或至少独立 GPU 资源确认；共同 runner/schema。
- Produces: 100 个有效 formal cells。

- [ ] **Step 1: 冻结 Vision 配置**

固定 20 tasks、seeds `0..4`、1M、envs 16、eval 10 和 checkpoint rule。

- [ ] **Step 2: 启动 GPU 核验**

重新检查 GPU、磁盘、进程和 worktree；不得用 Proprio 结果好坏修改 Vision 配置。

- [ ] **Step 3: 启动 100 runs**

独立 run root；渲染错误记 `INVALID_RENDER`，不写成算法 FAIL。

- [ ] **Step 4: 汇总和验证**

期望 20 tasks × 5 seeds = 100/100。缺项不能进入论文对照。

- [ ] **Step 5: Commit 小型摘要**

提交 manifest 索引、summary JSON/CSV 和必要 trace，不提交视频/checkpoint。

**Gate 5:** Proprio 90/90 且 Vision 100/100 有效，或用明确标签阻止进入结论。

---

## Phase 6：论文对照与 Research 收口

### Task 8：生成最终复现报告

**Files:**
- Create: `reproduction/scripts/compare_paper.py`
- Create: `reproduction/tests/test_result_aggregation.py`
- Create: `reproduction/results/repro_dreamerv3_dmc_result_20261130.md`
- Create: `reproduction/results/reproduction_manifest.md`
- Modify: `research/LEDGER.jsonl`

**Interfaces:**
- Consumes: 论文 Table 11/12、90+100 formal cells、八个 screen 和全部 manifests。
- Produces: 唯一复现分类、逐任务对照、图、限制和下一阶段决策。

- [ ] **Step 1: 写失败测试**

```python
def test_missing_cell_is_invalid():
    assert classify_coverage(89, 90) == "INVALID_INCOMPLETE_EVAL"


def test_zero_based_relative_error():
    assert relative_error(880.0, 800.0) == 0.1


def test_seed_noise_marks_inconclusive():
    assert classify_implementation_gap(0.5, seed_std=1.0) == "INCONCLUSIVE"
```

- [ ] **Step 2: 实现对照器**

输出 paper/reproduced mean、std、绝对/相对误差，以及 task mean/median。

- [ ] **Step 3: 应用冻结阈值**

```text
coverage = 100%
无 NaN/Inf
benchmark task mean/median 相对误差 <= 10%
>=80% tasks: abs(repro - paper) <= max(20, 0.15 * paper)
```

分类只能是：

- `REPRODUCED`
- `DATA_MISMATCH`
- `INVALID_INCOMPLETE_EVAL`
- `FAILED_RUNTIME`

- [ ] **Step 4: 比较主实现与 r2dreamer screen**

差异超过 seed noise 时写实现差异；小于 seed noise 时写 `INCONCLUSIVE`，不选 winner。

- [ ] **Step 5: 写 result、manifest 和 ledger**

Result 必须区分：

- 上游事实；
- 本实现实际结果；
- 与论文差异；
- 可解释与不可解释部分；
- 下一步是 formal 重跑、实现修正还是停止。

- [ ] **Step 6: 最终检查**

```bash
.venv/bin/python -m pytest reproduction/tests -q
python3 /home/bubble/水下机器人/scripts/check_research_ledger.py \
  --goal REPRO-DREAMERV3-DMC-P3P6 \
  --goal-doc docs/goals/repro_dreamerv3_dmc_phase3_6_20261130.md \
  --strict \
  --require-result
git diff --check
```

- [ ] **Step 7: Commit**

```bash
git add \
  reproduction/scripts/compare_paper.py \
  reproduction/tests/test_result_aggregation.py \
  reproduction/results/repro_dreamerv3_dmc_result_20261130.md \
  reproduction/results/reproduction_manifest.md \
  reproduction/results/proprio_summary.json \
  reproduction/results/vision_summary.json \
  research/LEDGER.jsonl
git diff --cached --check
git commit -m "docs(dreamer): report DMC dual-domain reproduction"
```

不自动 push。

## 7. Gate

| Gate | 检查 | 通过条件 | 失败标签 |
|---|---|---:|---|
| G3A | 双实现 smoke | 两实现均退出 0，metrics 有限 | `IMPLEMENTATION_SMOKE_FAIL` |
| G3B | 服务器环境 | clean worktree、固定 commit、GPU/渲染可用 | `SERVER_ENV_INVALID` |
| G3C | 中间表征 pipeline | smoke checkpoint 可提取基础张量并生成诊断配置 | `REPRESENTATION_INVALID` |
| G4 | 1-seed screen | 8/8 完成、Walker milestone/Cheetah final 完整且无 NaN/Inf | `SCREEN_INVALID` |
| G5-P | Proprio formal | 90/90 cells | `INVALID_INCOMPLETE_EVAL` |
| G5-V | Vision formal | 100/100 cells | `INVALID_INCOMPLETE_EVAL` |
| G6 | 论文对照 | coverage、阈值和分类完整 | `DATA_MISMATCH` |

## 8. 停止与升级

- Gate 3A/3B 依赖错误：直接诊断系统和环境，不触发 autoresearch；
- 同一 Gate 连续失败两次：写 blocker、两个 hypothesis、reading note、最小
  falsification 和 ledger decision；
- Proprio/Visual formal 中单个 run 失败：保留日志并补同配置缺失 cell；
- 任一域 coverage 不完整：不得写论文 PASS；
- 两实现差异小于 seed 噪声：写 `INCONCLUSIVE`；
- 预计 formal 资源超出服务器可用容量：停止并请求用户决定缩矩阵或换节点。

## 9. Git 与执行权限

- 允许自动 commit；
- 禁止 `git add -A`；
- 每次提交前运行 `git diff --cached --check`；
- `git push`、创建服务器 bare repo、启动 190 个 formal run 都需要用户明确确认；
- 不向 `origin` 推送，因为它是第三方上游；
- 不提交 checkpoint、replay、TensorBoard、视频和大型日志。

## 10. Goal 模式提示词

```text
你现在执行 Goal REPRO-DREAMERV3-DMC-P3P6：根据
/home/bubble/水下机器人/开源复现/dreamerV3/docs/goals/repro_dreamerv3_dmc_phase3_6_20261130.md
完成 r2dreamer 对照、8×4090 screen、DMC Proprio 18×5、DMC Vision 20×5
和论文 Table 11/12 对照。

先读：
1. /home/bubble/.codex/AGENTS.md
2. /home/bubble/水下机器人/AGENTS.md
3. /home/bubble/水下机器人/research/README.md
4. /home/bubble/水下机器人/research/STATE.md
5. /home/bubble/水下机器人/总协调/doc/governance/CODE_STYLE.md
6. /home/bubble/水下机器人/总协调/doc/governance/EXPERIMENT_EFFICIENCY.md
7. /home/bubble/水下机器人/总协调/doc/governance/REMOTE_CODE_SYNC.md
8. /home/bubble/水下机器人/开源复现/dreamerV3/docs/reproduction/00_项目背景.md
9. /home/bubble/水下机器人/开源复现/dreamerV3/docs/reproduction/01_技术栈.md
10. /home/bubble/水下机器人/开源复现/dreamerV3/docs/reproduction/02_执行计划.md
11. /home/bubble/水下机器人/开源复现/dreamerV3/docs/goals/repro_dreamerv3_dmc_phase3_6_20261130.md

冻结事实：
- 主实现 commit 6ef8646d807cd10ce0c88e10a7e943211e7fc44c；
- r2dreamer commit becf3387a495e5291d2fc7af94763bebc2f9afef；
- r2dreamer 对照必须 model.rep_loss=dreamer；
- Proprio 18 tasks × 500K × seeds 0–4；
- Vision 20 tasks × 1M × seeds 0–4；
- formal envs=16，eval_episode_num=10；
- screen seed=0；
- Ball In Cup Catch 写作 dmc_cup_catch。
- Walker Walk 保存 25%/50%/100% checkpoint；Cheetah Run 只保存最终 checkpoint；
- 诊断配置固定 10 episodes、context 5、open-loop horizons 1/5/15/45、
  action sensitivity ±0.5。

执行顺序：
1. 先运行 tests、checker 和只读服务器审计；
2. 完成 r2dreamer/主实现 smoke；
3. 完成中间表征 pipeline，并用现有 smoke checkpoint 做本地接口测试；
4. 完成服务器环境与八个 1-seed screen：Walker 四组保存 25%/50%/100% milestone，
   Cheetah 四组只保存最终 checkpoint；
5. 离线提取固定评价 episode 的 posterior、prior、deter、stoch、feat、
   action/value/reward 和 Vision 重建；计算 effective rank、code usage、dead latent、
   KL-horizon、open-loop、reward/continue/value calibration、action sensitivity、
   action smoothness/saturation、训练健康度和实现差异，生成中文学习报告；
6. 到 Gate 4 停止，报告 screen、表征检查、GPU 小时估计和待启动矩阵，等待用户批准；
7. 用户批准后才启动 90-run Proprio 和 100-run Vision；
8. 完成论文对照、representation result、manifest 和 Research Ledger。

硬约束：
- 允许自动 commit，不自动 push；
- push、远端写入和 formal 长跑前分别请求明确批准；
- 不修改 Dreamer 核心算法、任务、seed、预算或阈值；
- 不覆盖旧 run，不删除失败日志；
- screen/smoke 不能写成 formal 或论文复现结论；
- 同一 Gate 连续失败两次才进入 autoresearch；
- 禁止 git add -A。

开始时先回复：已读文件、当前分支/commit、环境状态、服务器与 GPU 状态、本轮最小
动作、下一停止 Gate，以及明确不做什么。然后按文档执行。
```
