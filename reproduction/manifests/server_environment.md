# DMC 复现服务器环境

**记录日期**：2026-12-01<br>
**节点**：`zhulab3-AS-4125GS-TNRT`、8×NVIDIA GeForce RTX 4090<br>
**状态**：`GATE_3B_PASS`

## 固定源码

| 实现 | 远端路径 | Commit | 状态 |
|---|---|---|---|
| 主实现 | `/data/yhx/underwater-robotics/worktrees/dreamerv3-torch/repro-p3p6-398ae0b` | `69ff693e3e414bda74d8692bf22a4592eb92c23d` | clean |
| r2dreamer 对照 | `/data/yhx/underwater-robotics/third_party/reference/r2dreamer_becf3387` | `becf3387a495e5291d2fc7af94763bebc2f9afef` | 无 `.git/`，固定快照 |

主实现的 `README.md`、`dreamer.py`、`configs.yaml`、`requirements.txt` 与本地固定
commit 哈希一致。r2dreamer 的 `LICENSE`、`pyproject.toml`、`train.py` 和两个 DMC
配置与 `SOURCE.json` 哈希一致。

## 远端 Git 布局

```text
bare:     /data/yhx/underwater-robotics/git/dreamerv3-torch.git
worktree: /data/yhx/underwater-robotics/worktrees/dreamerv3-torch/repro-p3p6-398ae0b
```

本地分支 `repro/dreamerv3-dmc` 已推送到独立 `server` remote；未向第三方 `origin`
推送。由于本地上游是 shallow clone，新建 bare repo 仅启用了
`receive.shallowUpdate=true`。

## Python 环境

| 实现 | 环境路径 | Python | Torch | DMC 栈 |
|---|---|---|---|---|
| 主实现 | `/data/yhx/underwater-robotics/envs/dreamerv3-torch-py311` | 3.11.13 | 2.4.1+cu121 | dm_control 1.0.9、MuJoCo 2.3.5、gym 0.22.0 |
| r2dreamer | `/data/yhx/underwater-robotics/envs/r2dreamer-becf3387` | 3.11.13 | 2.8.0+cu128 | dm_control 1.0.28、MuJoCo 3.3.0、gymnasium 1.2.0 |

两套环境独立安装。主环境额外安装 `pytest==8.3.5` 用于复现外围测试。

## 系统与硬件检查

- CUDA 对两套环境均可用，检测到 8 张 RTX 4090。
- `libOSMesa.so.8`、`libGL.so.1` 与 NVIDIA EGL 库存在。
- 两套环境均成功渲染 Walker Walk 的 `64×64×3 uint8` 图像。
- 启动 smoke 时 GPU 2 空闲；使用 `cuda:2`，未占用已有高利用率 GPU。
- `/data` 启动前可用约 728G，安装后约 707G。

## 外围测试

```bash
cd /data/yhx/underwater-robotics/worktrees/dreamerv3-torch/repro-p3p6-398ae0b
R2DREAMER_SNAPSHOT=/data/yhx/underwater-robotics/third_party/reference/r2dreamer_becf3387 \
  /data/yhx/underwater-robotics/envs/dreamerv3-torch-py311/bin/python \
  -m pytest reproduction/tests -q
```

结果：`17 passed in 1.45s`。首次远端执行发现身份测试把本地绝对路径写死，已改为支持
`R2DREAMER_SNAPSHOT` 环境变量，并在本地与远端重新验证。

## 服务器 smoke

### 主实现

```text
run: /data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-p3p6/smoke/main-proprio-walker-walk-s0
requested trainer steps: 2000
observed logger steps: 15000
eval_return: 73.9305419921875
eval_length: 500
eval_episodes: 1
nonfinite metrics: 0
latest.pt sha256: bf9137ce984a68bc31a72accd0afddd1f20b9091e7f9a6705f2c509146df5278
```

主实现 smoke 因 `dreamer.py` 的 `action_repeat` 与 `eval_every` 除法，实际 logger step
高于请求值；该事实记录在 manifest 中，不把 smoke 当作 paper budget。

### r2dreamer

```text
run: /data/yhx/underwater-robotics/runs/dreamerv3-torch/20261201-p3p6/smoke/r2-proprio-walker-walk-s0
requested trainer steps: 2000
last observed logger step: 1000
eval_return: 21.894058227539062 -> 22.77228355407715
eval_length: 500
eval_episodes: 1
nonfinite metrics: 0
latest.pt sha256: 1b9cc1f7eba5d1c87895d9db2bf75c2aafb1c3e7b2eee6478f48c15a801e3b45
```

运行命令显式包含 `model.rep_loss=dreamer`、`env.env_num=1`、
`trainer.eval_episode_num=1`，Hydra 解析后的配置同时记录在 run 目录。

## Gate 3B 结论

- [x] 固定 commit 的独立 worktree clean；
- [x] 两套环境与 CUDA/OSMesa 可用；
- [x] 主实现与 r2dreamer Walker Walk smoke 退出 0；
- [x] `latest.pt`、TensorBoard、`metrics.jsonl` 存在且指标有限；
- [x] 未写入旧 `src/plan_p1`，未覆盖已有 run。

结论：`GATE_3B_PASS`。正式 screen 前仍需重新审计空闲 GPU 和磁盘。
