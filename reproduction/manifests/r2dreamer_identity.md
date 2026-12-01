# r2dreamer 对照实现身份

**日期**：2026-11-30<br>
**快照**：`/home/bubble/水下机器人/third_party/reference/r2dreamer_becf3387`<br>
**用途**：DreamerV3 当前 PyTorch 实现的工程对照，不替换主实现。

## 来源

| 字段 | 值 |
|---|---|
| Repository | `https://github.com/NM512/r2dreamer` |
| Commit | `becf3387a495e5291d2fc7af94763bebc2f9afef` |
| Retrieved | 2026-11-30 |
| License | MIT |
| Git metadata | 快照不包含 `.git/` |

## 对照协议

r2dreamer 配置默认 `model.rep_loss: r2dreamer`。为了做 DreamerV3 对照，所有相关
运行必须显式覆盖：

```text
model.rep_loss=dreamer
```

必须与主实现匹配：

```text
task=dmc_walker_walk
seed=0
env.env_num=16 for screen
action_repeat=2
eval_episode_num=10
```

## 证据

- `SOURCE.json`：固定来源和关键文件 SHA-256；
- `reproduction/tests/test_r2dreamer_identity.py`：身份和哈希契约；
- 快照根目录原 `LICENSE` 保留。
