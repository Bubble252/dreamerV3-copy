# DreamerV3 复现源码身份

**记录日期**：2026-11-30<br>
**本地路径**：`/home/bubble/水下机器人/开源复现/dreamerV3`<br>
**本地分支**：`repro/dreamerv3-dmc`

## 主实现

| 字段 | 值 |
|---|---|
| Repository | `https://github.com/NM512/dreamerv3-torch` |
| Commit | `6ef8646d807cd10ce0c88e10a7e943211e7fc44c` |
| 上游日期 | 2026-03-08 |
| 根许可证 | MIT |
| Remote | `origin https://github.com/NM512/dreamerv3-torch.git` |

上游 README 明确声明该实现早于 DreamerV3 后续更新，并推荐 `r2dreamer`。本项目保留
该 commit 作为指定主实现；`r2dreamer` 只能作为独立的当前实现对照。

## 论文

| 字段 | 值 |
|---|---|
| Title | *Mastering Diverse Domains through World Models* |
| arXiv | `2301.04104v2` |
| Version date | 2024-04-17 |
| DMC Proprio | 18 tasks, 500K steps, action repeat 2, 5 seeds |
| DMC Vision | 20 tasks, 1M steps, action repeat 2, 5 seeds |

## 对照实现

| 字段 | 值 |
|---|---|
| Repository | `https://github.com/NM512/r2dreamer` |
| Commit | `becf3387a495e5291d2fc7af94763bebc2f9afef` |
| 根许可证 | MIT |
| 用途 | 当前 PyTorch DreamerV3 实现的工程对照，不替换主实现 |

## 关键文件 SHA-256

```text
479ecad6242d10e708837e0c2a2a705c09d0a103bfcb9c316c05b9aa1e94d1ac  README.md
0ba507eef85532d60d0e189b2728ce47b80a738de4ed0cf97da51e14feeb72ad  dreamer.py
6ddfa13ed0f0329a7dd079a01c80ac5eca3cca2238ee01c5f6b2bf3b13762779  configs.yaml
e24ca4701ac0e3ecc7a9c65fc2c1079b37d697d6e90f0206f3c84d58453d3cd9  requirements.txt
```

## 当前源码状态

- 上游源码没有修改；
- 仅新增 `docs/`、`reproduction/`、`research/` 和本地执行 workspace；
- 正式 run 前必须再次核对上述 commit 和关键文件 hash。
