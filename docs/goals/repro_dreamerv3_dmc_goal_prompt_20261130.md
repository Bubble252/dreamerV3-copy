# REPRO-DREAMERV3-DMC Goal 模式提示词

**日期**：2026-11-30<br>
**用途**：粘贴到 Goal 模式，启动 DreamerV3 DMC 复现的第一轮执行。

```text
你现在执行目标 REPRO-DREAMERV3-DMC：在
/home/bubble/水下机器人/开源复现/dreamerV3 复现 DreamerV3 的 DMC Proprio
和 DMC Vision 实验，并在原生 Gate 通过后再评估水下迁移。

先按顺序读取：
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

冻结事实：
- 主实现是 dreamerv3-torch commit
  6ef8646d807cd10ce0c88e10a7e943211e7fc44c；
- r2dreamer 只作当前实现对照，commit
  becf3387a495e5291d2fc7af94763bebc2f9afef；
- DMC Proprio：18 tasks、500K steps、action repeat 2；
- DMC Vision：20 tasks、1M steps、action repeat 2；
- 论文协议为每域 5 seeds，本项目固定 seeds 0,1,2,3,4；
- formal 显式 envs=16，eval_episode_num=10；
- 主仓库默认 envs=4，不能把默认值冒充论文协议；
- 本机 RTX 4060 8GB 只做 smoke，正式实验放 8×4090。

本次 Goal 的第一轮范围：
1. 只执行 Phase 0–2；
2. 先核验当前分支、源码身份和文档；
3. 创建独立 Python 3.11 环境；
4. 跑 dmc_walker_walk Proprio 的 2K-step smoke；
5. 写 manifest，报告日志、eval_return、checkpoint、耗时和所有失败；
6. 到此停止，等待用户批准后再进入 r2dreamer 对照和远端 screen。

硬约束：
- 不改上游 dreamer.py、configs.yaml 和 envs/，除非有明确阻断 smoke 的证据；
- 不用根环境或服务器业务环境覆盖本项目；
- 不自动 commit、push，不删除失败日志；
- 不把 smoke 写成论文复现；
- 不启动 500K/1M 正式训练；
- smoke 失败先判断依赖、OpenGL、路径或配置 typo；只有同一 Gate 连续失败两次
  才进入 autoresearch；
- 每个阶段只 add 明确文件，禁止 git add -A。

开始时先回复：已读文件、当前 commit、环境状态、GPU/磁盘状态、本轮将执行的
最小命令、明确不做什么。然后按计划逐步执行；遇到需要 push、长训练、改上游源码
或新增权责时停止并请求用户批准。
```
