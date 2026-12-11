# 无头模拟器构建

后端使用 [bpblakely/sts_lightspeed](https://github.com/bpblakely/sts_lightspeed) 的四角色分支，通过本机 Python 加载 `sts_env` 原生扩展。实况训练依然使用 CommunicationMod，两个后端分别保存权重。

在项目根目录，准备现有 `.venv` 使用的 x64 Python 和以下项目内构建依赖。

```powershell
git clone --recurse-submodules https://github.com/bpblakely/sts_lightspeed.git runtime/sts_lightspeed
git -C runtime/sts_lightspeed checkout 482b3ef29c93746ada7d6fd0fd16885d7cc30b1f
git -C runtime/sts_lightspeed submodule update --init --recursive
.\.venv\Scripts\python.exe -m pip install --target runtime/headless-tools/python cmake==4.5.1 ninja==1.13.2 pybind11==3.1.0
```

把 [LLVM-MinGW 20261117 Windows x64 UCRT 压缩包](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261117) 解压到 `runtime/headless-tools/`，保留压缩包内的版本目录。然后构建并检查 Python 接口。

```powershell
.\scripts\build_headless.ps1
.\.venv\Scripts\python.exe headless.py check
.\.venv\Scripts\python.exe fleet.py start --backend headless
.\.venv\Scripts\python.exe fleet.py status --backend headless
```

每个角色从自己的 `policy_headless.pt` 恢复模型和优化器。程序首轮更新后以及每五次更新保存一次，正常停止时再保存进度。模拟器统计用于训练诊断。原版游戏表现需要另做迁移评估。

日常训练逐局记录实际进入采样的种子，保存在角色目录的 `data/seed_history/headless/`。奖励实验在每个分支的检查点旁创建同名 `.seeds/` 目录，报告中的 `seed_history` 指向它，`seed_run_id` 对应记录内的 `run_id`。每满 10,000 条无损压缩，用根目录的 `seed_history.py <目录>` 导出。留出评估的种子继续随评估结果保存。

## 奖励 A/B 实验

```powershell
.\.venv\Scripts\python.exe scripts/headless_reward_ab.py --character IRONCLAD --updates 48 --repeats 2 --eval-games 100
```

A 使用现有无头奖励，B 使用实况 `v2` 的公式移植版。每轮两组共用同一份起始模型和优化器、训练种子及决策步数。评估用固定的留出种子和贪心策略，记录最终楼层、到达第二幕、通关和达到步数上限的次数。每个种子只统计初始的一局。

修改 `headless_rewards.py` 里的 `v2` 可以测试另一套奖励。报告、起始快照和实验检查点保存在角色目录的 `reports/headless_reward_ab_*/` 下。现有训练任务继续使用默认奖励。

四角色基线与故障机器人、观者的配对 2.0 可同时启动。

```powershell
.\.venv\Scripts\python.exe scripts/headless_reward_fleet.py --games 1000 --eval-games 1000
```

每路达到 1,000 次训练尝试后退出，最后一批里同一步结束的尝试一并记录。正常终局、4,000 步截断及训练决策步数分开报告。故障机器人和观者的 A/B 在各自相同的 1,000 个留出种子上评估。结果在 `reports/headless_reward_fleet_*/summary.json`，实验权重与日常训练权重分别保存。

续跑已完成的六路实验时，`--resume` 指向上一轮报告目录，`--games` 是每路累计目标。每路加载自己的最终模型和优化器，保留已完成的次数，并从新一批训练种子开始。续跑生成独立报告，便于和上一阶段对照。

启动新的训练时可用 `--eval-games 10000` 设置最终评估规模。对已启动的训练，可运行 `scripts/extend_headless_evaluation.py <报告目录> --games 10000`。它等每组保存最终权重，核对并复用原有种子结果，再补齐新种子。扩展报告写入该次实验的 `evaluation_10000/summary.json`。


## 静默猎手 A 的弃牌调整上限

从已完成的六路实验创建持续训练时，可为静默猎手 A 设置固定张数弃牌的调整上限。将示例中的报告目录换成自己的六路实验目录。

```powershell
.\.venv\Scripts\python.exe scripts/headless_continuous_fleet.py --source 'reports/headless_reward_fleet_示例' --silent-discard-adjustment-limit 5
```

达到 5 次调整后，系统会继续补选至牌面规定的张数，然后只开放确认。报告进度与检查点的种子日志分段记录这个设置。
