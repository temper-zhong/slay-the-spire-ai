# 接口与训练基础设施调研

调研时间：2026-12-09。以下是第三方项目的公开说明，不是本项目的测试成绩。

## 真实游戏接口

[CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) 通过标准输入/输出传递 JSON 状态和文本动作。依赖游戏、ModTheSpire 与 BaseMod。外部进程先发送 `ready`，随后接收游戏状态并返回如 `play`、`end`、`choose`、`potion` 的指令。

[spirecomm](https://github.com/ForgottenArbiter/spirecomm) 为该协议提供 Python 状态与动作封装。

## 可复用的训练系统

[AscensionAI](https://github.com/JustinoChan/AscensionAI) 使用 MIT 许可证，面向一代 Ironclad，包含模仿学习、带动作掩码的 PPO、真实游戏数据收集及固定种子评估。它通过运行中的游戏采样，速度受游戏本身限制。项目自己的 README 尚未报告完整胜局；不能将它当作现成的强力通关模型。

## 快速模拟器候选

[sts_lightspeed 扩展分支](https://github.com/bpblakely/sts_lightspeed) 与 [sts-lightspeed-toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit) 提供面向一代 V2.3.4 的模拟与 Python 环境。源码说明需要 CMake 与 C++17 编译器，Windows 构建示例使用 Visual Studio 2022。

该分支声明了与真实游戏仍存在差异的已知案例。采用前要锁定版本，并进行真实游戏回放验证；其公开样例权重与其他人的训练指标不作为本项目成绩。

用户已选择真实游戏 Mod 后端。本项目采用固定提交版本的 AscensionAI 作为基础，来源和许可证记录在 `THIRD_PARTY.md`。模拟器路线暂不构建。
