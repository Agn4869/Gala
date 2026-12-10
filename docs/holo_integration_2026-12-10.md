# Gala：Holo 生态集成路线与研究存档

日期：2026-12-10。本文是增量研究计划，不替换原有 roadmap，不代表功能已经实现。

## 1. 保留已有成果

- main：冻结 HoloMotion V2，32 维潜空间 Planner → Decoder → 225 维五点未来参考 → 29 关节目标。原生 MuJoCo CPU 已验证前进任务；0.5 m 和 0.9 m 任务终点误差分别为 3.7 cm、5.7 cm，均站稳 1 s（仓库记录，尚未在本次复测）。mjlab GPU 一致性与性能仍需验证。
- phyzoic：保留 SuperMimic、604 维完整参考、Joint Attention 与 A–D 实验。
- feature/v2-five-point-replay：保留已有回放分支。
- 参考 docs/forward_task.md、docs/roadmap.md。原有学习型 Planner 路线不丢弃；新增传统 IK 作为可解释对照，不替代现有研究。
- 服务器上的权重、原始数据、训练断点、运行视频需由本地/服务器维护者按许可证单独备份，记录 SHA256 和恢复步骤；不提交 API key、私人数据或大模型文件。Git 分支只能存档已提交的源码。

## 2. 开源生态与边界

| 层 | 项目 | 当前可复用性与风险 |
| --- | --- | --- |
| 任务调度 | [HoloAgent](https://github.com/HorizonRobotics/HoloAgent) | HoloAgent-0 已有 AgentOS、技能注册、ROS2 桥与 FSR-VLN；完整 HoloAgent-1 集成仍列为待发布。先参考技能协议与反馈，不强行安装整套真机 ROS2 栈。 |
| 几何感知 | [LoFT](https://github.com/HorizonRobotics/LoFT) | 最新仓库已提供推理代码与 [权重](https://huggingface.co/Svithjod/LoFT)，从 RGB 视频预测深度、相机位姿、视场角和置信度；所有采样帧共同推理，在线延迟、尺度和显存需实测。先离线对照 RGB-D 真值。 |
| 操作策略 | [HoloBrain-0.5](https://huggingface.co/HorizonRobotics/HoloBrain_v0.5) / [RoboOrchardLab](https://github.com/HorizonRobotics/RoboOrchardLab) | 已公开权重及训练部署工程，显式本体编码；不能假定公开权重和 G1 灵巧手/五点接口直接兼容。检查 UniURDF、动作表示、标定与具体 checkpoint。 |
| 全身控制 | [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) | 保持现有固定版本 V2.0 为基线；V2.1 代码仍在准备发布，后续独立适配。 |
| 运动生成 | Gala Planner / [Mink](https://github.com/kevinzakka/mink) | 学习型与约束 IK 双路线；统一五点语义、坐标系、旋转表示、50 Hz 时间轴。 |
| 数据 | GVHMR / HoloSMPL / HoloRetarget | 离线动作资产流程，与在线控制解耦；复用现有 Video2Action 环境。 |
| 仿真与运行时 | MuJoCo、mjlab、HoloDeploy | 先原生单环境、再 GPU 并行；不同时引入多种新运行时。 |

参考官方发布：[HoloBrain-0.5](https://www.horizon.auto/news/product/489)、[HoloMotion-2](https://www.horizon.auto/news/technology/490)、[LoFT](https://www.horizon.auto/news/product/488)、[HoloAgent-0](https://horizonrobotics.github.io/robot_lab/holoagent/)。LoFT 项目主页可能尚未同步，以上可用性依据本次读取的 GitHub README；所有模型实际运行尚未验证。

## 3. 建议架构

用户语言 → AgentOS 风格的技能调度（可选 OpenAI API）→ Gala 技能执行器 → Gala Planner/Decoder 或 IK/FK 基线 → 冻结 HoloMotion V2 → MuJoCo G1。

感知侧：仿真物体真值（诊断）→ RGB-D + 标定（基线）→ LoFT RGB 视频几何估计（独立对照）。HoloBrain-0.5 作为独立操作策略研究模块，经过动作语义与本体适配后才进入闭环。所有模型输出经过本地可达性、碰撞、时序、限位和安全检查；云端模型不直接控制电机。

## 4. 推进顺序与验收

1. 复现现有 forward_task CPU 基线，确认固定资产、权重及环境锁；记录命令、指标和失败退出原因。不修改既有 main/phyzoic 环境。
2. 在仿真中扩展 walk_to_table + reach：已知桌子位置，右腕目标、站位、朝向和避碰。验收沿用原 roadmap 暂定阈值：站位误差 ≤0.15 m、朝向 ≤10°、腕位置误差 ≤0.05 m、站稳 ≥2 s、无碰撞/跌倒。先实现约束 IK 基线，再验证学习 Planner；若需新训练，单独评估。
3. 增加 typed skill 接口与状态反馈：walk_to、reach、stop，超时和失败恢复；本地模拟调度测试后再接真实 API。后续再增加实际物理抓取和放置（验证手部接口与负载控制，不以物体传送或固定约束冒充抓取）。
4. LoFT 独立环境先做短 RGB 视频离线几何评测；与仿真深度及相机真值比较，报告尺度、深度误差、轨迹误差、显存与耗时。未验证前不作为抓取定位唯一来源。
5. HoloBrain-0.5 单独验证权重加载、UniURDF、G1 本体与动作接口；比较与 Gala 的参考轨迹生成，不强行替换底层 WBC。
6. HoloAgent-0 参考技能协议，按需接入空间记忆和导航；HoloAgent-1、V2.1 待完整发布后评估增量接入。

## 5. 预算和工程约束

先本地 CPU 验证和源码审查；按需租 RTX 4090（截图报价 1.38 元/h）。首批建议 3 小时/4.14 元实例费，后续是否增加取决于验收，API、存储另计。禁止默认启动大规模训练或无人值守无限重试。不改已有 uv 环境；新组件独立环境，记录上游提交、版本与资产校验和。仅仿真，不发送真机指令。

## 6. 本次记录

本文件仅为研究存档及实施建议。未运行 GPU、未下载模型、未修改控制代码。后续 Codex 应先检查已有项目状态，按实际结果更新文档，提供每阶段的源码、接口、数据流、指标及可视化。
