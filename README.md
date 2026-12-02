# Gala

**基于 HoloMotion 的人形机器人全身运动与灵巧操作开发框架**

A HoloMotion-based framework for humanoid whole-body motion control and dexterous manipulation.

## 项目目标

以 Unitree G1 为首个实验平台，复用 HoloMotion V2 预训练全身运动控制器，构建可扩展的学习型运动生成与任务控制框架，实现自主移动、全身协调、灵巧手抓取及移动操作。尽可能复用预训练模型，不为每个任务重新训练底层控制器；不以手工步态作为主路线。

## 技术路线

### A. 优先验证预训练运动规划器

截至 2026-12-02，尚未找到已验证可直接接入 HoloMotion V2 的通用 Planner + Motion Decoder 组合。但 NVIDIA GEAR-SONIC 已发布独立的 `planner_sonic.onnx`，能根据速度、方向、朝向和运动模式生成 G1 全身参考运动。其输出为 30 Hz 的 36 维 MuJoCo qpos（根部位置、WXYZ 四元数和 29 个关节角）。

优先尝试冻结 SONIC Planner 与 HoloMotion V2，通过 Gala 的适配层进行关节名称映射、轨迹缓存与平滑切换、30→50 Hz 重采样、FK 五关键点提取和坐标转换。SONIC 自身的关节动作 Decoder 不参与此组合；跨模型接口及闭环跟踪效果尚未验证。停止应显式切换到 Idle，而不是向 Walk 模式传入零速度。

```mermaid
flowchart TD
    A[目标位置与机器人状态] --> B[Gala Navigation]
    B --> C[SONIC Planner - Frozen]
    C -->|qpos trajectory| D[Gala FK and reference adapter]
    D -->|Five future keypoint poses| E[HoloMotion V2 - Frozen]
    E --> F[PD / MuJoCo G1]
    F --> A
```

### B. HoloBoxing 式自研运动先验及任务 Planner

如果预训练规划器无法满足 Gala 的运动需求，则直接参考 HoloBoxing 的训练架构，自行构建通用运动潜空间及任务策略。该路线也作为后续自主学习操作技能的候选基础。

| 模块 | 职责 | 训练方式 |
| --- | --- | --- |
| Motion Encoder | 将225维参考运动编码为32维单位潜变量 | 与 Decoder 联合重建训练 |
| Motion Decoder | 将32维潜变量恢复为未来五帧五关键点位姿 | 预训练后冻结，尽可能跨任务复用 |
| Task Planner | 根据机器人状态和任务目标选择运动潜变量 | 监督初始化 + PPO / AMP 优化 |
| HoloMotion V2 | 将稀疏运动目标转化为全身关节目标 | 复用官方预训练模型，冻结 |
| Dexterous Hand | 手指控制、抓取、释放 | 后续独立开发 |
| Task Manager / Perception | 任务调度与环境感知 | 后续扩展 |

```mermaid
flowchart TD
    A[机器人状态与任务目标] --> B[Task Planner]
    B -->|32-D latent| C[Motion Decoder - Frozen]
    C -->|225-D reference| D[HoloMotion V2 - Frozen]
    A --> D
    D -->|29 joint targets| E[PD / MuJoCo G1]
    E --> A
```

训练流程：准备站立、行走、转向、停止等参考动作 → 学习运动先验 → 冻结 Decoder 并监督初始化 Planner → PPO + AMP 闭环任务训练。后续扩充下蹲、伸手、抱持等运动数据。SuperMimic 式可微闭环世界模型优化为可选研究路线，不是首个任务的必要依赖。手工步态保留为诊断基线。

225 维表示未来 20、40、60、80、100 ms 的骨盆、双腕、双踝位姿（每点位置3维、旋转6维），并非底层 ONNX 的全部输入。

## 首个任务：Walk to Table

在平坦地面的 MuJoCo 场景中，利用已知桌子位姿，让 G1 自主到达合适的操作站位、调整朝向并稳定停止。第一阶段不引入视觉、Agent 或灵巧手训练。

初步仿真验收目标（待实验校准）：位置误差 ≤ 0.15 m、朝向误差 ≤ 10°、稳定站立至少 2 s、全程无碰撞及跌倒。

## 开发路线

- [ ] v0.1：验证预训练运动规划器，或训练自有运动先验与 Planner；自主接近桌子。
- [ ] v0.2：五关键点控制与桌面物体接近。
- [ ] v0.3：灵巧手抓取与释放。
- [ ] v0.4：全身协同搬运与视觉感知。
- [ ] v0.5：任务调度与失败恢复。

## 上游参考

- [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) / [HoloBoxing](https://github.com/HorizonRobotics/HoloMotion/tree/master/holoboxing)
- [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) / [模型权重](https://huggingface.co/nvidia/GEAR-SONIC) / [Planner ONNX 接口](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/docs/source/references/planner_onnx.md)
- [MotionBricks](https://github.com/NVlabs/motionbricks)：后续复杂运动生成备选。
- [HoloAgent](https://github.com/HorizonRobotics/HoloAgent)：后续任务调度参考。

## 开发环境

本地 Windows / WSL 用于开发，RTX 4090 服务器用于 GPU 推理与训练。Python 使用 uv。

```bash
git clone https://github.com/Agn4869/Gala.git
cd Gala
uv sync --python 3.11 --extra dev
uv run pytest
```

上游仓库独立维护，不修改官方源码，不提交第三方模型权重。GPU 环境及模型资源需按相应官方文档配置。

## 当前状态

工程骨架、导航基线、HoloMotion 构建适配器和手工五点轨迹基线已提交；尚未验证 GPU 推理或物理仿真。SONIC 适配与学习型 Planner 均待开发，首个实验入口为 `experiments/exp01_walk_to_table.py`。所有真机操作须经过独立的安全验证。

详细参考：[HoloBoxing 接口](docs/holoboxing_reference.md) · [候选训练策略](docs/training_strategy.md) · [步态基线](docs/gait_baseline.md)。
