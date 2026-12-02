# Gala

**基于 HoloMotion 的人形机器人全身运动与灵巧操作开发框架**

A HoloMotion-based framework for humanoid whole-body motion control and dexterous manipulation.

## 项目目标

以 Unitree G1 为首个机器人平台，复用 HoloMotion 预训练控制器，逐步实现自主移动、全身运动、灵巧手抓取和任务调度。

```mermaid
flowchart TD
 A[Task Manager] --> B[Navigation]
 A --> C[Dexterous Manipulation]
 P[Perception] --> A
 B --> D[Whole-Body Control]
 C --> D
 D --> E[HoloMotion / PD]
 E --> F[MuJoCo / G1]
 C --> G[Hand Controller]
 G --> F
 F --> P
```

## 开发路线

- [ ] v0.1：仿真中走到桌子旁边、调整朝向并站稳。
- [ ] v0.2：五关键点控制与桌面物体接近。
- [ ] v0.3：灵巧手抓取与释放。
- [ ] v0.4：全身协同搬运与视觉感知。
- [ ] v0.5：任务调度与失败恢复。

## 开发环境

本地 Windows / WSL 用于开发，RTX 4090 服务器用于 GPU 推理与训练。Python 环境使用 uv。

```bash
git clone https://github.com/Agn4869/Gala.git
cd Gala
uv sync --extra dev
uv run pytest
```

HoloMotion 作为独立上游依赖：[官方仓库](https://github.com/HorizonRobotics/HoloMotion)。不修改上游源码，不提交第三方模型权重。底层模型接口、版本及 CUDA 环境需要进一步验证。

## 当前状态

初始工程骨架，尚未接通 HoloMotion 推理或物理仿真。首个任务为 `experiments/exp01_walk_to_table.py`。所有真机操作须经过仿真、安全保护与独立验证。
