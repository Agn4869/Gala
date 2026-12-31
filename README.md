# Gala

**基于 HoloMotion 的人形机器人全身运动与灵巧操作开发框架**

A HoloMotion-based framework for humanoid whole-body motion control and dexterous manipulation.

[G1 Orin 部署包与现场手册](deploy/) · [RUA-G1 Agent 与工作台](https://github.com/Agn4869/RUA-G1)

## 下达第一个任务

G1 已能从静止接收“前进指定距离”的指令，在 MuJoCo 仿真中自行生成五点参考并在终点附近停稳。主分支包括运动编码器、解码器和任务 Planner 的训练入口，以及接入相同 V2 底层的 mjlab 后端。原生 MuJoCo 已完成 CPU 实测，mjlab 的 GPU 数值与性能待服务器验证。[服务器准备、训练与任务命令](docs/forward_task.md)

原 Phyzoic 原生后端、Joint Attention 跟踪器和 A–D 训练实验位于 [phyzoic 分支](https://github.com/Agn4869/Gala/tree/phyzoic/training/g1_tracker)。

## 项目目标

以 Unitree G1 为首个实验平台，沿用 HoloBoxing 分层学习架构，自研轻量运动先验与任务 Planner，复用冻结的 HoloMotion V2 全身控制器，逐步实现自主移动、全身协调与灵巧手操作。

## 技术方案

| 模块 | 技术方案 |
| --- | --- |
| 运动接口 | 五关键点：骨盆、双腕、双踝 |
| 运动潜空间 | 32 维单位向量 |
| Motion Encoder / Decoder | 复用 HoloBoxing 轻量 MLP，重建训练后冻结 Decoder |
| Planner | 轻量 MLP，任务条件化 |
| 运动数据 | 公开动作库，适配 G1 |
| 初始训练 | 运动先验重建、Planner 监督学习 |
| 任务优化 | PPO + AMP |
| 全身控制 | 冻结 HoloMotion V2 |
| 仿真 | MuJoCo |

```mermaid
flowchart TD
    A[机器人状态和任务目标] --> B[Gala Planner]
    B -->|32-D latent| C[Motion Decoder - Frozen]
    C -->|225-D reference| D[HoloMotion V2 - Frozen]
    A --> D
    D -->|29 joint targets| E[PD / MuJoCo G1]
    E --> A
```

225 维为未来 20、40、60、80、100 ms 的五关键点位姿，每点位置 3 维、旋转 6 维。Decoder 参考结构为 32→256→512→225。任务 Planner 的输入由 Gala 定义，不照搬拳击观测。

训练流程：公开参考动作 → G1 重定向、FK 与五关键点窗口 → Encoder/Decoder 重建 → 冻结 Decoder → Planner 监督初始化 → PPO + AMP 闭环训练 → ONNX 导出 → 仿真验收 → 独立真机安全验证。SONIC 可作为离线数据来源或对照；SuperMimic 是后续研究选项，均不是 v0.1 必需依赖。传统步态仅保留为诊断基线。

## v0.1：Walk to Table and Reach

在平坦 MuJoCo 场景中，给定桌子位姿、目标站位及桌面上方右腕目标，G1 自主接近桌子、调整朝向、稳定站立并伸出右手。第一版不抓取、不接入视觉、Agent 或灵巧手训练。先在固定目标和无其他障碍下验证，再逐步随机化。

建议仿真验收：站位误差 ≤ 0.15 m、朝向误差 ≤ 10°、右腕位置误差 ≤ 0.05 m、达到目标后连续站稳 2 s、无桌面碰撞或跌倒。阈值待基线实验校准。

## 开发环境与进度

本地 Windows / WSL 用于开发，RTX 4090 服务器用于训练与推理。Python 使用 uv，不使用 Anaconda。HoloMotion 官方仓库独立维护，不修改上游源码，不提交第三方权重。

```bash
git clone https://github.com/Agn4869/Gala.git
cd Gala
uv sync --python 3.11 --extra dev
uv run pytest
```

已提交运动数据准备、运动先验/Planner 训练、单 G1 仿真执行、PPO + AMP 参考训练、ONNX 导出和评估入口，见 [V2 部署流程](docs/deployment.md)。V2 Planner 的真机部署待独立验收。现有 [Orin 部署包](deploy/) 面向 HoloMotion v1.4.0。

## 后续版本

- [ ] v0.1：自主接近桌子、站稳、伸手。
- [ ] v0.2：灵巧手抓取与释放。
- [ ] v0.3：全身协同搬运与放置。
- [ ] v0.4：视觉感知与目标定位。
- [ ] v0.5：任务调度与失败恢复。

参考：[HoloMotion](https://github.com/HorizonRobotics/HoloMotion) · [HoloBoxing](https://github.com/HorizonRobotics/HoloMotion/tree/master/holoboxing) · [接口笔记](docs/holoboxing_reference.md) · [路线图](docs/roadmap.md)。
