# G1 五点跟踪与任务规划

## 已验证的起点

Gala 以 50 Hz 向冻结的 HoloMotion v2.0.0 提供未来五帧的骨盆、双腕和双踝目标。使用官方 ONNX 在 CPU MuJoCo 回放中，步行完成 296 步（5.92 秒），五点平均位置误差为 5.05 厘米；太极完成 645 步（12.90 秒），平均误差为 5.50 厘米。指标为所有有效时刻、五个刚体在世界系中的欧氏距离均值。两项试验使用已知参考和片段起始状态。任务规划能力需用只给目标的闭环另行评价。[回放源码及配置](../experiments/v2_replay/README.md)

## 可用的预训练模型

按 2026-12-07 核对的官方发布：

| 来源 | 发布物及其作用 | 对 Gala 的用途 |
|---|---|---|
| HoloMotion v2.0.0 | config.yaml、link_command_modes.json、exported/model_10500.onnx。底层把目标和本体观测变成 29 维动作。 | 直接作为冻结跟踪器。[官方模型目录](https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0) |
| HoloDeploy VR | Operator XR 采集人的运动，HoloRetarget 生成机器人参考，V2 执行。 | 可用 VR 采集“起步、向目标行走、转向、停稳”的示范，同时保存当时的任务目标。[VR 仿真说明](https://github.com/HorizonRobotics/HoloMotion/blob/master/holodeploy/docs/controller/holomotion_v2_deploy.en.md#live-teleoperation-simulation) |
| HoloBoxing | 示例先拟合运动先验，然后训练任务 Planner。教程里的 best.pt 和 epoch_000020.pt 是训练输出。已核对的发布页、模型和资源目录中，未找到与 Gala 步行目标接口匹配的现成上层权重。 | 可复用分层训练方法和五点定义。官方任务观测包含对手信息，Gala 的 Walk/Reach 输入为自己的 75 维任务观测。[训练教程](https://github.com/HorizonRobotics/HoloMotion/tree/master/holoboxing) · [发布页](https://github.com/HorizonRobotics/HoloMotion/releases/tag/holoboxing) |
| NVIDIA GEAR-SONIC | planner_sonic.onnx 生成运动参考；model_encoder.onnx 和 model_decoder.onnx 是配套的跟踪策略。模型卡还列出对应版本的 PyTorch checkpoint。 | 能独立运行，作为现成行走或 VR 对照。SONIC 使用 64 维运动 token 并解码成关节动作，Gala 用 32 维运动潜变量解码成 225 维参考。跨系统复用宜先对齐和验证运动参考。[官方模型清单](https://huggingface.co/nvidia/GEAR-SONIC#model-checkpoints) |

HoloMotion-2 技术报告描述的 v2.1 与本实验的 v2.0.0 分开记录。官方项目在核对时将 v2.1 的 SuperMimic 训练代码标为准备发布。[官方版本说明](https://github.com/HorizonRobotics/HoloMotion#latest-news)

## 第一个自主任务：向前走指定距离后停稳

1. **定义任务。** 用户给距离，例如 1 米。按发令时的朝向计算一次世界系终点。每个控制周期，把剩余位移、航向误差与实测本体状态交给 Planner。若目标是持续按速度行走，应另行定义速度指令、停止信号和评价指标。
2. **训练运动先验。** 用多段独立的起步、行走、减速、站立示范构造五点窗口。每个样本有 5 帧 × 5 点 × 9 个位姿量。拟合 225 → 32 → 225 的编码器和解码器，再冻结解码器。用独立片段检查腕踝等各点重建质量。按原始片段划分训练集和验证集，避免相邻重叠窗口泄漏。[训练入口](../gala/learning/train.py)
3. **训练任务 Planner。** 用示范驱动冻结底层采样。在同一控制时刻配对“仿真实测状态和剩余目标”与“用当前实测骨盆表达的未来五点示范”。监督训练 Planner，让解码结果接近示范，再按任务成功率决定是否需要 PPO 微调。[采样代码](../gala/learning/prepare.py) · [Planner 定义](../gala/learning/models.py)
4. **闭环验收。** 评估时去掉示范输入，只给起点和终点。按独立距离、初始朝向和初速度报告到达率、终点距离、停稳时间和跌倒率。现有采样环境包含桌子与伸手阶段，纯行走实验需单独指定目标、终止条件和相应的观测字段取值。

若要进一步研究底层学习，可把当前 V2 作为教师，训练一个可更新的跟踪策略并比较相同五点参考下的误差、跌倒率和扰动恢复。官方公开 v2.0 目录中的 ONNX 适合推理；恢复原训练还需要相应的训练实现、模型状态和数据。[HoloMotion 训练说明](https://github.com/HorizonRobotics/HoloMotion/blob/master/docs/train_motion_tracking.md)
