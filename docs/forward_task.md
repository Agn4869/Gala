# 给 G1 下达前进任务

`main` 使用相同的五点接口和冻结 V2 底层，在原生 MuJoCo 与 mjlab 的 Simulation 上执行。第一个任务是从静止出发沿初始朝向走指定距离并站稳。分支 [phyzoic](https://github.com/Agn4869/Gala/tree/phyzoic/training/g1_tracker) 保留另一条 604 维完整参考与世界模型训练路线。

## 准备服务器

在 Linux 服务器的 Gala 源码根目录运行。把已有 Gala-V2-Replay-5090.zip 解压到项目外，KIT 指向含 robot 和 lower 的目录。这里只读取模型、配置和机器人网格。步行示范在仿真中生成，训练和运行均无需视频样本。

```bash
export KIT=/data/Gala-V2-Replay
git clone --filter=blob:none --no-checkout https://github.com/HorizonRobotics/HoloMotion.git /data/HoloMotion
git -C /data/HoloMotion sparse-checkout set holoboxing/training holoboxing/evaluation/runtime holomotion/src/motion_tracking holomotion/src/training holomotion/src/utils
git -C /data/HoloMotion checkout ecbbf2d3cc1ceac9776416778658489907a73565
export PYTHONPATH="/data/HoloMotion${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
```

原生 MuJoCo 路径需要 NumPy、PyTorch、MuJoCo、loguru、OmegaConf、PyYAML、ONNX Runtime。录制视频还需 OpenCV 和 OpenGL。Linux 有 NVIDIA GPU 时安装与驱动兼容的 PyTorch CUDA 和 onnxruntime-gpu。CPU 实测使用 MuJoCo 4.0.1、PyTorch 2.11.0+cpu 和 ONNX Runtime 1.31.1。

mjlab 使用独立环境。已核对上游 main 的提交 a982b2105607524dd5f3567e12ae6cbc325113de；该版本要求 Python 3.11+、Torch 2.14+ 和对应的 MuJoCo Warp。服务器先检查驱动和依赖解析，再执行单环境短测。[mjlab 源码](https://github.com/mujocolab/mjlab/tree/a982b2105607524dd5f3567e12ae6cbc325113de)

```bash
python -m pip install 'mjlab @ git+https://github.com/mujocolab/mjlab.git@a982b2105607524dd5f3567e12ae6cbc325113de' onnxruntime-gpu omegaconf loguru pyyaml opencv-python-headless
```

## 训练及下达任务

```bash
python -m experiments.forward_task train --backend mujoco --device cuda --kit "$KIT" --output runs/forward --meters 0.5 --video
python -m experiments.forward_task run --backend mujoco --device cuda --kit "$KIT" --policy runs/forward/planner.pt --meters 0.9 --output runs/go-090 --video
```

在 mjlab 环境中，先用同一个 planner.pt 运行第二条命令，将 backend 改成 mjlab 并选择新的输出目录，再用 mjlab 采样和训练。两种后端共用任务、模型、观测、初态、PD 和指标。mjlab 通过 Warp 积分，CPU 镜像负责观测和渲染；第一版是单环境对照，显式同步保证时序。省略 --video 即可无渲染执行。每次写入新目录。命令返回 0 表示到达并站稳，2 表示任务未达标（超时或跌倒，参数解析错误也会返回 2，请以 report.json 区分）。

## 读代码和结果

1. [任务定义](../gala/navigation/forward_task.py) 在发令瞬间把距离换成固定世界系终点。验收要求平面误差不超过 10 cm、航向误差不超过 0.175 rad、平面速度不超过 0.1 m/s，三者连续满足 50 个控制周期。
2. [采样与执行](../experiments/forward_task.py) 用解析步态作为老师。每秒采样 50 次，记录机器人**实测**的 75 维观测及在实测骨盆系表达的 225 维未来五点。纯步行时腕目标和伸手阶段字段置零。所有成功示范按目标距离划分训练集与验证集，失败原因写入各自的 episodes.json。
3. [训练](../gala/learning/train.py) 先拟合 225 → 32 → 225 的运动先验，编码器与解码器保存在 prior.pt。然后冻结解码器，用监督学习训练从本体状态和目标生成运动潜变量的 Planner。planner.pt 内含部署所需的 Planner、观测归一化参数和冻结解码器。当前保存验证损失最低的权重。
4. [物理适配](../gala/simulation/forward.py) 用 29 个关节目标做力矩控制，每个控制周期含 10 个 2 ms 物理步。执行阶段只输入距离和当前状态。训练用的步态老师与编码器均不参与决策。
5. report.json 给出向前投影距离、二维终点误差、稳定时长、退出原因和实际底层 Provider。trajectory.csv 为逐帧测量；forward.mp4 中绿色圆盘是任务终点，橙色点是策略生成的下一帧参考，青色点是机器人实际五点。

默认训练距离为 0、0.35、0.65、1.0 米，验证距离为 0.8 米。CPU 单环境从相同站姿出发，在 0.5 米任务实测向前 0.517 米、二维终点误差 3.7 厘米；同一权重在 0.9 米任务实测向前 0.955 米、终点误差 5.7 厘米。两次均连续站稳 1 秒。服务器仍需验证 mjlab 数值、CUDA 推理、速度和不同初态下的成功率。伸手属于独立的后续任务。
