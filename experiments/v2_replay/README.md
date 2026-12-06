# G1 五点参考 · HoloMotion V2 仿真回放

### 从 Git 源码准备运行目录

在 Gala 仓库根目录用 Python 3.11 或更新版本（含 NumPy 和 PyYAML）运行下方命令。将示例路径替换为本机资产。HoloMotion 源码版本见下方来源，模型目录需含原版 config.yaml、link_command_modes.json 和 exported/model_10500.onnx。机器人目录需含配套 g1_29dof.xml、网格与许可。schema 使用动作来源的 robot.body_names、robot.dof_names 和 obs.target_fps。两段 50 Hz NPZ 含 ref_global_translation（米）、ref_global_rotation_quat（XYZW）及 ref_dof_pos（弧度）。权重和原始动作单独提供。

```powershell
python scripts/package_v2_replay.py --upstream C:/assets/HoloMotion --lower C:/assets/v2 --robot C:/assets/g1_description --schema C:/assets/config-v14.yaml --walk C:/clips/walk.npz --taichi C:/clips/taichi.npz --stage runs/v2-playback
cd runs/v2-playback
```

### 在已准备好的目录或离线包中回放

在 Windows 5090 上把压缩包解压到本地 SSD，进入含 run.cmd 的目录，使用已有 cu128 Python 环境打开 PowerShell。

```powershell
.\run.cmd
```

默认回放独立步行片段。结束时会打开 tracking.mp4。橙色球是同一世界坐标下的目标，青色球是 MuJoCo 测得的位置，虚拟 G1 由实际控制力矩驱动。可拖动视频进度条或循环播放。换成视频重定向的太极片段可运行 `.\run.cmd --clip taichi`。此试验为单 G1 前台推理，与正在训练的 RTX 5090 共享显存；可在 B 组释放 GPU 后运行。

若提示缺少推理环境，使用 64 位 Python 3.11 或 3.12 运行 `.\setup.cmd`，完成后再执行 `.\run.cmd`。安装会联网下载 PyTorch cu128、ONNX Runtime GPU 和仿真依赖到包内独立虚拟环境。已有合适依赖时可离线运行。需要支持 CUDA 12 的 NVIDIA 驱动。手动 CPU 对照可用具备相同依赖和 CPUExecutionProvider 的 Python 运行 `python replay.py --device cpu --clip walk`。GPU 模式在 CUDA Provider 初始化失败时退出。

## 实际执行的闭环

每个样例保存骨盆、左腕、右腕、左踝、右踝的世界系位置（米）和 WXYZ 四元数，采样率 50 Hz。完整关节姿态只保存开头两帧，用于初始化姿态与速度。控制过程逐帧给出 t+1 至 t+5 的世界系目标和当前参考骨盆锚点。源片段的世界系目标与前一实验骨盆局部 C225 的五点来自同一份动作。已知参考回放可以直接使用原始五点，绕过任务 Planner 和运动先验解码误差。

上游 FrozenHoloMotionV2Controller 使用实测关节位置与速度、骨盆姿态和角速度，构造 1378 维 V2 观测，维护动作历史和 KV Cache。原版 model_10500.onnx 输出 29 维动作。按 ONNX 元数据还原关节目标和 PD 增益，根据配置中的惯量、力矩上限施加控制。每个控制周期内 MuJoCo 积分 10 次，每次 2 ms。测量和渲染都取积分完成后的同一时刻。物理、观测打包在 CPU，GPU 模式把底层 ONNX 交给 ONNX Runtime 的 CUDA Provider。此单机进程只使用 MuJoCo，无机器人通信后端。

每次启动新建 runs 子目录。tracking.csv 逐帧给出五个点各自的世界系误差，report.json 记录实际 Provider、完成步数、五点平均距离和停止原因。跌倒判据为骨盆低于 0.45 m 或骨盆局部 Z 轴与世界 Z 轴点积小于 0.5。跌倒会保存视频和报告并返回退出码 2。跑完整段仍须结合误差判断跟踪质量。步行最多 296 步，太极最多 645 步。选项 `--steps 50` 可只看前一秒。

## 本地校验

步行和太极片段分别生成 296 和 645 个完整窗口。按官方编码器重新编码，全部 225 维数值与前一实验的导出逐项相同。初始姿态由 MuJoCo 重新计算，五点世界位置与源片段的最大距离均小于 0.1 微米。正常初始姿态下 G1 模型的膝踝、腕手壳体有约 2–5 厘米互穿，场景显式排除了左右两侧这四对内部接触，保留其他自碰撞和地面接触。

在包内 verified_cpu 下可先打开步行、太极的 CPU 参考视频与报告，和 5090 的结果分别比较。CPU 验证使用 MuJoCo 4.0.1、ONNX Runtime 1.31.1、PyTorch 2.11.0+cpu。GPU Provider 的设备核函数、吞吐与数值偏差需要在目标机检验。

## 资产和来源

- 模型为 Horizon Robotics HoloMotion v2.0.0 的公开冻结权重。模型卡标注 CC BY-NC-SA 4.0；原权重随本地研究包原样保存。启动时根据 lower/frozen-model.json 核对三个文件的 SHA-256。[模型卡](https://huggingface.co/HorizonRobotics/HoloMotion_models) · [模型许可](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- 控制、FK 与观测源码来自 HoloMotion 提交 ecbbf2d3cc1ceac9776416778658489907a73565。许可和声明位于 vendor/LICENSE、vendor/NOTICE。[上游源码](https://github.com/HorizonRobotics/HoloMotion/tree/ecbbf2d3cc1ceac9776416778658489907a73565)
- G1 MJCF、网格和两段动作来自本地 g1_tracker 和 motion_data。保留随模型分发的网格许可。本包用于本地仿真审阅。
