# G1 Joint Attention 训练与部署

## 在 RTX 5090 训练机上运行

以下命令从包含 `scripts`、`src`、`data` 的目录执行。使用与本机 Phyzoic 2026b 匹配的项目 Python、CUDA PyTorch 和 TensorBoard。实验直接调用 Phyzoic 原生入口。四组共用 seed 0、50 Hz 控制、32 步想象、有效 Actor batch 4096、分层 FK 和 fused Adam。FK 复用关闭。默认并行环境数为 128，可用 `--num-envs` 统一修改。

| 组 | Actor | 每次反传的样本数 | 更新方式 |
|---|---|---:|---|
| A | 原有 32 帧 Temporal Actor | 2048 | 梯度累积两次 |
| B | 10 帧 Joint Attention | 2048 | 梯度累积两次 |
| C | 10 帧 Joint Attention | 4096 | 完整 batch，普通执行 |
| D | 10 帧 Joint Attention | 4096 | 完整 batch，手工 CUDA Graph |

四组都显式传入 `--no-muon`，使优化器和学习率调度一致。A 的历史日志若使用 Muon，不能直接充当本轮 A 基线。沿用原 CLI 的无参数 HoloMotion MLP 和 `--holomotion_temporal` 两个入口，新配置开关为 `--holomotion_joint`。

```powershell
$py = '.\.runtime\g1-training\Scripts\python.exe'
$phy = 'E:\Program Files\Phyzoic\Phyzoic 2026b'
& $py -m pip install tensorboard onnx onnxruntime
& $py scripts/phyzoic_entry.py check --sim-root $phy --device cuda:0 --num-envs 2 --motion-dir evaluation/walk --run-dir runs/native-check
& $py scripts/experiment_b.py --short --sim-root $phy --dry-run
& $py scripts/experiment_a.py --short --sim-root $phy
& $py scripts/experiment_b.py --short --sim-root $phy
& $py scripts/experiment_c.py --short --sim-root $phy
& $py scripts/experiment_d.py --short --sim-root $phy
```

短测为 8 次迭代，第 1 次仅世界模型更新，初始采集填满 64 步的回放缓冲。D 在 3 次策略预热后捕获，`memory_stages.csv` 的 `after_policy_graph_replay` 表示实际完成重放。正式模式省略 `--short`，恢复 1000 步回放容量和 500 次世界模型预训练迭代。用 `--iterations` 指定总迭代数。遇到显存不足或捕获失败，可独立运行 C 或 B。各组的目录与日志独立，D 的失败不会计入 C 的成绩。

```powershell
& $py scripts/experiment_b.py --sim-root $phy --iterations 5000 --eval-motion-dir D:\motions\holdout
& $py scripts/experiment_b.py --resume --sim-root $phy --iterations 10000 --eval-motion-dir D:\motions\holdout
& $py -m tensorboard.main --logdir runs
```

`--resume` 从该目录的 `last.pt` 恢复网络与优化器，重建回放并重新采集预热数据。自定义目录时，续训仍需相同 `--run-dir`。单独修改切块大小可使用训练入口参数 `--pi_batch 4096 --pi_microbatch 1024`，配合分层 FK、普通执行和选定 Actor。A–D 实验脚本固定各组切块大小。

## 结果与口径

- `model_sizes.json` 记录 Actor、世界模型和 Critic 的参数量。`train_log.csv` 和 TensorBoard 包含八步世界模型误差、真实仿真与想象奖励、梯度范数和存活率。
- `phase_timing.csv` 记录原生物理步、采集、世界模型、Actor、Critic 和整轮耗时。切块路径构造分块 Critic 特征的时间计入 Actor 段。D 的 Actor/Critic 分界由图内 CUDA 事件计时，比较稳态时使用重放轮次。
- `memory_stages.csv` 记录各阶段的 PyTorch 分配峰值，以及采样时的 CUDA 全局已用内存。CUDA Graph 的策略与 Critic 共用一次图捕获，合并记录该阶段的显存峰值。原生求解器、驱动等分配只反映在设备级采样中。
- 每组训练完成后进入 Phyzoic 评估，`eval/report.json` 与 `experiment_summary.json` 记录各片段关节跟踪 RMSE（rad）、终止/完成标志和归一化回报。短测默认每条最多 200 帧。评估默认使用训练片段，独立测试集通过 `--eval-motion-dir` 指定。用 `--eval-only` 可单独重跑评估。

## 窗口与 ONNX 接口

训练与回放均以控制步排序。每个环境的第一帧复制十份，以后左移并追加新帧。采样限制在当前 episode 内，回放覆盖较早数据后，Joint Actor 只从能还原窗口的起点采样。想象使用预测状态和上一动作构造新帧，保留可微的 `[B,10,134]` 和最新参考；未来姿态的机器人相对项在每步重新计算。世界模型仍接收原生顺序的状态和 29 维动作。

部署端模型输入为单个 float32 `obs[1,10,604]`，时间从旧到新。Actor 读取每帧前 134 维和最新帧后 470 维。后者按七个分组的宽度 `29/1/3/3/3/2/6` 还原为十帧参考。输入适配层传递原始观测，各维运行统计随 checkpoint 冻结在 ONNX 内。输出为 float32 `actions[1,29]`，使用 HoloMotion 官方关节顺序，动作缩放与默认姿态由官方运行时施加一次。

```powershell
& $py tests/test_joint_attention.py -v
& $py scripts/export_holomotion_v14.py runs/5090-B-short/last.pt runs/5090-B-short/joint.onnx
```

Joint ONNX 使用固定形状、opset 13 和显式 MatMul/Softmax。导出器检查官方关节、PD、默认姿态和缩放 Metadata 所使用的契约，在三段含复位的输入序列上对照 CPU PyTorch 与 ONNX Runtime。导出结果另带 `history_window=repeat_first_10x604_v1` 和 checkpoint SHA-256。

## HoloMotion v1.4 Docker 适配

目标镜像为 `horizonrobotics/holomotion:v1.4.0-orin-jp5.1-arm64`，对应部署源码固定为 HoloMotion `5b51cc24eff71b67fe7e5acd539c06329137dc80`。把训练产出的 ONNX 和解压后的项目复制到测试机（适配器同时引用 `src/phyzoic_instanttrack/holomotion_schema.py`），在准备挂载的 HoloMotion v1.4 源码根目录执行以下操作。将 `ADAPTER` 和 `MODEL` 改为实际路径。

```bash
ADAPTER=/path/to/sources/deployment/holomotion_v14
MODEL=/path/to/joint.onnx
git apply --check "$ADAPTER/runtime.patch" && git apply "$ADAPTER/runtime.patch"
cp "$ADAPTER/fixed_history.py" "$ADAPTER/../../src/phyzoic_instanttrack/holomotion_schema.py" deployment/unitree_g1_ros2_29dof/src/humanoid_policy/
python "$ADAPTER/check_runtime.py" "$PWD" "$MODEL"
```

该检查仅实例化官方策略运行时，对比单次 ONNX 推理、复位、目标角缩放和一组非恒等关节排列。官方脚本通过 `HOLOMOTION_DEPLOY_IMAGE` 选择上述镜像；使用安装态 ROS 工作区时须重建包含改动的部署包，再核对实际加载的 `humanoid_policy.policy_runtime` 路径。适配只在模型签名和窗口 Metadata 匹配时启用。离线 NPZ 经过原有观测构建器；Warp 实时参考路径会同步并将一帧拷到主机后入窗，其延迟需在 Orin 上单独测量。

本机可运行 CPU 契约测试。5090 显存与吞吐、TensorRT 引擎构建与精度、Orin 控制周期及真实硬件闭环须分别实测。
