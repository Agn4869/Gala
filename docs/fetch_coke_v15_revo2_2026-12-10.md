# Fetch a Coke：HoloMotion-1.5 与 BrainCo Revo2 阶段实测

日期：2026-12-10；开发分支 `feature/fetch-coke-sim`。此文只报告本机 CPU 单环境结果。G1 实际碰到冰箱把手；门未打开，可乐未抓取，任务闭环未完成。

## 固定来源与手部区别

| 来源 | 固定版本 | 用途 |
| --- | --- | --- |
| HoloMotion/HoloDeploy | `ecbbf2d3cc1ceac9776416778658489907a73565` | 177 维 HEFT 参考合同、动作缩放、Python MuJoCo HAL |
| HoloMotion-1.5 Hub | `90ac7beed2977b37ad1068b2bb7174da89bbff58` | 校验过的 ONNX/manifest，及公开 LAFAN1 rollout trace |
| MuJoCo Menagerie G1 | `526cc497b73413ecd990200b926be9357c6e6b26` | 29 身体关节、无可动手的 `g1.xml`，SHA256 `b4a40ed9f306ab13d520d640176988e7fd4bff9b24a5fddf78008091e7df3db7` |
| BrainCoTech/brainco-description | `d93f418a5d915bd4a976cfc7c42b6ec2424ae023` | 官方 Revo2 左右 URDF/网格及本地 MJCF 转换器 |

官方 BrainCo Revo2 为每手六个主动关节、五组从动关节。其 URDF 左右手在本机分别转换为 MJCF，运行时挂到 G1 腕部：合计 29 个身体 + 12 个手部执行器、10 个从动等式约束，模型 `nq=66`。Menagerie 原 `g1_with_hands.xml` 是 Unitree 来源的三指 Dex3，每手七个手部执行器；**不是 Revo2**，两者关节名称与索引不得混用。使用 `g1.xml` 时移除了固定橡胶手视觉网格。Revo2 腕部安装位置与旋转是根据既有腕部手模型估计的仿真接头，尚无强脑到 G1 的官方法兰 CAD 对位。

BrainCo 当前 `brainco-description` README 尚未给出明确的再分发许可；URDF、网格、转换产物保留在 Gala 外部 `Gala-upstreams`，未提交到 Gala。左右 URDF SHA256 分别为 `40d6d4fe4fde50135bbe52ee82c826deb2b0e17036a2d02ee235e119a3c68a9b`、`a4461af1912fd52c30e9c4d48409202761f9082a833136077c3044ca1a1853a6`；转换器 SHA256 为 `abedd3ea2ea0fed817fa8e8ee4b31eb09baf317086370fd3e10e6a9d6e9d82a7`。

## 第一阶段：物理与控制器

Revo2 0.25 秒关节探针：初始手部无接触穿透；右食指近节 `0.8935 rad`、远节 `1.0345 rad`，从动关系残差 `0.00247 rad`；右拇指近/远节残差 `0.00033 rad`。这是执行器和约束测试，急促 0.5/0.6 rad 阶跃发生过冲，不能当作调好的抓取控制器。冰箱门仍为无执行器的铰链，罐仍为 freejoint；探针球开门是独立动力学诊断，不是 G1 开门。

参考包按上游 `hd-core/heft_reference.rs` 和 `supermimic_heft.py` 实现：当前根部旋转 9 维，四个 `+1/+6/+11/+16` 帧各 42 维。与上游 Rust golden fixture 的 177 维数值最大绝对差 `2.98e-7`。ONNX 的 `proprio(1,65)` 使用29关节位置/速度、骨盆角速度、wxyz 根部姿态；输出29动作经过官方 manifest 的 `default_q + action_scale * action`，再用 manifest 的 `kp/kd` 和官方 HoloDeploy **Python `MujocoSim` HAL** 在500 Hz施加力矩，ONNX/参考以50 Hz更新。使用的官方 Python HAL 直接来自固定 HoloDeploy 提交；没有连接真机或调用硬件传输。

| 50 Hz 实测 | 站立 1.5 s | 公开 LAFAN1 动作 1.5 s | Mink 左腕触把手 1.0 s | 铰链圆弧尝试 2.4 s |
| --- | ---: | ---: | ---: | ---: |
| 29关节总体 RMSE (rad) | 0.03875 | 0.04116 | 0.06261 | 0.07056 |
| 根部位置 RMSE (m) | 0.03893 | 0.00254 | 0.04758 | 0.04359 |
| 根部姿态 RMSE (deg) | 1.232 | 1.018 | 1.307 | 1.255 |
| 骨盆最低高度 (m) | 0.75685 | 0.78106 | 0.75502 | 0.75502 |
| 最大倾斜 (deg) | 1.546 | 6.235 | 1.609 | 1.609 |
| CPU 推理 P95 (ms) | 1.98 | 1.91 | 1.96 | 2.05 |
| 左手/把手接触采样 | 0 | 0 | 35 | 47 |
| 意外机器人/柜门接触最大数 | 0 | 0 | 0 | 0 |
| 最终门角 (rad) | ≈0 | ≈0 | ≈0 | ≈0 |

“公开动作”来自官方 Hub 的 `motionchallenge/lafan1/trace-00000.npz`：从公开模型的 **rollout qpos** 选第一个序列，作为本地复现的完整 G1 轨迹，SHA256 `0d6ddc486416dad7d50c176758ca06e37b1292a95a5f547b5352d4b3b0cf9f61`。它不是原始 LAFAN1 动捕真值，也不是本项目的性能验收数据。四个测试都在未触发跌倒阈值下结束；这不证明可泛化的稳定控制。

## 第二阶段：带避碰的 Mink 与触把手

Mink 在完整 G1+Revo2+冰箱场景求解，冻结根部、Revo2 手指、门铰链及自由罐；对70个机器人碰撞 geom 与8个冰箱 geom 建立距离约束（最小15 mm、检测100 mm），身体关节限速1 rad/s。左腕接近把手前方12 cm的预抓取点；48步后误差 `0.02278 m`，节点及四分之一、二分之一、四分之三插值采样均零机器人/冰箱接触。完整36维参考以50 Hz输出到 `runs/revo2-mink-pregrasp-left/reference.npz`，不经 V2 五点伪造。

1.5 + 官方 HoloDeploy Python HAL 物理跟踪该轨迹：左手**中指**末端/触碰网格与把手发生35个接触采样，未记录意外门板/柜体接触，机器人保持直立。腕中心距把手最终 `0.1997 m`，因为五指伸出腕部；“触碰”依据物理接触而非腕中心距离。门角没有明显变化，尚未抓住把手。旧右腕无避碰 IK 的25个冰箱接触点是历史诊断，不能与这次左腕轨迹等同为同一解；这里提供一条新路线并对其做物理复测。

## 第三阶段：铰链轨迹尝试与失败

以门铰链中心和把手初态计算0→`0.35 rad`圆弧，左腕跟随对应目标；在预抓取位姿保持0.4秒期间给 Revo2 左手六个主动关节下发0.5 rad闭合目标。Mink 运动学末端误差 `3.05e-5 m`，轨迹插值未检出柜门穿透。物理闭环跑完120个控制步：左手/把手接触47个采样，接触体仅为**中指**；无拇指对向接触。最终门角 `5.9e-12 rad`，实际并未打开；失败原因记为 `door_not_opened_no_opposing_handle_grasp`。没有改写门角、焊接把手或传送可乐。下一步需法兰位姿校准、抓把手 TCP、拇指/其他指的接触几何和抓握力闭环，然后重新规划门与手共同运动。

## 复现（PowerShell）

在 `C:\Users\WangHR\Desktop\CodeDepot\Gala`，外部资产存于同级 `Gala-upstreams`，先确保上表固定 revision 和官方模型 SHA。以下 `$g1/$hand/$v15/$hd` 均为本机外置路径：

```powershell
$g1 = '..\Gala-upstreams\mujoco_menagerie\unitree_g1\g1.xml'
$handRoot = '..\Gala-upstreams\brainco-description'
$hand = "$handRoot\revo2_system\mjcf"
$v15 = '..\Gala-upstreams\models\HoloMotion-1.5\HoloMotion_motion_tracking_model_v1.5.0'
$hd = '..\Gala-upstreams\HoloMotion\holodeploy\python'
.venv-fetch-coke\Scripts\python.exe "$handRoot\urdf_to_mjcf.py" "$handRoot\revo2_system\urdf\revo2_left.urdf"
.venv-fetch-coke\Scripts\python.exe "$handRoot\urdf_to_mjcf.py" "$handRoot\revo2_system\urdf\revo2_right.urdf"
uv pip sync --python .venv-v15\Scripts\python.exe requirements-v15-probe.lock
.venv-fetch-coke\Scripts\python.exe -m experiments.revo2_probe --g1-xml $g1 --revo2-mjcf-dir $hand --output runs\revo2-joint-probe\report.json
.venv-v15\Scripts\python.exe -m experiments.v15_closed_loop_probe --model "$v15\exported\policy.onnx" --manifest "$v15\exported\manifest.json" --g1-xml $g1 --revo2-mjcf-dir $hand --holodeploy-python $hd --duration-s 1.5 --output runs\v15-holodeploy-hal-stand\report.json --video runs\v15-holodeploy-hal-stand\rollout.mp4
.venv-v15\Scripts\python.exe -m experiments.v15_closed_loop_probe --model "$v15\exported\policy.onnx" --manifest "$v15\exported\manifest.json" --g1-xml $g1 --revo2-mjcf-dir $hand --holodeploy-python $hd --trace "$v15\motionchallenge\lafan1\trace-00000.npz" --duration-s 1.5 --output runs\v15-holodeploy-hal-public\report.json --video runs\v15-holodeploy-hal-public\rollout.mp4
.venv-fetch-coke\Scripts\python.exe -m experiments.fetch_coke_collision_ik --g1-xml $g1 --revo2-mjcf-dir $hand --manifest "$v15\exported\manifest.json" --iterations 150 --output runs\revo2-mink-pregrasp-left\report.json --reference runs\revo2-mink-pregrasp-left\reference.npz --video runs\revo2-mink-pregrasp-left\preview.mp4
.venv-v15\Scripts\python.exe -m experiments.v15_closed_loop_probe --model "$v15\exported\policy.onnx" --manifest "$v15\exported\manifest.json" --g1-xml $g1 --revo2-mjcf-dir $hand --holodeploy-python $hd --trajectory runs\revo2-mink-pregrasp-left\reference.npz --duration-s 1.2 --output runs\v15-holodeploy-hal-pregrasp\report.json --video runs\v15-holodeploy-hal-pregrasp\rollout.mp4
.venv-fetch-coke\Scripts\python.exe -m experiments.fetch_coke_collision_ik --g1-xml $g1 --revo2-mjcf-dir $hand --manifest "$v15\exported\manifest.json" --iterations 150 --hinge-rad 0.35 --output runs\revo2-mink-hinge-attempt\report.json --reference runs\revo2-mink-hinge-attempt\reference.npz --video runs\revo2-mink-hinge-attempt\preview.mp4
.venv-v15\Scripts\python.exe -m experiments.v15_closed_loop_probe --model "$v15\exported\policy.onnx" --manifest "$v15\exported\manifest.json" --g1-xml $g1 --revo2-mjcf-dir $hand --holodeploy-python $hd --trajectory runs\revo2-mink-hinge-attempt\reference.npz --duration-s 2.5 --left-hand-close-after-tick 48 --output runs\v15-holodeploy-hal-hinge-attempt\report.json --video runs\v15-holodeploy-hal-hinge-attempt\rollout.mp4
```

本机无 Rust `cargo`，HoloDeploy 的原生 `hd-py` 扩展还需 Unitree SDK2 链接与官方 SONIC 资产；当前复测**直接复用官方 Python MuJoCo HAL 和参考/动作合同**，1.5 ONNX 推理与状态驱动写在 Gala 探针中，不能称为官方原生 HoloDeploy profile 的验收通过。Menagerie 的惯性、关节阻尼和未校准 Revo2 法兰也与官方 SONIC G1 不同。CPU 推理 P95 约2 ms，本机算力目前不是门失败的瓶颈；未申请或租用服务器。LoFT、HoloBrain 仍为独立接口，未参与这几段控制。

Gala Planner 的225维路线和 Mink 路线均保留；目前只有 Mink 产出了本次36维实测参考。Planner 的五点→完整轨迹补全未有物理验证，不能把 V2 历史模型缺失说成1.5启动条件。视频、JSON、参考轨迹均在 `runs/`，仓库仅提交源码、锁文件和本文；旧分支及实验数据未覆盖。
