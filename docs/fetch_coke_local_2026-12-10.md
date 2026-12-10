# Fetch a Coke：本机工程与实测记录

日期：2026-12-10。分支 `feature/fetch-coke-sim`，从 `main` 的 `2e00ca61d39f6201d2beade03c88beb3e9fbdb72` 建立。旧的 `main`、`phyzoic`、`feature/v2-five-point-replay` 和 `docs/holo-integration-roadmap` 保持原状；后三份路线文档已复制到本分支。下述为最初 Unitree 三指手与 V2 路线的历史基线；当前 BrainCo Revo2 + HoloMotion-1.5 主线的实测见 `fetch_coke_v15_revo2_2026-12-10.md`。本记录不代表完整 Fetch a Coke 成功。

## 路径与依赖

源码：`C:\Users\WangHR\Desktop\CodeDepot\Gala`。外部官方源码和权重：同级 `Gala-upstreams`，各自独立仓库。独立 `uv` Python 3.11 环境 `.venv-fetch-coke`，锁定依赖在 `requirements-fetch-coke.lock`；1.5 ONNX 探针另用 `.venv-v15` 和 `requirements-v15-probe.lock`；LoFT 另用 `.venv-loft` 和 `requirements-loft-probe.lock`。没有修改既有环境、使用 Conda、启动训练或连接真机。

| 上游 | 固定提交或 Hub revision | 本次用途 |
| --- | --- | --- |
| HoloMotion/HoloDeploy | `ecbbf2d3cc1ceac9776416778658489907a73565` | 核对官方 1.5 部署合同、保留 V2 路线 |
| LoFT | `013c9847a9fa8036666cdade8173344dc2a77fe6` | 核对视频几何输出字段和未知尺度 |
| RoboOrchardLab | `c2e558a297b611c2fe43e12ccbe034416e25e599` | 核对 HoloBrain-0.5 processor/机器人配置 |
| HoloAgent | `ef14d3152ca6246d8ae64920694c6c74581d246c` | 技能调度参考；未安装 ROS2 运行栈 |
| Mink | `185051823b456c483e76c5ab295ff9c45773a538` | G1 头部无界面 IK 探针 |
| MuJoCo Menagerie / G1 with hands | `526cc497b73413ecd990200b926be9357c6e6b26` | 外置的 G1 机器人和手部网格，遵循其 `unitree_g1/LICENSE` |
| HoloBrain-0.5 Continuous Hub | `f83cdf6395fe6b98fa21c00807fedfc001fb00ed` | 仅下载配置元数据，未下载权重 |
| HoloMotion models Hub | `90ac7beed2977b37ad1068b2bb7174da89bbff58` | 1.5 manifest/SHA256SUMS 和 ONNX 探针 |
| LoFT Hub | `02e16fc13f1dc3f731020c34ee6e9073c6699480` | 外置 checkpoint，完成三帧 CPU 推理 |

自生成 `assets/fetch_coke/fridge.xml`：柜体高 1.4 m、宽 0.65 m、深约 0.62 m；门为被动竖直 hinge，范围 0–100°，门板质量 6.86 kg，碰撞把手中心约高 0.93 m；可乐为 0.36 kg、半径 0.033 m、高 0.122 m 的 freejoint 刚体，货架上表面约 0.872 m。场景代码从外置 Menagerie G1 MJCF 读取网格，以内存 XML 组合，Gala 仓库未复制第三方资产。门无执行器，可乐无焊接约束。

SHA256：`fridge.xml` = `380c1614e15bdf76c96c9607c008c1514f9e1ddb5f2a66480ad3992b5e5a692b`；Menagerie `g1_with_hands.xml` = `df1ab3e36315ceae1a5ef89d730c0c5ba8ac7776954b89f42d2ebebb765cdcad`；官方 1.5 `manifest.json` = `214f05a798768ee706b48ba9e9e11aca0353b894d8cf7a7b55542fe3e772863f`。

## 可复现命令（PowerShell）

在上述 Gala 目录执行，先按表中 revision 拉取独立上游仓库并保留 `Gala-upstreams/mujoco_menagerie/unitree_g1`。本机无需重新拉取。

```powershell
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git ..\Gala-upstreams\mujoco_menagerie
git -C ..\Gala-upstreams\mujoco_menagerie sparse-checkout set unitree_g1
git -C ..\Gala-upstreams\mujoco_menagerie checkout 526cc497b73413ecd990200b926be9357c6e6b26
uv venv .venv-fetch-coke --python 3.11
uv pip sync --python .venv-fetch-coke\Scripts\python.exe requirements-fetch-coke.lock
$g1 = 'C:\Users\WangHR\Desktop\CodeDepot\Gala-upstreams\mujoco_menagerie\unitree_g1\g1_with_hands.xml'
.venv-fetch-coke\Scripts\python.exe -m pytest -q
.venv-fetch-coke\Scripts\python.exe -m experiments.fetch_coke_probe --g1-xml $g1 --output runs\fetch-coke-probe\report.json
.venv-fetch-coke\Scripts\python.exe -m experiments.fetch_coke_ik_probe --g1-xml $g1 --output runs\fetch-coke-ik-probe\report.json
.venv-fetch-coke\Scripts\python.exe -m experiments.fetch_coke_render --g1-xml $g1 --output-dir runs\fetch-coke-frames
```

CPU 环境：Windows、16 GB 内存、Quadro P620 4 GB、MuJoCo 4.0.1、NumPy 2.3.5、Mink 1.4.0。三份锁文件均显式按 Python 3.11 生成并在各自环境完成 `uv pip sync`；`pytest`：21 passed、1 skipped。源码 `compileall` 与 `git diff --check` 通过。C 盘起始可用约 71.5 GB。

### 场景接触诊断（1 秒，单环境）

`runs/fetch-coke-probe/report.json` 实测：G1 场景 43 个机器人执行器（29 身体 + 14 手指）；门类型 hinge、无门执行器；罐为 freejoint。探针球通过真实接触碰门，发生 38 个球/门接触采样，门最大角 `1.42469 rad`。释放初态的罐从 `z=1.053 m` 落至 `z=0.93281 m`，罐/货架接触采样 1688。G1 骨盆最低 `0.79 m`。诊断球只用于测物理响应，不是 G1 手，也没有完成抓取。任务监控器仍处于 `walk_to_fridge/running`，没有把场景动作误判为成功。

### Mink 静态 IK（不执行物理步）

`runs/fetch-coke-ik-probe/report.json` 实测：固定诊断初始基座 x=0.35 m，右腕朝把手解 IK 150 次；腕位置误差从 `0.82422 m` 降到 `0.03632 m`，关节限位检查通过。`ik_fivepoint.py` 经 MuJoCo FK 把五个未来姿态变换到当前骨盆坐标，输出有限的 225 维 V2 五点参考预览；此轨迹只是运动学与接口检查。把最终 G1 qpos 插入组合场景后有 **25 个机器人/冰箱接触点**（含手/把手及不期望的门板穿透），因此此姿态不能当作安全开门轨迹。IK 在独立 G1 模型求解，冰箱门和罐没有被 QP 移动。尚需碰撞约束、腕/指位姿、闭环稳定控制和实际手部抓取。

### HoloMotion-1.5 真实权重，合成输入探针

下载的官方 `policy.onnx` 为 1,658,010,041 bytes，SHA256 `27563ae8dbe915b6185659967d7df01bbfeab0701b1570f232cba0a2c31e746d`，与官方 manifest 一致。以下命令可复现：

```powershell
uv venv .venv-v15 --python 3.11
uv pip sync --python .venv-v15\Scripts\python.exe requirements-v15-probe.lock
.venv-v15\Scripts\hf.exe download HorizonRobotics/HoloMotion_models HoloMotion_motion_tracking_model_v1.5.0/exported/policy.onnx HoloMotion_motion_tracking_model_v1.5.0/exported/manifest.json HoloMotion_motion_tracking_model_v1.5.0/SHA256SUMS --revision 90ac7beed2977b37ad1068b2bb7174da89bbff58 --local-dir ..\Gala-upstreams\models\HoloMotion-1.5
$v15 = '..\Gala-upstreams\models\HoloMotion-1.5\HoloMotion_motion_tracking_model_v1.5.0\exported'
.venv-v15\Scripts\python.exe -m experiments.v15_onnx_probe --model "$v15\policy.onnx" --manifest "$v15\manifest.json" --output runs\v15-onnx-probe\report.json
```

`runs/v15-onnx-probe/report.json` 实测：ONNX Runtime 1.31.1 CPU provider；输入 `proprio(1,65)`、`reference(1,177)`、`previous_action(1,29)`、`memory(1,2,1,8,4,64)`、`step(1)`；输出 `actions(1,29)`、`present_memory(1,2,1,8,4,64)`、`observation(1,383)`，全为有限值。最近一次模型载入 2.20 s，单次全零输入运行 0.006 s（非吞吐基准），首五个 action 值 `[-0.2686, 0.3600, 0.3213, -0.5956, -0.5946]`。全零输入没有物理或策略意义，不是 G1 参考跟踪或开门成功。

### LoFT 真实权重，三帧离线几何

本机渲染的 `runs/fetch-coke-frames/0000.png` 至 `0002.png` 是静止 G1/冰箱场景的三个移动相机视角，旁存 `ground_truth.npz` 仅供离线评测。官方 `checkpoint.pt` 2,058,548,979 bytes，SHA256 `34d84932f658b99737a3ffe1df4a3a23bbc503dd8f11f4560125dbf21a21d032`，外置于 `Gala-upstreams/models/LoFT`。复现命令：

```powershell
uv venv .venv-loft --python 3.11
uv pip sync --python .venv-loft\Scripts\python.exe --torch-backend cpu requirements-loft-probe.lock
.venv-v15\Scripts\hf.exe download Svithjod/LoFT checkpoint.pt --revision 02e16fc13f1dc3f731020c34ee6e9073c6699480 --local-dir ..\Gala-upstreams\models\LoFT
$env:OMP_NUM_THREADS = '4'
.venv-loft\Scripts\python.exe -m loft.infer --images runs\fetch-coke-frames --checkpoint ..\Gala-upstreams\models\LoFT\checkpoint.pt --output-dir runs\loft-probe --device cpu --image-resolution 256 --max-points 100000
.venv-fetch-coke\Scripts\python.exe -m experiments.loft_probe_report --loft-npz runs\loft-probe\results.npz --truth-npz runs\fetch-coke-frames\ground_truth.npz --output runs\loft-probe\report.json
```

真实输出 `depth(3,224,304)`、`camera_poses(3,4,4)`、`intrinsics(3,3,3)`、10 万点限量点云；深度全有限。一次完整 CPU 命令耗时 `26.576 s`，其中 checkpoint 加载完成到文件保存间约 8.8 s；这只是一组 3 帧输入的测量，未测峰值内存。CPU 推理没有 GPU 显存占用。官方深度置信度的 10/50/90 百分位是 `1.001/5.542/9.913`，不能直接解释为 0–1 概率。

离线 `report.json` 用 MuJoCo 相机两两移动距离拟合得到 `2.8128 m/LoFT 单位` 的 clip 尺度，距离 RMSE `0.0111 m`；以该**真值拟合尺度**和近似图像缩放比较 150,314 个像素，深度 MAE `0.3770 m`、中位绝对误差 `0.0834 m`。三帧拟合样本很小，深度对应关系只做近似缩放，因此这组数不能证明泛化精度，也绝不能将真值尺度隐式用于在线感知。图像中可乐被闭门遮挡，LoFT 不提供其语义或位置。

## 模型接口核查

- 官方 1.5 manifest 的 `schema=holodeploy.supermimic_heft/1`、`control_hz=50`、`joint_names` 为 29 个身体关节，`reference_dim=177`、`observation_dim=383`、`reference_key=holomotion_1_5_reference_v1`、四个未来偏移 `+1/+6/+11/+16`。Gala 的 `v15_reference.py` 只校验世界系完整 G1 qpos（根部 7 + 身体 29）、关节顺序、50 Hz 时序和四个未来帧；**不伪造**官方 177 维 packet。实际 packet 打包应使用官方 HoloDeploy。
- 官方公开 HoloBrain-0.5 Continuous 模型卡给 LIBERO/RoboTwin processor；本次读取的 `robot_specs.py` 只有 ALOHA、UR5-WSG、Panda，未见 G1。模型文件约 2.24 GB，另需约 4.26 GB 的 Qwen3.5-2B。没有 G1 处理器、G1 冰箱 checkpoint 或真实推理输出，故不能把其关节中心节点输出直接送入 1.5。`v15_reference.py` 会拒绝节点位姿形状和错误关节顺序。
- LoFT `run_inference` 的 `camera_poses` 是相机到世界 `(N,4,4)`，`intrinsics` `(N,3,3)`，`depth` `(N,H,W)`；深度和相机平移有每个 clip 未知尺度。`loft_geometry.py` 未给定明确的米制标定比例时拒绝输出米制深度；LoFT 本身不产生可乐语义标签或门铰链参数。本机已完成离线 checkpoint 推理，尚未接入在线视觉。
- 原 Gala 路线 A：Planner 32 维潜变量 → Decoder 225 维 V2 五点；路线 B：Mink IK + FK → V2 五点。这两条路线仍作为独立对照保留，尚未完成冰箱动作。路线 C：HoloBrain-0.5 → 明确语义适配 → HoloMotion-1.5 为独立实验，目前因 G1 模型/处理器合同未验证而停止在接口闸门。

## 尚未完成与下一步

1. 本机未找到原始 `gala_fetch_coke_starter.zip`，用户已授权自行生成；本次使用的冰箱资产在上文列出。若后续发现 ZIP，应逐项比较几何、质量、摩擦及关节，而非默默替换。
2. 没有 `Gala-V2-Replay-5090.zip` / `frozen-model.json` / 原前进任务 `planner.pt`，无法复测历史主分支 3.7/5.7 cm 成绩；这不再阻塞当前 HoloMotion-1.5 主线。V2 资产缺口只影响历史对照，单独增加 GPU 不能补回权重。
3. 需先做碰撞约束的 Mink/FK 轨迹、门把手圆弧接触、手指闭合和可乐稳定持物，再接 V2 五点，逐帧报告门角、腕误差、机器人稳定性和罐位姿。任务状态机要求拇指与另一手指组接触、罐离架/离柜且持续持物 2 秒；不得用焊接或传送代替。
4. LoFT 已在短序列上运行，仍需独立已知尺寸标定、语义检测和多场景评估才能用于在线定位。需 HoloBrain 官方支持的 G1 推理合同及权重，才能验证真实输出与 1.5 的兼容。4 GB P620 显存不适合并行加载约 6.5 GB 的 HoloBrain/Qwen 权重；是否需要 GPU 服务器取决于上述资产/接口确认。未租用服务器。

本记录的物理诊断与 IK 数字来自本机 JSON 日志。尚无 G1 实际开门、抓罐、取罐，亦无自然语言到动作的完整闭环成功率。
