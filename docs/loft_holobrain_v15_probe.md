# Fetch a Coke：LoFT + HoloBrain + HoloMotion-1.5 接口验证

2026-12-10。补充 docs/fetch_coke.md，不取代已有双路线。仅设计与执行说明，尚未运行模型。

## 选择依据

- 地平线 2026-12-02 官方发布明确将冰箱取水实验归于 HoloBrain-0.5 + HoloMotion-2 稠密模式，而非 1.5：https://www.horizon.auto/news/technology/490
- HoloMotion 1.5 可作为公开的完整动作跟踪基线。官方部署 https://github.com/HorizonRobotics/HoloMotion/blob/master/holodeploy/docs/controller/holomotion_1_5_deployment.md 要求 ONNX policy + manifest + SHA256，50 Hz reference_qpos，未来偏移 +1/+6/+11/+16（最远320 ms）。优先复用 HoloDeploy，不手写其观测打包或猜测张量。1.5 兼容性尚未验证。
- 保留 main 已有 Gala Planner 32→225 五点和 Mink IK 两路线，以 V2.0 为原始对照；新增 HoloBrain 直连参考适配实验，不更换原始控制器。V2.1 稠密接口发布后可追加官方路线对照。

## 第一项：LoFT 最小验证

官方 https://github.com/HorizonRobotics/LoFT README 支持 Python3.10–3.12、PyTorch>=2.4，CPU/CUDA 推理。使用独立 uv 环境，不覆盖现有 gvhmr、holoretarget 或 Gala 环境。先检查磁盘、GPU、网络及缓存，再安装匹配版本。仅下载 checkpoint.pt，代码和权重分别固定 revision 和校验和。

    git clone https://github.com/HorizonRobotics/LoFT.git
    # 在独立环境内安装匹配的 PyTorch/torchvision 后，进入 LoFT 根目录
    uv pip install -e .
    uv pip install huggingface-hub
    hf download Svithjod/LoFT checkpoint.pt --local-dir .
    python -m loft.infer --video /path/to/fridge.mp4 --fps 5 --checkpoint checkpoint.pt --output-dir outputs/fridge

首轮输入2–3秒静态场景移动相机视频，避免全长视频。所有选中帧共同推理，不能假定流式实时性。
官方输出 results.npz、point_cloud.ply、depth/*.npy、raw_outputs.pt；camera_poses 为相机到世界 (N,4,4)，intrinsics (N,3,3)，depth (N,H,W)。内参与深度对应预处理分辨率，不能直接混用原图像素。官方明确说明深度与相机平移共享每个 clip 的未知尺度，必须用可观测的已知几何尺寸/标定参考等恢复米制尺度并对齐 MuJoCo 世界。仿真真值用于诊断与评测，不暗中用于正式感知。LoFT 不提供可乐类别标签或冰箱铰链约束；需要单独的语义定位及关节几何估计。先报告尺度、相机/深度误差、置信度、显存和耗时，输出可视化，不必先接控制。

## 第二项：HoloBrain 输出审计

公开连续版 https://huggingface.co/HorizonRobotics/HoloBrain_v0.5 提供 LIBERO/RoboTwin processor 与配置，并需要额外 Qwen3.5-2B。先用官方支持的样例推理，核对原始/反归一化动作字段、单位、时间戳、节点、参考坐标、根部与手指是否存在。再用 G1 UniURDF 和真实观测结构验证适配。冰箱专用 G1 权重未确认公开；不可用通用 checkpoint 的输出冒充任务专用策略，也不能把关节中心的空间位姿等同于完整 G1 qpos。

## 第三项：1.5 直连验证

若输出含完整 G1 根部位姿和29个身体关节角且单位/映射正确，则只需 Adapter（时间重采样、坐标/旋转/关节顺序、连续性）生成50Hz参考。若缺根部/关节角或只有节点SE(3)，用 Mink 约束 IK 补全后才接1.5，标记为含IK路线；若缺足部/骨盆或观测无效，不生成虚假完整轨迹。手部独立控制。先记录参考并离线回放，再仿真闭环；先验证简单已知动作，不接真机。记录位置/姿态/关节跟踪、接触和失败原因。
沿用官方 manifest/reference packet 与本地安全检查。保留 V2.0 基线，不能直接将225维五点送入1.5。

## 首轮资源约束

优先本地 CPU 和已有 GPU，云4090首轮实例预算3小时（截图价1.38元/h）；分时测试两个模型，先下载/校验再执行，未授权不训练、不租更多时间、不更改已有环境、不连接真机。达到预算或接口不兼容则停止、保存日志和可复现命令。交付真实模型输出 shape、可视化、测量结果和阻塞，不将此文档当成实测。
