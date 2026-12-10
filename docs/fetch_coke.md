# Gala / Fetch a Coke：冰箱取可乐实验任务

日期：2026-12-10。设计规范与阶段计划；实测记录见 `fetch_coke_local_2026-12-10.md` 和 `fetch_coke_v15_revo2_2026-12-10.md`。保留原 main、phyzoic、feature/v2-five-point-replay 分支；不覆盖既有 Planner 或环境。

## 1. 目标及范围

输入自然语言“打开冰箱，帮我拿一罐可乐”。在单环境 MuJoCo G1 中完成观察、接近冰箱、抓把手、打开有物理铰链的门、识别目标罐、实际接触抓取、取出并退至安全站位。第一版不要求关门或交付给真人。仿真优先，禁止连接真机。

官方 HoloMotion-2 报告（https://arxiv.org/pdf/2611.41643，§5.1，表6）在 G1 取水任务中使用700条训练示范、20次真机试验、成功率80%，HoloBrain输出稠密参考点，底层50Hz。不能将公开 HoloBrain 通用权重视为已具备冰箱专用策略，也不能将 V2.0 五点等同于报告中的 V2.1 稠密接口。官方结果仅为参考，不是 Gala 的验收成绩。

## 2. 公共架构与两条规划路线

语言 → HoloAgent 风格任务调度（先本地确定性流程，可选 OpenAI API）→ 共享 SkillGoal → A 或 B → 完整 G1 36 维参考 → HoloMotion-1.5（50 Hz）→ MuJoCo G1 + 独立 BrainCo Revo2 手指控制 → 状态反馈。V2 五点控制器保留为历史对照，不再作为项目启动条件。
视觉侧：RGB帧及标定 → LoFT几何 + 单独语义检测/分割 → 目标物体位姿及置信度 → SkillGoal。
HoloBrain-0.5 是可选的操作目标/动作块提供者，不是文本任务调度器。其本体化动作必须经语义、坐标和时序适配，不能直接当作五点。若只能输出稠密目标且五点投影损失不可接受，则记录失败，待匹配控制器开放后增加独立稠密对照，不修改原五点基线。

- A：保留 Gala 已有 75维步行观测与32维潜空间、冻结 Decoder 的 225维未来五点参考。增加经约束 IK/FK 补全到根部位姿和29关节的步骤，明确检验欠定性与不可达目标；旧 checkpoint 不覆盖。HoloBrain 仅作为独立候选来源，先验证 G1 适配。
- B：Mink/MuJoCo 约束全身 IK + FK + 轨迹插值。约束腕部目标、支撑脚、骨盆姿态、关节限位、碰撞距离；使用已验证步行规划或步态基线提供移动参考（IK 本身不负责动态步态和平衡）。输出同样的36维完整参考给1.5。原 V2 五点预览代码保留。
- 手指是独立控制通道；当前实验用外置 BrainCo Revo2 左右五指模型，每手六个主动关节和五组从动关节，不能套用原 Unitree/Dex3 三指关节映射。身体29关节控制器不输出灵巧手命令。
- A/B 共享相同初态、种子、场景、任务状态机、目标信息、控制频率、底层权重和预算；单独记录失败。先用同一真值目标比较规划，再替换视觉输入。不能将改变感知和控制器版本造成的差异归因于规划器。

## 3. 仿真资产与技能

复用现有 G1 MJCF 与官方控制器资产。优先有许可证的可动冰箱资产（例如检查 RoboCasa 或 PartNet-Mobility 的冰箱，按需转换并记录许可），若转换成本高则建立简洁 MJCF 冰箱：门铰链、角度限位、阻尼、把手碰撞体、货架、自由刚体可乐罐、可调摩擦/质量。门和罐由真实接触和物理积分移动，不用脚本传送物体、焊接约束或直接驱动门来冒充成功。

状态机（每个状态有 timeout、实际测量的完成条件、失败分类及安全停止）：
1. observe_fridge：识别冰箱及可接近区域；未知时停下重观测。
2. walk_to_fridge：利用现有 forward_task 扩展转向和安全站位，避开门扫掠范围。
3. reach_handle：计算抓把手的 TCP 位姿、预抓取点及碰撞检查。
4. grasp_handle / open_door：闭合手指，沿门铰链圆弧连续跟随，检查实际门角和接触，必要时重定位。手腕轨迹不能简单沿直线拉门。
5. observe_coke：门打开后重新识别罐，不能从初始 RGB 读取被遮挡目标。
6. reach_coke / grasp_coke：规划预抓取、接近、闭手，检查罐实际接触和相对运动。
7. extract_and_retreat：提起并移出货架，安全退步、稳定持物；检查门和机器人无非预期碰撞。

开门的几何基线：p_handle(theta)=c+R_axis(theta)(p_handle(0)-c)，同时跟踪把手方向；铰链轴、位置和角度初期取仿真真值（诊断），后续估计。不能凭 LoFT 点云自动断言已经知道关节轴或把手语义。

## 4. 接口草案（先核对现有 Gala 源码，不重复建设）

SkillGoal: skill, target_id, target_pose_world, frame_id, timestamp, confidence, constraints, timeout_s。
SkillFeedback: status, observed_pose, error, contact_summary, failure_reason。
ReferenceAdapter: 时间戳和明确的参考坐标系，未来20/40/60/80/100ms五点位姿，旋转6维，按现有 Gala 的实测骨盆系约定转换和归一化；核对实际关节/关键点顺序、ONNX接口与频率。50Hz 控制使用本地测量反馈；感知和 VLA 可以低频异步更新目标，过期结果拒绝，任务切换按速度/连续性约束处理。手部命令单独带限位。
PerceptionProvider: ground_truth | rgbd | loft_semantic；返回相同目标合同，附尺度、标定、置信度和时间戳。LoFT 不提供语义物体标签；配合开放词汇检测/分割或任务指定检测器。LoFT 当前公开推理按 clip 处理，先离线验证尺度、相机位姿、深度及延迟，再评估滑窗低频更新。标定后转入 MuJoCo 世界/机器人坐标系；不能用评测真值暗中修正在线视觉输出。
HoloBrainProvider: 先检查官方 checkpoint、Qwen3.5-2B 依赖、UniURDF、输入观测及真实动作张量。公开 Continuous model card 只给 LIBERO/RoboTwin 的 processor/inference 示例，G1 冰箱任务 checkpoint 可用性未核实。先跑官方最小推理/接口审计，再在 G1 场景尝试；若不适配，报告 blocker，使用 IK 完成基线而不是伪造模型输出。

## 5. 分阶段推进和预算

P0（本地 CPU）：用有效站立及公开动作参考验证1.5 ONNX、HoloDeploy MuJoCo HAL、50 Hz 物理闭环，记录根部/29关节误差、稳定性、延迟和视频。P1：路线 B 加机器人/冰箱碰撞约束，产生完整 G1 参考，先无意外碰撞地触把手。P2：沿铰链圆弧开门，建立 Revo2 对向抓把手、独立指令及持物控制；再尝试取罐。P3：路线 A 的225维参考补全到36维并与 B 比较。P4：LoFT、语义视觉和 HoloBrain 在独立接口验证后才接入控制；HoloAgent 最后接任务调度。全程只运行仿真，不把静态或视频结果当作完整任务成功。
首轮 GPU 按3小时上限（RTX4090截图1.38元/h，4.14元实例费）用于最小推理/验证；存储、API另计。先核查磁盘、模型大小、网络与已有缓存；LoFT和HoloBrain可分时执行以避免24GB显存溢出。达到预算或不可修复阻塞则停止并记录。未授权不启动大规模训练、不修改已有uv环境、不安装整套ROS2或系统CUDA。按需独立环境及锁定版本；权重与数据外置，不提交密钥。

## 6. 验收（初始提案，需以实际资产尺度校准）

固定场景一次成功后，分别对 A/B 用10个相同种子运行；随机化阶段再用至少20个共用种子，报告分子/分母及失败原因，而非仅给成功视频。暂定：站位误差≤0.15m，腕目标误差≤0.05m（实际抓取另用更严格接触判据），门实测角≥60°（或按可达取物开度校准），罐离开货架和冰箱内部、无掉落、持物稳定≥2s，无跌倒或非预期碰撞。抓取以接触、物体移动及持物稳定判定，不以到达目标替代。记录门角、腕误差、根部姿态、关节限位、接触/物体位姿、任务时间、每模块延迟、GPU峰值、失败分类。视觉对照单独评测位置/尺度误差及推理延迟；运行日志明确区分 GT/RGB-D/LoFT 和真实 HoloBrain/替代基线。
交付：可复现配置和命令、依赖锁、资产清单与校验和、逐阶段 report.json、轨迹 CSV、视频、A/B 对照表、已知限制。记录真实结果，不填写预期值冒充实测。

参考：
- HoloMotion-2：https://arxiv.org/pdf/2611.41643
- HoloBrain-0.5：https://huggingface.co/HorizonRobotics/HoloBrain_v0.5
- HoloAgent：https://github.com/HorizonRobotics/HoloAgent
- LoFT：https://github.com/HorizonRobotics/LoFT
- Mink：https://github.com/kevinzakka/mink
- Gala 已有基线：docs/forward_task.md、docs/roadmap.md、docs/holo_integration_2026-12-10.md

本次仅提交设计规范，没有运行仿真、租用服务器、下载权重或修改控制代码。
