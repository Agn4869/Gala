# G1 真机部署与采集手册

适用设备为 G1 EDU 29 自由度、机载 Orin PC2、JetPack 5.1 系列及 HoloMotion v1.4.0。本文记录 2026-12-14 这台设备的配置。其他型号、镜像或遥控器映射需重新核对。

**如果还是上次那台 G1，直接走第一节。** Orin 已经装过镜像、两份模型、两个动作和脚本。每次开机不必传 21 GB 镜像，也不必重新安装。上次太极结束后发生了持续摆动，原因未确认。先做只读检查，不要把校验成功当成运动许可。

[下载 Windows 完整包](https://github.com/Agn4869/g1-orin-deploy/releases/download/v1.0.0/G1-Desktop-v1.0.zip) · [下载 Orin 恢复包](https://github.com/Agn4869/g1-orin-deploy/releases/download/v1.0.0/G1-Orin-v1.0.zip) · [现场速查](FIELD.md)

## 1　下次到现场，用这台电脑和这台机器人

1. 笔记本接电源，网线接开发网口。让现场人员按设备手册落实防跌倒保护和急停。不要在运行中调绳或拆绳。
2. Windows 上解压 G1-Desktop，双击 G1启动.cmd。不要从 ZIP 内直接运行。先按 1，只校验电脑上的文件。按 2 检查远端主机、镜像和容器。SSH 和 sudo 密码都在本机终端输入，输入时不会显示。首次连接核对主机指纹，指纹变化时先找管理员确认。
3. 按 3 确认太极 1110 × 29、闪身步 745 × 29。按 4 需看到 HoloMotion Docker check PASSED。检查用的容器结束自动退出，所以 docker ps 之后为空是正常的。4 可能检查镜像内置 Qinghai，实际文件看 3。两项都不会执行动作。
4. 按 5 看 WSL 路由，核对连接 G1 的有线网卡，再输入显示的名称。上次是 eth3，每次以现场为准。诊断 10 秒后按 6，独立采集窗口出现。确认 lowstate 计数连续增加、文件在增长。先录一段静态状态。计数不动就先查采集。
5. 主窗口按 S 登录 Orin，看到部署目录和动作列表即可。**S 不会接管机器人。** 这一版没有一键运动。现场安全检查和控制边界见第二节。采集窗口保持开启。
6. 实验结束、机器人已按现场规程得到支撑且退出控制后，再多录几秒，在采集窗口按 Ctrl+C，等进程退出。回主菜单按 7 看文件，按 8 画图。若仍在 SSH 里先输入 exit 返回菜单。不要在机器人依靠策略站立时直接关闭终端或停止容器。

| 在哪里 | 做什么 | 典型提示 |
|---|---|---|
| Windows 主窗口 | 菜单、远端检查、SSH | 选择 |
| 独立采集窗口 | 只读接收反馈，保存到电脑 | counts: lowstate=... |
| SSH 里的 Orin | 查看远端动作、镜像及运行状态 | unitree@ubuntu |
| Docker 容器 | 脚本临时创建，内含 ONNX 和运行时 | 无需手工进入 |

## 2　现场控制边界与上次实验

在 Orin 的 SSH 窗口可重复运行下面的无动作检查。上面的菜单 3 和 4 已包含最后两项。

```bash
cd ~/G1_Orin_Deploy
bash motion.sh list
sudo docker ps -a
bash motion.sh verify
bash motion.sh check
```

- verify 逐个使用断网临时容器检查哈希、单文件选择、关节矩阵和有限值。check 检查镜像环境。均不验证实时闭环、急停、控制权、足底受力或现场净空。docker ps 只能看到本机 Docker 容器。
- 唯一正式入口为 Orin 目录内的 `bash motion.sh start taichi`。命令先预检，停在确认提示时直接回车可取消。输入提示所要求的确认词会启动具有主机网络及特权的低层控制容器。仅限熟悉该机的操作员按本机手册完成保护、控制权、独立急停和无其他指令源验证后使用。未解决上次持续摆动前先做离线复核。不要把正式入口当作连通性测试。
- 本版日志中 Dual policies loaded 和 Policy node setup completed 只说明初始化完成。核对 Current motion clip 为 taichi.npz、1110 帧、ONNX 后端。旧版默认 TensorRT 初始化曾耗尽内存。不要同时启动第二个控制器。
- 历史状态机映射见 FIELD.md。不得把状态转换当成连续按键指令。出现振荡、异常发热、保护绳受力异常或通信失效时停止试验，按现场已验证的应急方案处置。SSH、Ctrl+C 和 docker stop 不能替代独立急停。
- 太极在这台真机上执行过，结束后曾出现约 1.24 Hz 摆动；绳张力是待验证因素。对照稳定站立、切换前后数据和录像再判断。没有证据说明已彻底解决。
- shanshenbu.npz 是原速 14.9 秒平滑版，仅供校验。对该版本的仿真发现右踝越限，脚本拒绝启动。90% 降速、局部收幅 20% 的候选均未打包。所谓 20% 是第一步附近髋和踝横滚参考变化量最多缩小两成，时间不变。未对候选做实机验收。
- 不要把本包用于其他训练模型。镜像内的官方动作模型使用 604 维输入、KV 缓存和步号，另有速度模型。换权重须重新验证关节映射、归一化、时序和双策略切换。

## 3　换电脑时才需要做的准备

Windows 需要 Python 3.10 或以上、OpenSSH 客户端、WSL2 Ubuntu-24.04。先在 PowerShell 看实际配置。历史有线地址 192.168.123.99/24，只在确认未占用时使用，不配默认网关。其他电脑用不同地址。默认目标为 192.168.123.164。

```powershell
python --version
wsl -l -v
Find-NetRoute -RemoteIPAddress 192.168.123.164
Test-NetConnection 192.168.123.164 -Port 22
wsl -d Ubuntu-24.04 -- ip route get 192.168.123.164
```

如果路由走 VPN 或 WSL 的 NAT 网关，先解决直连、DDS 组播和防火墙问题。SSH 能通不等于 DDS 能收。WSL 必须能看到机器人所在的直连网卡。有需要可在启动菜单前设置本次终端变量。

```powershell
$env:G1_IP='192.168.123.164'
$env:G1_WSL='Ubuntu-24.04'
.\G1启动.cmd
```

WSL 采集复用用户主目录下的 unitree-g1-venv。下面在 Ubuntu 里运行。已有环境只做最后一行导入检查。新装先按 [Unitree SDK2 Python 说明](https://github.com/unitreerobotics/unitree_sdk2_python) 配置其要求的 CycloneDDS 和编译依赖，缺少依赖时不要继续现场实验。

```bash
python3 -m venv ~/unitree-g1-venv
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git ~/unitree_sdk2_python
~/unitree-g1-venv/bin/python -m pip install -e ~/unitree_sdk2_python
~/unitree-g1-venv/bin/python -c 'from unitree_sdk2py.core.channel import ChannelSubscriber; from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_'
```

离线画图依赖安装在 Windows Python。PowerShell 在 G1-Desktop 目录执行。

```powershell
python -m pip install -r record/requirements-visualization.txt
python record/visualize_g1_lowstate.py
```

## 4　换 Orin 或恢复丢失目录时才需要上传

只下载 G1-Orin-v1.0.zip 到 Windows。电脑完整包也包含同样的 orin/ 文件。原机目录已存在时不覆盖，先用菜单 3 对照。全新安装时在下载目录用 PowerShell 上传 ZIP。

```powershell
scp .\G1-Orin-v1.0.zip unitree@192.168.123.164:~/
ssh unitree@192.168.123.164
```

接下来是 Orin 的 Bash。仅当目标目录不存在时解压。若已有目录，以下代码保留原文件。

```bash
cd ~
if [ -e G1_Orin_Deploy ]; then
  echo '目录已存在，未覆盖'
else
  python3 -m zipfile -e G1-Orin-v1.0.zip .
  cd G1_Orin_Deploy && chmod +x motion.sh entry.sh && sha256sum -c SHA256SUMS
fi
sudo docker image inspect horizonrobotics/holomotion:v1.4.0-orin-jp5.1-arm64 --format '{{.Architecture}} {{.Id}}'
```

本包不含镜像。只有 inspect 提示镜像不存在时，才需从可信来源取得适合这台 Orin 的原版 tar，传至 Orin 后执行 `sudo docker load -i ~/holomotion-v1.4.0-orin-jp5.1-arm64.tar`。此前实机镜像 ID 前缀 b15f49cea99e，动作模型 SHA-256 为 859174937272747e762075db482e2b8d05d40dacb3a09884fc9d7d42086bbffe。不同版本不要套用本手册。完成后回到第一节。

## 5　数据在哪里，怎么重新打包

- 新工具数据在 **解压目录/record/results/日期_时间/**。旧菜单历史数据仍在原工作区 G1_data_record_handoff/data_record/results/。两套采集程序不要同时运行。
- lowstate.csv 提供 q、dq、tau_est、温度和 IMU。tau_est 是估计力矩。另存 manifest.json 和 topic_health.csv。菜单 6 禁用两类查询客户端，不发送运动指令。独立记录不含完整策略目标角或 ONNX 输出，时间分析要检查 tick 缺口。录制窗口退出前别拔线。
- **重新出包** 在仓库根目录运行 `python package.py`。dist/ 下生成两个 ZIP 和 SHA256SUMS.txt。不需要 GitHub 也能打包。用 `Get-FileHash .\dist\*.zip` 对照摘要。不要直接把整个桌面或采集目录压缩上传。
- 校验清单与已验证文件绑定。修改后校验失败时先明确差异，不能只改哈希绕过复核。生成包只取白名单，不含登录凭据、日志、采集结果、Docker 镜像、ONNX 权重及仿真训练环境。
- 本仓库是现场操作与恢复包。没有替换原桌面菜单。HoloMotion 上游见 [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)。本包只用于个人项目，分享前确认第三方数据和依赖授权。
