# Phyzoic 原生 G1 · RTX 5090 训练包

从本目录运行命令。项目使用 Phyzoic 2026b 原生物理后端、InstantTrack/SuperMimic 学习器和 HoloMotion v1.4 运动跟踪接口。训练资料含 41 个 30 Hz 参考 CSV、G1 资产、已导出的 FK 数据及一对回归用参考（30 Hz 源 CSV 和对应的 50 Hz NPZ）。完整路径见[文件清单](docs/文件清单.md)。目录中的许可与第三方声明随数据保留。

## 在训练机上首次运行

在已安装 Phyzoic 的 Windows 5090 机器解压，进入 `Phyzoic-G1`。以下命令中的安装路径需与目标机一致。Python 使用所选 Phyzoic 宿主的 ABI，安装项目原定的 cu128 wheel。记录宿主 build、驱动、Python 与依赖版本，四组实验共用这套环境。

```powershell
$phy = 'C:\Program Files\Phyzoic\Phyzoic 2026b'
& "$phy\python_runtime\python.exe" -m venv --system-site-packages .runtime\g1-training
$py = '.\.runtime\g1-training\Scripts\python.exe'
& $py -m pip install torch==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install numpy pyyaml tensorboard onnx onnxruntime
& $py -c "import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0))"
& $py scripts/experiment_b.py --short --sim-root $phy --dry-run
& $py scripts/phyzoic_entry.py check --sim-root $phy --device cuda:0 --num-envs 2 --motion-dir evaluation/walk --run-dir runs/native-check
```

核对 `runs/native-check/report.json` 中的 `status`、`native_executor` 和 `state_tensor_device`，确认原生后端与状态张量都在 CUDA。训练默认使用已随包提供的 FK JSON，常规训练不调用离线模型转换工具。

```powershell
& $py scripts/experiment_b.py --short --sim-root $phy
& $py scripts/experiment_b.py --sim-root $phy --iterations 5000
& $py scripts/experiment_b.py --resume --sim-root $phy --iterations 10000
& $py -m tensorboard.main --logdir runs
```

第一条运行 Joint Attention、有效 batch 4096、microbatch 2048 的 8 轮短测。第二、三条共享正式 B 组目录，各脚本包含一次原生仿真评估。A 使用原 Temporal，C 使用 Joint 整批，D 在 C 上启用手工 CUDA Graph。比较时固定环境数、参考集、种子和训练轮数。持出集可通过 `--eval-motion-dir` 指定。直接调用 `phyzoic_entry.py train` 时请显式给出 `--device cuda:0 --motion-dir data/motions_multiaction`。完整实验与部署命令见 [A–D 与 Orin 适配](JointAttention-5090.md)。

## 本地复核与重新打包

```powershell
python tests/test_joint_attention.py -v
python tests/test_bptt_cpu.py -v
python tests/compare_training_cpu.py --compare tests/fixtures/cpu_reference.json
python scripts/package_5090.py ../Phyzoic-G1-new.zip
```

最后一项 CPU 数值对照使用 Python 3.13.5、Torch 2.11.0+cpu、单线程生成的逐位摘要；其他 Torch/BLAS 版本用容差测试解释结果。测试以参考转移替代物理执行器。打包工具校验动作清单中的哈希，仅收集源码、文档、许可、模型资产、参考数据与测试夹具。已有训练输出继续保存在原机器的 `runs/`。

从 [train.py 的中文导读](训练代码导读.md) 开始阅读。非零初始航向、采样边界、图捕获和实验计时的证据及处理条件见[代码审查与验证](docs/代码审查与验证.md)。当前包可进入 5090 短测，Orin 闭环和真机验收仍需独立完成。
