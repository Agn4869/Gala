# Gala 部署

| 用途 | 入口 |
| --- | --- |
| G1 EDU 29 轴 · Orin · JetPack 5.1 · HoloMotion v1.4.0 | [现场手册](orin/README.md) · [现场速查](orin/FIELD.md) · [下载部署包](https://github.com/Agn4869/Gala/releases/tag/g1-orin-v1.0.0) |
| HoloMotion V2 · 单 G1 · MuJoCo | [仿真回放](../experiments/v2_replay/README.md) · [训练与部署验收](../docs/deployment.md) |
| Agent、任务编排与工作台 | [RUA-G1](https://github.com/Agn4869/RUA-G1) |

Orin 目录迁自 [g1-orin-deploy 的已发布版本](https://github.com/Agn4869/g1-orin-deploy/tree/217b9a3)。从 Gala 根目录运行 `python deploy/orin/package.py`，在 `deploy/orin/dist/` 生成 Windows 完整包、Orin 恢复包和 SHA-256 清单。打包过程在本地校验源文件和 ZIP 完整性。

旧 Orin 包对应 HoloMotion v1.4.0。Gala 的 V2 Planner 仍走自己的仿真和验收流程。把部署包迁入 Gala 后，包内现场手册、动作数据、默认执行权限和联网方式沿用原版本。
