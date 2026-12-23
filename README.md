# SO-101 机械臂抓取与分拣

在 MuJoCo 中用英文指令控制 SO-101。可以直接复现两套辅助抓放演示，也可以接着训练八物品自主抓取策略。

**[第一次运行](docs/QUICKSTART.md)** · [下载项目包](https://github.com/MerelyFun/so101-grasp/releases/latest) · [失败分析与下一轮训练](docs/STUDY10.md) · [真机接入](docs/HARDWARE.md)

## 直接训练 π0.5 · study-10

使用 Ubuntu 24.04 或 WSL2、支持 CUDA 13.2 的 NVIDIA 驱动，建议预留 50 GB。下面最后一条命令会新建虚拟环境、安装依赖、校验训练数据和底模，然后开始 2,048 步联合训练。只想验证环境时，先看[分步命令](docs/STUDY10.md)。

```bash
sudo apt update
sudo apt install -y git python3.12-venv libosmesa6 libgl1 libglfw3 libglib2.0-0t64 ffmpeg
git clone --branch v1.2.0 --depth 1 https://github.com/MerelyFun/so101-grasp.git
cd so101-grasp
bash tools/study10.sh run
```

另开终端在同一目录运行 `bash tools/study10.sh status` 查看最近一步。中断后用 `bash tools/study10.sh resume`。训练完成后运行 `bash tools/study10.sh eval all`，在相同场景下比较第 09、10 轮。第 10 轮只调整闭爪附近的采样频率，效果待测。

## 目前能做到什么

| 任务 | 模型与控制方式 | 仿真结果 | 录像 |
|---|---|---|---|
| 红蓝方块按颜色入盒 | SmolVLA 选择轨迹，脚本抓放 | **30/30 局**，共 80 块正确入盒 | [看方块分拣](outputs/so101-smolvla-demo/both_10000.mp4) |
| 指定苹果或香蕉放入绿盘 | π0.5 V4 分阶段控制，视觉纠偏 | 首次 **10/12**，计入重试 **12/12** | [看苹果入盘](outputs/handoff-apple-v4/apple_36202.mp4) |
| 从八种物品中抓取指定的一件 | π0.5 联合微调，自主预测动作 | study-09 薯片袋独立验收持续抓起 **2/20**，完整放稳 **0/20** | [逐局数据](docs/study09-evidence.json) |

**目前仅支持仿真。** 真机抓放执行器尚未实现，RTX 5090 环境尚未实测。两套辅助演示的成绩不能用来衡量八物品自主抓取能力。[查看评分标准、报告和复测命令](docs/RESULTS.md)

## 我需要下载什么

从 [GitHub Releases](https://github.com/MerelyFun/so101-grasp/releases/latest) 的 **Assets** 选择附件。只看录像无需安装。普通 `git clone` 和 `Source code` 不含微调权重。

| 你的目标 | 下载附件 | 下一步 |
|---|---|---|
| 先跑一次仿真 | `SO101-project.zip`（359 MB）和 `SHA256SUMS.txt` | [安装环境并运行演示](docs/QUICKSTART.md) |
| 训练 study-10 | 直接克隆，入口自动取回训练包、底模和所需权重 | [第 10 轮计划](docs/STUDY10.md) |
| 重现 study-08 或旧 study-09 快照 | `SO101-training.zip`（142 MB，47 条示范和历史断点） | [历史训练命令](docs/TRAINING.md) |

第一次建议先跑方块分拣，脚本会下载约 2.94 GB 官方权重。水果演示与八物品训练共用约 14.5 GB 的官方 π0.5 底模，只需下载一次。

[模型文件与下载排障](docs/HANDOFF.md) · [开发与验收规范](AGENTS.md)
