# SO-101 机械臂抓取与分拣

在 MuJoCo 中用英文指令控制 SO-101。可以直接复现两套辅助抓放演示，也可以接着训练八物品自主抓取策略。

**[第一次运行](docs/QUICKSTART.md)** · [下载项目包](https://github.com/MerelyFun/so101-grasp/releases/latest) · [继续训练](docs/TRAINING.md) · [真机接入](docs/HARDWARE.md)

## 目前能做到什么

| 任务 | 模型与控制方式 | 仿真结果 | 录像 |
|---|---|---|---|
| 红蓝方块按颜色入盒 | SmolVLA 选择轨迹，脚本抓放 | **30/30 局**，共 80 块正确入盒 | [看方块分拣](outputs/so101-smolvla-demo/both_10000.mp4) |
| 指定苹果或香蕉放入绿盘 | π0.5 V4 分阶段控制，视觉纠偏 | 首次 **10/12**，计入重试 **12/12** | [看苹果入盘](outputs/handoff-apple-v4/apple_36202.mp4) |
| 从八种物品中抓取指定的一件 | π0.5 联合微调，自主预测动作 | 上轮持续抓起 **0/32**，本轮可从第 640 步恢复，尚未评测 | 研发中 |

**目前仅支持仿真。** 真机抓放执行器尚未实现，RTX 5090 环境尚未实测。两套辅助演示的成绩不能用来衡量八物品自主抓取能力。[查看评分标准、报告和复测命令](docs/RESULTS.md)

## 我需要下载什么

从 [GitHub Releases](https://github.com/MerelyFun/so101-grasp/releases/latest) 的 **Assets** 选择附件。只看录像无需安装。普通 `git clone` 和 `Source code` 不含微调权重。

| 你的目标 | 下载附件 | 下一步 |
|---|---|---|
| 先跑一次仿真 | `SO101-project.zip`（359 MB）和 `SHA256SUMS.txt` | [安装环境并运行演示](docs/QUICKSTART.md) |
| 继续训练八物品策略 | 上述文件，再加 `SO101-training.zip`（142 MB，47 条示范和断点） | [导入数据并恢复训练](docs/TRAINING.md) |

第一次建议先跑方块分拣，脚本会下载约 2.94 GB 官方权重。水果演示与八物品训练共用约 14.5 GB 的官方 π0.5 底模，只需下载一次。

[模型文件与下载排障](docs/HANDOFF.md) · [开发与验收规范](AGENTS.md)
