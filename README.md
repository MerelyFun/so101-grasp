# SO-101 机械臂抓取与分拣

用一句英文指定八种物品中的一件，训练 SO-101 机械臂把它抓起并放入绿盘。评测在 MuJoCo 仿真中进行，无需连接机械臂。

## 第一次使用

**[下载 π0.5 训练包](https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/SO101-PI05-Study11.zip)** · [只下载源码、评测和录像](https://github.com/MerelyFun/so101-grasp/archive/refs/tags/v1.3.0.zip) · [版本说明和校验值](https://github.com/MerelyFun/so101-grasp/releases/tag/v1.3.0)

1. 完整解压。训练包进入 `SO101-PI05`，源码进入包含「训练面板.cmd」的目录。两个版本都能直接看评测和录像，无需显卡或训练依赖。
2. **Windows** 先按[新电脑准备](docs/STUDY11.md#新电脑准备)装好 WSL2 和 Ubuntu 24.04，再双击「训练面板.cmd」。**Ubuntu 24.04** 用普通用户运行 `bash tools/panel.sh`。保留启动窗口，浏览器显示「本机已连接」即可。单独双击 HTML 只能预览。
3. 顶部选择模型，点「训练成果」，再点「查看第 09 轮历史成果」或「查看 JEPA 01 历史成果」。可下载末步权重、看逐物报告、播放和下载录像。打开面板不会自动训练。

| 最新完成的实验 | 末步权重 | 开发集持续抓起 / 完整入盘 | 可直接查看 |
|---|---|---|---|
| π0.5 第 09 轮 | [2,048 步 LoRA · 7.2 MB](https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/study09-step-2048.safetensors) | 2/32 · 0/32 | [报告](outputs/study-09/weighted-2048/development.json) · [32 段录像](outputs/study-09/weighted-2048/) |
| VLA-JEPA 第 01 轮 | [2,304 步动作专家 · 621 MB](https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/jepa01-expert-2304.safetensors) | 0/32 · 0/32 | [报告](outputs/vla-jepa-so101/snack01/development/report.json) · [八任务合成录像](outputs/vla-jepa-so101/snack01-videos/development-group-0.mp4) |

两组开发场景和噪声不同，成绩分开看。权重需配合相应底模使用，不能单独续训。公开版支持训练 [π0.5 第 11 轮](docs/STUDY11.md#训练面板)。[VLA-JEPA](docs/JEPA.md) 的训练还需要本地双模型包中的特征和起始权重，这些输入未公开。

## 在本机或 RTX 5090 上训练 π0.5

选择本机显卡，首次训练建议使用「默认 · 推荐」。打开「环境检查」，按提示补齐系统组件，再做「GPU 首批自检」。点「开始训练」并确认后才会更新模型。面板可查看进度、日志，暂停并继续原实验。

以下单独入口只管理 π0.5 默认实验。VLA-JEPA 和自定义实验请在面板操作。

**Windows**　完整解压 `SO101-PI05-Study11.zip`，进入 `SO101-PI05`，双击 [一键训练.cmd](一键训练.cmd)，按 **Y**。第一次使用需要先配置 [WSL2 和 Ubuntu 24.04](docs/STUDY11.md#新电脑准备)。

**看进度**　双击 [训练进度.html](训练进度.html)，能看到当前阶段、训练剩余时间、可恢复步数、损失曲线和已评测局数。页面自动刷新，可以随时关掉。训练窗口请保持打开。

**暂停与继续**　双击 [暂停训练.cmd](暂停训练.cmd)，等训练窗口显示 **已暂停** 再关机。回到原文件夹，双击「一键训练.cmd」并按 **Y** 继续。意外关机后也用同一入口，程序从最近的完整断点恢复。

**Ubuntu 24.04**　在解压后的目录或此版本仓库根目录运行一行。按 **Y** 开始，中断后执行同一行继续。

```bash
bash tools/study11.sh
```

另开终端，在项目目录执行 `bash tools/study11.sh pause` 申请暂停，或执行 `bash tools/study11.sh status` 查看状态。

一体包已含 110 条示范、第 08 轮末步起始权重和第 09 轮末步对照权重，无需再下数据或训练前几轮。使用源码时，启动器按需自动下载并校验[第 11 轮数据附件](https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/SO101-study11-data.zip)。手动下载时请保持压缩，放在仓库根目录。

程序按需安装依赖、准备约 14.5 GB 的底模，再检查显存和首批梯度。建议预留 50 GB 空间。空闲的 32 GB 显卡优先将整个模型放在 GPU 上。完成 2,048 步后，程序自动对新旧模型各做 32 局仿真，在 `outputs/study-11/comparison.json` 中列出每种物品的变化。

**为什么做这轮实验**　上一轮选出的薯片袋模型独立测试只抓起 2/20，完整放稳 0/20。新数据补充了抓偏后回正、松爪后撤离的画面和动作。先看同场景下能否多抓起、放得稳、少误碰。第 11 轮尚无训练成绩，RTX 5090 实机表现待测。

[训练说明与数据审计](docs/STUDY11.md) · [第 09 轮逐局数据](docs/study09-evidence.json) · [仿真演示](docs/QUICKSTART.md) · [真机接入说明](docs/HARDWARE.md)

## 目前能做到什么

| 任务 | 模型与控制方式 | 仿真结果 | 录像 |
|---|---|---|---|
| 红蓝方块按颜色入盒 | SmolVLA 选择轨迹，脚本抓放 | **30/30 局**，共 80 块正确入盒 | [看方块分拣](outputs/so101-smolvla-demo/both_10000.mp4) |
| 指定苹果或香蕉放入绿盘 | π0.5 V4 分阶段控制，视觉纠偏 | 首次 **10/12**，计入重试 **12/12** | [看苹果入盘](outputs/handoff-apple-v4/apple_36202.mp4) |
| 从八种物品中抓取指定的一件 | π0.5 联合微调，自主预测动作 | study-09 薯片袋独立验收持续抓起 **2/20**，完整放稳 **0/20** | [逐局数据](docs/study09-evidence.json) |

**目前仅支持仿真。** 真机抓放执行器尚未实现。两套辅助演示的成绩不能用来衡量八物品自主抓取能力。[查看评分标准、报告和复测命令](docs/RESULTS.md)

## 复现已发布的演示和历史训练

从 [v1.2.0 发布页](https://github.com/MerelyFun/so101-grasp/releases/tag/v1.2.0) 的 **Assets** 选择历史附件。只看录像无需安装。普通 `git clone` 和 `Source code` 不含微调权重。

| 你的目标 | 下载附件 | 下一步 |
|---|---|---|
| 先跑一次仿真 | `SO101-project.zip`（359 MB）和 `SHA256SUMS.txt` | [安装环境并运行演示](docs/QUICKSTART.md) |
| 训练 study-10 | 直接克隆，入口自动取回训练包、底模和所需权重 | [第 10 轮计划](docs/STUDY10.md) |
| 重现 study-08 或旧 study-09 快照 | `SO101-training.zip`（142 MB，47 条示范和历史断点） | [历史训练命令](docs/TRAINING.md) |

方块分拣会下载约 2.94 GB 官方权重。水果演示与八物品训练共用约 14.5 GB 的官方 π0.5 底模，只需下载一次。

[模型文件与下载排障](docs/HANDOFF.md) · [开发与验收规范](AGENTS.md)
