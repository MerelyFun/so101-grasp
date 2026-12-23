# 模型文件与仿真工具

[返回首页](../README.md) · [首次安装](QUICKSTART.md) · [真机接入顺序](HARDWARE.md)

以下命令在解压后的项目根目录执行，先激活虚拟环境。

要训练八物品策略，可直接克隆仓库并执行[第 10 轮入口](STUDY10.md)。训练包提供第 08 轮父权重和第 09 轮早期检查点。发布附件中的 `study09-step-1024.safetensors` 和 `study09-step-2048.safetensors` 仅含各 104 个 LoRA 张量，配合底模做同条件开发对照。两份权重都不含优化器。

## 项目包里的微调参数

| 本项目产物 | 压缩包内的关键文件 | 使用方式 |
|---|---|---|
| SmolVLA 方块分拣模型（压缩后约 164 MB） | `models/so101_smolvla/updated.bin` 和 `updated.json` | 保存相对官方 SmolVLA 发生变化的参数。`prepare_models.py smol` 会合并并核对完整模型，生成同目录的 `model.safetensors`。 |
| π0.5 水果抓取模型 | `models/so101_pi05_snacks_v3/adapter.safetensors` 和同目录 `stats.json` | 学习各阶段的关节与夹爪目标，依赖 π0.5 底模。 |
| 水果 V4 视觉校正层 | `models/so101_pi05_snacks_v4/visual_adapter.npz` | 与上一行的 V3 权重配套，`pi-fruit` 自动同时加载。不能单独运行。 |

水果参数和视觉校正层合计压缩后约 183 MB。两套演示都不需要重新训练。

## 底模和分词器

收到 **SO101-project.zip** 即可开始。14.5 GB 的 [π0.5 底模](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) 是官方预训练网络。本项目另行训练的水果抓取参数、视觉校正层和 SmolVLA 微调参数已经放在项目包内。底模和分词器请遵守 [Gemma 条款](https://ai.google.dev/gemma/terms)。

联网执行下列命令之一。两个方案都要体验就选 `all`。建议在安装好 Python 环境后另留至少 25 GB 磁盘空间。

```bash
python tools/prepare_models.py smol   # 只看 SmolVLA，下载约 2.94 GB
python tools/prepare_models.py pi05   # 只看 π0.5，下载约 14.5 GB
python tools/prepare_models.py all    # 两套都准备
```

- `smol` 下载 [SmolVLA](https://huggingface.co/lerobot/smolvla_base) 和 [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)。脚本用包内的 `updated.bin` 和 `updated.json` 还原本项目微调模型，输出 `models/so101_smolvla/model.safetensors`。成功提示为 `Verified SO-101 SmolVLA`。
- `pi05` 从 Hugging Face 下载固定版本权重和配置，再用 [OpenPI 对应的 PaliGemma 词表](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py) 与包内转换模板生成分词器。成功提示为 `Verified PI05 and tokenizer`。生成的目录如下。

```text
models/pi05_base/
├── config.json
├── model.safetensors
└── tokenizer/
    ├── tokenizer.json
    ├── tokenizer.model
    └── tokenizer_config.json
```

## 下载排障

若目标电脑不能联网，可先在另一台电脑准备模型，再复制整个项目目录（包括 `models/`，不含 `.venv/`）。目标电脑需单独安装依赖。

下载器锁定了三个官方仓库的版本，校验权重和词表的 SHA-256。重跑会复用已有文件。遇到不匹配先将提示的文件移出项目再重跑。若提示权限不足，用 `hf auth login` 登录有访问权限的帐号。仿真入口离线加载，准备模型时不要设置 `HF_HUB_OFFLINE=1`。

若只有 Windows 能访问 Hugging Face，可在同一解压目录用 Windows PowerShell 下载，然后回到 WSL 生成分词器。以下 Windows 命令需 Python 3.11 以上。

```powershell
py -m pip install huggingface_hub
py tools/prepare_models.py all --download-only
```

在 WSL 中再次执行 `python tools/prepare_models.py all`。已有权重会直接校验，分词器在已安装训练依赖的环境中生成。

## 其他仿真工具

| 想做什么 | 在项目根目录执行 | 预期现象 |
|---|---|---|
| 手动操作 | `bash tools/so101.sh viewer` | 拖动关节和夹爪滑条 |
| 浏览零食桌 | `bash tools/so101.sh snacks --soft` | 显示软体零食桌，按 R 重置 |
| 看机械臂抓袋 | `bash tools/so101.sh snacks --demo bag` | 夹住软袋，观察形变 |
| 无窗口验证软袋、薄片 | 分别运行 `bash tools/so101.sh demo bag` 和 `bash tools/so101.sh demo chip` | 打印夹前、夹后袋宽及薯片断裂结果 |
| 看方块分拣动画 | `python assets/so101/sort_demo.py` | 脚本读取仿真状态，用逆运动学抓放 |
| 相机分拣 | 安装 PyTorch 后运行 `bash tools/so101.sh sort-ai --seed 100 --trials 3` | 俯视相机+轻量学习策略，交接检查 3 局各 4/4 块入盒 |

交互窗口需要桌面显示或 WSLg。无显示器用表中的无窗口命令。方块分拣与软袋、薯片演示各有独立控制逻辑，成绩不能计入 π0.5。

## 交接文件

| 路径 | 用途 |
|---|---|
| `assets/so101/` | 机械臂、场景、网格、控制、推理和评分代码。[模型来源](../assets/so101/SOURCE.txt) · [许可证](../assets/so101/LICENSE) |
| `models/so101_sort/` | 相机方块分拣权重 |
| `tools/so101.sh` | 可移植入口，无需原机 WSL 用户名或盘符 |
