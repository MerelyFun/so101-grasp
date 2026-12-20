# SO-101 复现与开发手册

[回到模型介绍和首次运行](../README.md)

以下命令在解压后的项目根目录执行，先激活虚拟环境。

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
| 浏览零食桌 | `bash tools/so101.sh snacks --soft` | 显示上图场景，按 R 重置 |
| 看机械臂抓袋 | `bash tools/so101.sh snacks --demo bag` | 夹住软袋，观察形变 |
| 无窗口验证软袋、薄片 | 分别运行 `bash tools/so101.sh demo bag` 和 `bash tools/so101.sh demo chip` | 打印夹前、夹后袋宽及薯片断裂结果 |
| 看方块分拣动画 | `python assets/so101/sort_demo.py` | 脚本读取仿真状态，用逆运动学抓放 |
| 相机分拣 | 安装 PyTorch 后运行 `bash tools/so101.sh sort-ai --seed 100 --trials 3` | 俯视相机+轻量学习策略，交接检查 3 局各 4/4 块入盒 |

交互窗口需要桌面显示或 WSLg。无显示器用表中的无窗口命令。方块分拣与软袋、薯片演示各有独立控制逻辑，成绩不能计入 π0.5。

## 真机接入顺序

现有程序仅控制 MuJoCo。**不要把仿真关节弧度、夹爪数值或保存的动作序列直接发给真机。**

在 Ubuntu 运行 `bash tools/so101.sh devices`。它只列出串口和相机候选节点，不打开设备，也不验证连接。显示 none 时检查 USB 是否已映射到当前 Linux 环境。WSL 用户参阅[微软 USB 连接说明](https://learn.microsoft.com/windows/wsl/connect-usb)。需要官方工具时，在激活的虚拟环境中运行 `python -m pip install 'lerobot[feetech,core_scripts]==0.7.0'`。

| 模型 | 可复用的推理部分 | 需要替换或重新验证的部分 |
|---|---|---|
| SmolVLA | `smolvla_eval.py` 的 load_policy、choose_ranked。128×128 俯视 RGB、状态和指令用于候选轨迹打分 | 256×256 定位画面、相机到桌面坐标、盒位、逆运动学、七组路点执行 |
| π0.5 V4 | `pi05_snacks_eval.py` 的 make_snack_predictor 和 VisualActionAdapter.wrap。九阶段分别输入 224×224 俯视 RGB 和状态 | 首帧水果轮廓、相机标定、校正层适用范围、env.step 和依赖仿真真值的评分 |

两套演示的输入键为 `observation.images.camera1` 和 `observation.state`。仿真状态按 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper 排列。建议先用实拍图和标定后的关节读数离线推理，仅保存预测，检查实际设备和仿真各轴的映射。

1. 按 [SO-101 官方指南](https://huggingface.co/docs/lerobot/en/so101) 确认手臂版本、供电、舵机和串口。用 `lerobot-find-port` 识别设备。保留已有校准，按设备需要完成标定，先验证读取关节和夹爪状态。
2. 依据实际相机校对视角和左右方向。逐轴核对关节顺序、角度单位、零位、软限位和夹爪开合方向。准备可立即断电的方式，在净空区域低速、小范围验证。
3. 有主臂时按 [LeRobot 遥操作与采集指南](https://huggingface.co/docs/lerobot/en/il_robots) 先录制并复查真实示范。只有从臂时，先确定可用的遥操作方式。真机数据需重新计算归一化统计，仿真数据与真机结果分开保存。
4. 建议先验证单件纸盒的抓起，逐步加入摆位变化和干扰物。先离线比对模型指令与真机示范，完成限位、速度、通信超时和急停检查后再做受监督测试。

## 交接文件

| 路径 | 用途 |
|---|---|
| `assets/so101/` | 机械臂、场景、网格、控制、推理和评分代码。[模型来源](../assets/so101/SOURCE.txt) · [许可证](../assets/so101/LICENSE) |
| `models/so101_sort/` | 相机方块分拣权重 |
| `models/so101_smolvla/` | 方块分拣微调差异、预处理和归一化配置 |
| `models/so101_pi05_snacks_v3/`、`models/so101_pi05_snacks_v4/` | 九阶段水果策略及配套视觉校正层 |
| `tools/so101.sh` | 可移植入口，无需原机 WSL 用户名或盘符 |

