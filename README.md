# SO-101 机械臂抓取模型

**[下载完整项目包（约 359 MB）](https://github.com/MerelyFun/so101-grasp/releases/latest)** · 在 Assets 下选 `SO101-project.zip`。首次运行建议先做 A 方块分拣，下载量较小。

这个项目让 SO-101 机械臂在 MuJoCo 仿真中根据一句英文指令抓放物品。**交付两套可演示的模型。** 第一次接触项目，建议先看下面两段录像，再选一套运行。看录像不用安装软件。

| 想看什么 | 用哪套模型 | 仿真成绩 | 先看效果 |
|---|---|---|---|
| 把红、蓝方块放进对应的盒子 | 微调版 SmolVLA，配合相机定位和轨迹规划 | 10 种布局、3 种指令，30/30 局成功 | [方块分拣录像](outputs/so101-smolvla-demo/both_10000.mp4) |
| 把苹果或香蕉放进绿盘 | π0.5 水果 V4，配合视觉纠偏 | 6 种留出布局，首抓入盘 10/12，允许再试一次后 12/12 | [苹果入盘录像](outputs/handoff-apple-v4/apple_36202.mp4) |

所有成绩都来自仿真。两套演示的成功率包含控制程序的辅助。目前没有真机驱动，也没有在 RTX 5090 上测试。**请先在电脑上运行，不要将仿真动作直接发送给真机。**

## 先选你要做的事

| 目标 | 下载与入口 |
|---|---|
| 运行两套辅助分拣 | 下载下文项目包，按第 2 节安装。方块用 SmolVLA，苹果或香蕉用 π0.5 V4 |
| 接真实 SO-101 | 先用 `bash tools/so101.sh devices` 枚举设备，再看[真机接入清单](docs/HANDOFF.md#真机接入顺序)。尚无可驱动真机抓放的命令 |
| 继续 π0.5 八物品联合训练 | 额外下载 [SO101-training.zip](https://github.com/MerelyFun/so101-grasp/releases/download/v1.1.1/SO101-training.zip)（约 142 MB），含 47 条示范和第 640 步断点。按[训练手册](docs/TRAINING.md)导入、续训或从官方底模重新微调。上轮最终开发集持续抓起 0/32，本轮未评测 |

两套 π0.5 共用一次下载的官方底模，各自的微调参数和控制方法不同。想继续研发的请用 v1.1.1 项目包。只跑演示可跳过训练包。

## 1. 拿到模型文件

无需登录 GitHub，直接打开[发布页](https://github.com/MerelyFun/so101-grasp/releases/latest)，下载 **`SO101-project.zip` 和 `SHA256SUMS.txt`** 到同一文件夹。Windows 示例用 `C:\SO101`，Ubuntu 用 `~/Downloads`。GitHub 自动生成的 `Source code` 和普通的 `git clone` 都缺少本项目训练的模型参数。已有完整 ZIP 可跳过下载，没有校验文件时跳过下面的 `sha256sum` 一行。

**解压后可直接看录像。运行模型需要先安装依赖并下载所选底模，无需重新训练。** 底模是官方已经训练好的通用网络。约 359 MB 的项目包里保留了我们针对 SO-101 训练的参数、仿真程序和录像。首次准备完成后，两套演示都能在本机离线运行。

| 选择 | 项目包里有什么（压缩后） | 首次还需下载 | 程序如何组合它们 |
|---|---|---|---|
| 方块分拣 | SmolVLA 更新过的参数约 164 MB | 官方 SmolVLA 和 SmolVLM2 共约 2.94 GB | 准备脚本合并参数，校验还原后的完整模型 |
| 水果抓取 | π0.5 水果参数和视觉校正层约 183 MB | 官方 π0.5 和分词器约 14.5 GB | 启动时加载底模，再载入水果参数和视觉校正层 |

只用一套就只下载对应底模。两套都用约需额外下载 17.4 GB，建议在安装 Python 环境后另留至少 25 GB 空间。若目标电脑不能联网，可在另一台电脑上完成模型准备，复制整个项目目录（包括 `models/`，不含 `.venv/`），在目标电脑单独安装依赖。

## 2. 第一次运行

下面按 Windows 11 + NVIDIA 显卡编写，建议预留 50 GB 空间。无需连接机械臂。原生 Ubuntu 24.04 用户装好 NVIDIA 驱动后直接从第二步开始。

### 第一步 · Windows 安装 Ubuntu

安装最新的 [NVIDIA 显卡驱动](https://www.nvidia.com/Download/index.aspx)。以管理员身份打开 PowerShell，按[微软 WSL 指南](https://learn.microsoft.com/windows/wsl/install)运行以下命令，然后重启电脑。

```powershell
wsl --install -d Ubuntu-24.04
```

重启后在开始菜单打开 Ubuntu 24.04，按提示创建 Linux 用户和密码。输入密码时屏幕不会显示字符。[WSL 使用 Windows 显卡驱动](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)，请勿在 WSL 内重复安装 Linux 显卡驱动。

### 第二步 · 在 Ubuntu 终端解压并检查仿真

以下命令全部在 Ubuntu 终端执行。`nvidia-smi` 应显示显卡型号。若看不到显卡，先检查驱动，Windows 用户还可在 PowerShell 运行 `wsl --update` 后重启。

```bash
nvidia-smi
sudo apt update
sudo apt install -y python3.12-venv libosmesa6 libgl1 libglfw3 libglib2.0-0t64 ffmpeg unzip
cd /mnt/c/SO101  # 原生 Ubuntu 请改为 cd ~/Downloads
sha256sum -c SHA256SUMS.txt
```

校验显示 `SO101-project.zip: OK` 后再继续。如果校验失败，请重新下载同一版本的两个附件。以下命令将项目解压到新目录 `~/so101`。

```bash
unzip SO101-project.zip -d ~/so101
cd ~/so101
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
bash tools/so101.sh verify
bash tools/so101.sh sort
```

第一次检查应看到 `Verified SmolVLA and PI05 V4 project files`，此时提示尚缺底模是正常的。最后一条是纯脚本自检，看到 `4/4 sorted` 说明仿真能运行。它没有使用下文的模型。

### 第三步 · 安装两套模型共用的 GPU 环境

以下示例使用 [PyTorch CUDA 13.2 安装源](https://download.pytorch.org/whl/cu132/torch/)。如果驱动不支持 CUDA 13.2，请更新驱动或按 [PyTorch 安装页](https://pytorch.org/get-started/locally/)选择兼容的 CUDA 版本。

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-pi05.txt
python -m pip check
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda')+1)"
```

应看到 `No broken requirements found`、显卡名称及含 `2.` 和 `cuda:0` 的计算结果。原机使用 RTX 4070 Laptop 8 GB、torch 2.15.0+cu132、torchvision 0.29.2。安装示例用 CUDA 13.2 源提供的 torchvision 0.29.1。两项演示已用原机环境和缓存底模复跑，未在全新 5090 环境验证安装。每次重新打开 Ubuntu，先运行 `cd ~/so101 && source .venv/bin/activate`。

### 选 A 或 B，先跑一局

下列快捷命令和后面的完整命令二选一。首次为所选模型运行 prepare，后续只需运行对应的 blocks 或 fruit。用 `bash tools/so101.sh help` 查看入口。

```bash
bash tools/so101.sh prepare smol
bash tools/so101.sh blocks both    # 可换成 red 或 blue
bash tools/so101.sh prepare pi05
bash tools/so101.sh fruit apple    # 可换成 banana
```

**A · SmolVLA 方块分拣**　首次联网下载约 2.94 GB。先运行下面两行，模拟器会执行 “Sort the red and blue cubes into their matching bins.”

```bash
python tools/prepare_models.py smol
bash tools/so101.sh smol-sort --task both --seed 10000 --trials 1 --video
```

下载器自动还原我们微调的完整模型，显示 `Verified SO-101 SmolVLA`。成功时应看到 `target 4/4, wrong 0`。相机识别方块位置，程序计算可行的抓放轨迹，模型结合画面和指令挑选轨迹。可以把 `both` 改为 `red` 或 `blue`，测试只分一种颜色。

**B · π0.5 水果 V4**　首次联网下载约 14.5 GB。模拟器会执行 “Pick up the apple and place it in the green tray.”

```bash
python tools/prepare_models.py pi05
bash tools/so101.sh pi-fruit --task apple --seed 36202
```

下载器显示 `Verified PI05 and tokenizer` 后即可离线运行。成功时会看到 `target placed=True`。把 `apple` 改为 `banana` 可测试香蕉。程序把任务拆成靠近、闭爪、搬运、松爪等九个阶段。每个阶段由 π0.5 根据新画面和关节状态给出动作，视觉校正层利用水果轮廓修正位置。默认只尝试一次。

**去哪看结果**　两条命令都在后台仿真，不弹窗口。终端最后给出报告路径，在同一目录打开 `.mp4` 录像。WSL 用户可运行 `explorer.exe outputs` 打开结果目录。方块报告是 `eval_info.json`，水果报告是 `snack_report.json`。如果 WSL 下载失败，请看[在 Windows 下载、回到 WSL 运行](docs/HANDOFF.md)。

## 3. 我们具体训练了什么

| 本项目产物 | 压缩包内的关键文件 | 使用方式 |
|---|---|---|
| SmolVLA 方块分拣模型 | `models/so101_smolvla/updated.bin` 和 `updated.json` | 保存相对官方 SmolVLA 发生变化的参数。`prepare_models.py smol` 会合并并核对完整模型，生成同目录的 `model.safetensors`。 |
| π0.5 水果抓取模型 | `models/so101_pi05_snacks_v3/adapter.safetensors` 和同目录 `stats.json` | 学习各阶段的关节与夹爪目标，依赖 π0.5 底模。 |
| 水果 V4 视觉校正层 | `models/so101_pi05_snacks_v4/visual_adapter.npz` | 与上一行的 V3 权重配套，`pi-fruit` 自动同时加载。不能单独运行。 |

另附 `models/so101_sort/` 中的轻量相机分拣模型和仿真场景。想复现上面的两套演示无需运行训练。

## 4. 成功率怎么算

- **方块分拣**　每种布局分别测试只分红色、只分蓝色和两色都分。指定的方块必须全部进对盒子，不能多放其他颜色。[30 局报告](outputs/so101-smolvla-eval/eval_info.json)中三条指令各 10/10，共正确放入 80 块。
- **水果入盘**　在训练时留出的六种布局上，苹果和香蕉分别从重置后的桌面开始。目标必须完整落在绿盘内并松爪放稳。两种水果首抓各 5/6，第二次尝试后各 6/6。历史配置最多允许三次，实际第二次就已全部成功。详见[逐局报告](outputs/so101-pi05-snacks-v4/fresh/snack_report.json)和[按尝试次数统计](outputs/so101-pi05-snacks-v4/comparison.json)。

复测完整历史组时，在准备好对应底模后运行以下命令。一次测试多局会比单次演示慢。某局失败时程序仍会保存结果并可能返回退出码 1。

```bash
bash tools/so101.sh smol-sort --controller matching --seed 20000 --trials 10
bash tools/so101.sh pi-fruit --task both --seed 38000 --trials 6 --attempts 3 --no-video
```

[开发手册](docs/HANDOFF.md)包含底模下载来源、网络故障处理、仿真操作、真机接入前的检查。

参与开发或使用编程代理维护项目时，请先读[开发与验收规范](AGENTS.md)。
