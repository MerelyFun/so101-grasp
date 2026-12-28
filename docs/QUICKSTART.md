# 从零运行 SO-101 仿真

[返回首页](../README.md) · [已安装环境，直接跑一局](#运行演示)

## 打开训练面板

下载并完整解压 [π0.5 第 11 轮训练包](https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/SO101-PI05-Study11.zip)，进入 `SO101-PI05`。已有新版 GitHub 源码时可直接进入仓库根目录。Windows 先完成下方第 1 步，再双击「训练面板.cmd」。Ubuntu 24.04 用普通用户运行 `bash tools/panel.sh`。面板只在本机提供服务。请保留启动窗口。

在顶部选模型，点「训练成果」后选择「查看第 09 轮历史成果」或「查看 JEPA 01 历史成果」。报告与录像已随包提供，查看时不需要 GPU 或安装训练依赖。权重可在面板单独下载。详见 [π0.5 成果](STUDY11.md#训练成果)和 [VLA-JEPA 成果](JEPA.md#训练成果)。

训练 π0.5 时选本机显卡，保留「默认 · 推荐」，点「环境检查」核对资源。点「开始训练」并确认后才会开训。VLA-JEPA 训练所需的本地双模型包未公开。

π0.5 默认实验也可双击「一键训练.cmd」并按 Y，或在 Ubuntu 运行 `bash tools/study11.sh`。下面的独立进度和暂停入口仅适用于这项实验。

双击「训练进度.html」可随时看进度。双击「暂停训练.cmd」，等原窗口显示“已暂停”再关闭。在同一目录重新打开「一键训练.cmd」并按 Y 即可继续。Ubuntu 在另一终端进入项目目录运行 `bash tools/study11.sh pause`。

## 运行方块分拣或水果入盘演示

从 [v1.2.0 发布页](https://github.com/MerelyFun/so101-grasp/releases/tag/v1.2.0) 下载 `SO101-project.zip` 和 `SHA256SUMS.txt`。Windows 用户把两个文件放进新建的 `C:\SO101` 文件夹，Ubuntu 用户放在 `~/Downloads`。暂时不要解压。只跑演示无需训练包。

下面按 Windows 11 + NVIDIA 显卡编写，建议预留 50 GB 空间。无需连接机械臂。原生 Ubuntu 24.04 用户装好 NVIDIA 驱动后直接从第 2 步开始。

## 1. Windows 安装 Ubuntu

安装最新的 [NVIDIA 显卡驱动](https://www.nvidia.com/Download/index.aspx)。以管理员身份打开 PowerShell，按[微软 WSL 指南](https://learn.microsoft.com/windows/wsl/install)运行以下命令，然后重启电脑。

```powershell
wsl --install -d Ubuntu-24.04
```

重启后在开始菜单打开 Ubuntu 24.04，按提示创建 Linux 用户和密码。输入密码时屏幕不会显示字符。[WSL 使用 Windows 显卡驱动](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)，请勿在 WSL 内重复安装 Linux 显卡驱动。

## 2. 解压并检查仿真

以下命令全部在 Ubuntu 终端执行。`nvidia-smi` 应显示显卡型号。若看不到显卡，先检查驱动，Windows 用户还可在 PowerShell 运行 `wsl --update` 后重启。

```bash
nvidia-smi
sudo apt update
sudo apt install -y python3.12-venv libosmesa6 libgl1 libglfw3 libglib2.0-0t64 ffmpeg unzip
cd /mnt/c/SO101  # 原生 Ubuntu 请将这一行替换为 cd ~/Downloads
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

## 3. 安装 GPU 环境

以下示例使用 [PyTorch CUDA 13.2 安装源](https://download.pytorch.org/whl/cu132/torch/)。如果驱动不支持 CUDA 13.2，请更新驱动或按 [PyTorch 安装页](https://pytorch.org/get-started/locally/)选择兼容的 CUDA 版本。

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-pi05.txt
python -m pip check
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda')+1)"
```

应看到 `No broken requirements found`、显卡名称及含 `2.` 和 `cuda:0` 的计算结果。原机使用 RTX 4070 Laptop 8 GB、torch 2.15.0+cu132、torchvision 0.29.2。安装示例用 CUDA 13.2 源提供的 torchvision 0.29.1。两项演示已用原机环境和缓存底模复跑，未在全新 5090 环境验证安装。每次重新打开 Ubuntu，先运行 `cd ~/so101 && source .venv/bin/activate`。

要训练八物品策略，完成第 3 步后进入[第 10 轮计划](STUDY10.md)或[历史训练手册](TRAINING.md)。无需安装 SmolVLA 权重。

## 运行演示

以下两项任选一项。第一行准备模型，只需成功执行一次。第二行可重复运行，每次生成新的结果目录。

### A. 方块分拣 · SmolVLA

首次下载约 2.94 GB。任务为 “Sort the red and blue cubes into their matching bins.”

```bash
bash tools/so101.sh prepare smol
bash tools/so101.sh blocks both
```

看到 `Verified SO-101 SmolVLA` 表示模型准备完成。运行结果应为 `target 4/4, wrong 0`。把 `both` 换成 `red` 或 `blue` 可只分一种颜色。

### B. 水果入盘 · π0.5 V4

首次下载约 14.5 GB。任务为 “Pick up the apple and place it in the green tray.”

```bash
bash tools/so101.sh prepare pi05
bash tools/so101.sh fruit apple
```

看到 `Verified PI05 and tokenizer` 表示模型准备完成。成功时会显示 `target placed=True`。把 `apple` 换成 `banana` 可抓香蕉。默认尝试一次。

## 查看录像与报告

两条命令都在后台仿真，不弹窗口。跟随终端末尾的报告路径打开同目录的 `.mp4`。方块报告为 `eval_info.json`，水果报告为 `snack_report.json`。WSL 用户可执行 `explorer.exe outputs` 打开结果目录。

[底模下载失败怎么办](HANDOFF.md#下载排障) · [复测全部布局](RESULTS.md) · [准备接入真机](HARDWARE.md)
