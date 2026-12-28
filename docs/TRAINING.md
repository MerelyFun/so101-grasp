# 八物品联合训练

[返回首页](../README.md) · [安装环境](QUICKSTART.md)

**模型与方案**　面板顶部可切换 π0.5 和 [VLA-JEPA 动作专家](JEPA.md)。两者分别管理数据、实验和断点。硬件档位与超参数方案独立，首次训练选「默认 · 推荐」。需要对照时可改选「保守微调」或「提高学习率」。鼠标悬停可看解释，点参数旁的说明图标也可查看。JEPA 需要双模型训练包，训练后提供拟合诊断。下文的配方和仿真评测专用于 π0.5。

**第 11 轮从已有权重直接开始。** Windows 双击「训练面板.cmd」，Ubuntu 在项目目录运行 `bash tools/panel.sh`。可检查训练条件，设置显存档位、两项学习率、权重衰减、梯度裁剪和断点间隔。先看[面板与参数](STUDY11.md#训练面板)。改动优化器超参数会分开保存实验，自定义实验请在面板里暂停或继续。

默认实验也可双击「一键训练.cmd」并按 Y，Ubuntu 运行 `bash tools/study11.sh`。启动、恢复和同机对照共用这个入口。复现公开版 v1.2.0 可使用[第 10 轮命令](STUDY10.md)。历史包里的第 640 步断点仅用于重现旧实验。

本轮可打开「训练进度.html」查看损失、训练时间估算和可恢复的步数。双击「暂停训练.cmd」或在另一个终端执行 `bash tools/study11.sh pause`，等待训练窗口显示“已暂停”。正常暂停会在当前更新或评测组结束后生效。意外中断按完整断点和已保存的报告恢复。详见[查看进度与续训](STUDY11.md#查看进度与续训)。

目标是让同一个 π0.5 根据一条英文指令，在零食桌上自主抓取一件物品并放进绿盘。这里没有 SmolVLA 的候选轨迹，也没有水果 V4 的分阶段视觉纠偏。只用 MuJoCo，训练时不需要连接机械臂。

| 进度 | 结果 |
|---|---|
| study-08，2,048 步 | 最后检查点开发集 32 局，碰到指定物 10 局，持续抓起 0 局，放稳 0 局 |
| study-09，从上轮最后权重继续 | 已完成 2,048 步。第 1,024 步薯片袋独立验收抓起 2/20，完整放稳 0/20。[逐局记录](study09-evidence.json) |
| study-10，新实验 | 沿用 09 的父权重和预算，提高闭爪前后窗口的出现频率。训练成绩待测 |
| study-11，配对实验 | 110 条仿真记录、2,090 个完整窗口。增加接近纠偏和松爪后撤离。与第 09 轮末步各测 32 局。模型成绩待测 |
| 下一项验收 | 先找一个能稳定抓起的物品，再锁定物品和权重，用未参与调参的 20 个独立回合测，至少 15/20 才超过 70%。另报完整入盘 |

## 从历史 study-09 第 640 步恢复

1. 按[快速上手](QUICKSTART.md)完成第 1–3 步，在新目录解压项目、安装 GPU 环境。不要覆盖旧实验。只训练无需下载 SmolVLA。
2. 从 [v1.2.0 发布页](https://github.com/MerelyFun/so101-grasp/releases/tag/v1.2.0)下载 **SO101-training.zip**（约 142 MB）放到项目根目录，与 README.md 并列。保持压缩状态。解压约 582 MB，另留训练输出和视频空间。
3. 用 Ubuntu 终端在项目根目录逐行运行。已准备过 π0.5 的可跳过第一条。

```bash
bash tools/so101.sh prepare pi05
bash tools/train.sh import SO101-training.zip 09
bash tools/train.sh check 09
bash tools/train.sh restore 09
```

导入只做一次。脚本核对 ZIP 的 SHA-256，遇到已有实验目录会拒绝覆盖。`check` 复算演示哈希、窗口、归一化统计和采样顺序，核对父权重及断点，首次应看到 `Verified resume step 640`。`restore` 再把模型、优化器、学习率调度器和随机状态装入 GPU 进程，预期 `CUDA restore OK: step 640, 104 tensors, no updates`。这几步都不会训练。换卡后不保证逐步浮点结果相同。

**下面第一条会更新参数。** 第 1 步以及每 32 步保存一次完整断点。中断后再次运行同一条 resume，从最近完整断点恢复。训练结束后再运行第二条，评测不会自动开始。

```bash
bash tools/train.sh resume 09
bash tools/train.sh eval 09 2048
```

另开终端在项目根目录用 `tail -f models/study-dual-09/training.jsonl` 查看进度。训练日志、配方、`expert-resume.pt` 和各步推理权重都在该目录。单个 safetensors 文件不含优化器。不要重复导入 ZIP 覆盖新进度。想先测现成权重可运行 `bash tools/train.sh eval 09 512`，也可评测 256 步。640 是恢复点，没有对应的独立评测权重。

## 从官方底模重新微调

在另一份干净的项目目录中准备 π0.5 和同一个训练 ZIP。选 08 只导入数据与基准配置，跳过 09 续训状态和父权重。不要在已经导入 09 的目录启动 08。

```bash
bash tools/train.sh import SO101-training.zip 08
bash tools/train.sh check 08
bash tools/train.sh start 08
bash tools/train.sh eval 08 2048
```

中断后用 `bash tools/train.sh resume 08`。08 使用种子 50001。09 原本从 08 的 2048 步权重重新初始化优化器，采用种子 50002。此处的 resume 09 会保留 09 已训练的优化器状态。

## 数据怎么读

训练脚本直接读下表索引指向的 NPZ，无需手工转换或重新采集。保留相对路径，索引内存在被过滤的记录，交付的是训练实际使用的 47 条。

| 目录 | 实际使用 |
|---|---|
| `outputs/native-replay-01/` | 成功且排除碗中薯片的 10 条 |
| `outputs/native-bowl-03/` | 1 条碗中单片示范，评测时碗里有六片 |
| `outputs/study-fruits-05/` | 18 个布局各有一对苹果和香蕉示范，共 36 条 |
| `outputs/study-relative-fruits-05/report.json` | 从 1,222 个完整窗口计算的归一化统计 |
| `models/study-expert-01/recipe.json` | 原始数据配方，仅用于核验，没有旧专家权重 |

共 1,786 个观测起点。苹果和香蕉各 20 条，面包 2 条，饼干盒、果冻袋、薯片袋、桌上薯片、碗中薯片各 1 条。每条保存两路 224×224 RGB、六维关节状态、20 Hz 动作与英文 task。每四个动作采一个观测。可在已激活环境中查看实际数据。

```bash
python - <<'PY'
import json, numpy as np
rows = json.load(open("outputs/study-fruits-05/index.json"))["episodes"]
with np.load(rows[0]["file"]) as demo:
    print(demo["task"])
    print({k:demo[k].shape for k in demo.files})
PY
```

现有配方固定数据哈希、数量、统计和采样顺序。新增数据需要另建配方、重算统计、重新划分评测组和新建模型目录。不要把真机示范直接塞进当前索引或沿用旧优化器。

## 脚本如何工作

- [study_08.py](../assets/so101/study_08.py) 组织训练和比较。[official_run.py](../assets/so101/official_run.py) 读示范并切窗口，每批八任务各一个样本，分两次、每次四个样本计算梯度。
- [official_study.py](../assets/so101/official_study.py) 调用 LeRobot 的 [π0.5](https://huggingface.co/docs/lerobot/en/pi05) 前向损失。项目自己实现数据适配、采样与评测。冻结视觉塔，在语言层、动作专家和投影层训练 LoRA，秩 16，alpha 32，约 180 万个可训练参数。五轴用相对位移，夹爪用绝对开度。
- [official_eval.py](../assets/so101/official_eval.py) 每次读取新图和关节状态，10 步去噪预测 50 步动作，执行前 10 步再观察。每局 250 步共 25 次决策，按固定预算结束。每条英文指令从重置后的场景开始。
- [study_rank_05.py](../assets/so101/study_rank_05.py) 按八物品 × 原位或换位 × 两个噪声种子评测 32 局。查看终端最后给出的 `development.json`。按物品看 `strict_grasp`（双指持续抬升至少 0.15 秒且无误抬、破损或仿真警告）、`strict_placement`（另需完整放稳）、`wrong_contact`（误碰）。每物只有四局，不能替代 20 局独立验收。当前脚本只自动跑开发集。
- 训练中的 `screen.json` 只比较七条指令在十种噪声下的首段动作是否更接近对应示范。09 在 256、512、1,024、2,048 步分别为 22/70、19/70、49/70、63/70。该数值不能当作抓取成功率。
