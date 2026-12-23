# 仿真成绩与复测

[返回首页](../README.md) · [安装环境](QUICKSTART.md)

## 模型与脚本各做什么

**SmolVLA 方块分拣**　相机识别方块位置，程序用逆运动学生成候选轨迹。模型根据画面、关节状态和英文指令给轨迹打分，再由程序执行抓放。

**π0.5 水果 V4**　程序把任务拆成靠近、下探、对准、闭爪、抬起、转运、下放、松爪和撤离九个阶段。每阶段用新画面与关节状态预测目标，视觉校正层依据水果轮廓修正位置。

## 成功率怎么算

- **方块分拣**　每种布局分别测试只分红色、只分蓝色和两色都分。指定的方块必须全部进对盒子，不能多放其他颜色。[30 局报告](../outputs/so101-smolvla-eval/eval_info.json)中三条指令各 10/10，共正确放入 80 块。
- **水果入盘**　在训练时留出的六种布局上，苹果和香蕉分别从重置后的桌面开始。目标必须完整落在绿盘内并松爪放稳。两种水果首抓各 5/6，第二次尝试后各 6/6。历史配置最多允许三次，实际第二次就已全部成功。详见[逐局报告](../outputs/so101-pi05-snacks-v4/fresh/snack_report.json)和[按尝试次数统计](../outputs/so101-pi05-snacks-v4/comparison.json)。

## 复测命令

在项目根目录运行。以下两条分别对应首页的单局录像。

```bash
bash tools/so101.sh smol-sort --task both --seed 10000 --trials 1 --video
bash tools/so101.sh pi-fruit --task apple --seed 36202
```

准备好对应底模后，用以下命令复测完整历史组。一次测试多局会比单次演示慢。某局失败时程序仍会保存结果并可能返回退出码 1。

```bash
bash tools/so101.sh smol-sort --controller matching --seed 20000 --trials 10
bash tools/so101.sh pi-fruit --task both --seed 38000 --trials 6 --attempts 3 --no-video
```

## 八物品自主抓取

study-08 最终检查点在 32 局开发集中触碰目标 10 局，持续抓起和完整放稳均为 0 局。study-09 已完成 2,048 步，四个检查点共测 128 局。第 1,024 步在薯片袋开发集持续抓起 3/4，锁定后独立验收仅 2/20，完整放稳 0/20，未达 15/20 门槛。首段动作匹配率不能换算为抓取成功率。见[逐局汇总](study09-evidence.json)和[失败分析与配对复测](STUDY10.md)。
