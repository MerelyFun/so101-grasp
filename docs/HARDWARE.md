# SO-101 真机接入准备

[返回首页](../README.md) · [先验证仿真](QUICKSTART.md)

现有程序仅控制 MuJoCo。**不要把仿真关节弧度、夹爪数值或保存的动作序列直接发给真机。**

在 Ubuntu 运行 `bash tools/so101.sh devices`。它只列出串口和相机候选节点，不打开设备，也不验证连接。显示 none 时检查 USB 是否已映射到当前 Linux 环境。WSL 用户参阅[微软 USB 连接说明](https://learn.microsoft.com/windows/wsl/connect-usb)。需要官方工具时，在激活的虚拟环境中运行 `python -m pip install 'lerobot[feetech,core_scripts]==0.7.0'`。

## 哪些接口需要适配

| 模型 | 可复用的推理部分 | 需要替换或重新验证的部分 |
|---|---|---|
| SmolVLA | `smolvla_eval.py` 的 load_policy、choose_ranked。128×128 俯视 RGB、状态和指令用于候选轨迹打分 | 256×256 定位画面、相机到桌面坐标、盒位、逆运动学、七组路点执行 |
| π0.5 V4 | `pi05_snacks_eval.py` 的 make_snack_predictor 和 VisualActionAdapter.wrap。九阶段分别输入 224×224 俯视 RGB 和状态 | 首帧水果轮廓、相机标定、校正层适用范围、env.step 和依赖仿真真值的评分 |

两套演示的输入键为 `observation.images.camera1` 和 `observation.state`。仿真状态按 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper 排列。建议先用实拍图和标定后的关节读数离线推理，仅保存预测，检查实际设备和仿真各轴的映射。

## 接入前检查

1. 按 [SO-101 官方指南](https://huggingface.co/docs/lerobot/en/so101) 确认手臂版本、供电、舵机和串口。用 `lerobot-find-port` 识别设备。保留已有校准，按设备需要完成标定，先验证读取关节和夹爪状态。
2. 依据实际相机校对视角和左右方向。逐轴核对关节顺序、角度单位、零位、软限位和夹爪开合方向。准备可立即断电的方式，在净空区域低速、小范围验证。
3. 有主臂时按 [LeRobot 遥操作与采集指南](https://huggingface.co/docs/lerobot/en/il_robots) 先录制并复查真实示范。只有从臂时，先确定可用的遥操作方式。真机数据需重新计算归一化统计，仿真数据与真机结果分开保存。
4. 建议先验证单件纸盒的抓起，逐步加入摆位变化和干扰物。先离线比对模型指令与真机示范，完成限位、速度、通信超时和急停检查后再做受监督测试。
