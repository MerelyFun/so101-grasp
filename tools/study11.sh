#!/usr/bin/env bash
# Windows and Ubuntu share this launcher. CPU checks and status are offline.
set -euo pipefail
fail() { printf '无法继续。%s\n' "$*" >&2; exit 2; }
(( $# <= 1 )) || fail '请选择 check、status、pause、probe 或 train。'
case "${1:-prompt}" in
    check|status|pause|train|prompt|probe) mode=${1:-prompt} ;;
    run) mode=train ;;
    *) fail '请选择 check、status、pause、probe 或 train。' ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || fail '无法进入项目目录。'
entry=assets/so101/study_11.py
monitor=assets/so101/study_11_progress.py
config=assets/so101/study_11_config.py
[[ -s $entry && -s $monitor && -s $config ]] || fail "缺少训练或进度模块，请先完整解压训练包。"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH

settings=$(python3 -B "$config") || fail '请核对训练配置和 Python 环境。'
read -r min_gib suffix <<< "$settings"
model="models/study-dual-11$suffix"
output="outputs/study-11$suffix"
log="$output.log"
if [[ $mode == @(train|prompt) && -s $model/finished.json && -s $output/done.json ]]; then
    echo '训练和仿真评测已结束，正在读取结果。'
    mode=status
fi
if [[ $mode == status || $mode == pause ]]; then
    export CUDA_VISIBLE_DEVICES=''
    exec python3 -B "$entry" "$mode"
fi
for file in requirements-pi05.txt requirements-sim.txt tools/prepare_models.py tools/prepare_study11.py tools/pi05-tokenizer-config.json; do
    [[ -s "$file" ]] || fail "缺少 $file，请先完整解压训练包。"
done
[[ -s models/pi05_base/tokenizer/tokenizer.json || -s tools/tokenizer-template.json ]] ||
    fail '缺少分词器模板，请先完整解压训练包。'

# Reuse preconfigured developer environments without modifying them. New installs live
# in the Linux user's home, separately for each project directory and dependency set.
torch_versions=(torch==2.15.0 torchvision==0.29.1)
torch_index=https://download.pytorch.org/whl/cu132
managed=0
if [[ -n ${SO101_VENV:-} ]]; then
    venv="$SO101_VENV"
    [[ -x $venv/bin/python ]] || fail '指定的 Python 环境不可用。'
    if [[ -n ${SO101_PYTHONPATH:-} ]]; then export PYTHONPATH="$SO101_PYTHONPATH"; fi
elif [[ -x .venv/bin/python ]]; then
    venv="$PWD/.venv"
else
    managed=1
    key=$({ printf '%s\n' "$PWD" "${torch_versions[@]}" "$torch_index"; sha256sum requirements-*.txt; } | sha256sum)
    venv="$HOME/.local/share/so101-pi05/study11-${key:0:16}"
fi
python="$venv/bin/python"
export PATH="$venv/bin:$PATH"
if [[ $mode == check ]]; then
    export CUDA_VISIBLE_DEVICES=''
    [[ -x $python && ( $managed == 0 || -f $venv/.ready ) ]] ||
        fail '尚未准备训练环境。只读检查不会联网或安装。双击一键训练.cmd 并按 Y 可自动准备后训练。'
    python3.12 -B tools/prepare_study11.py --check
    exec "$python" -B "$entry" check
fi

if [[ $mode == prompt ]]; then
    cat <<HELP

   π0.5  八物品自主抓取训练  |  第 11 轮

只在电脑上仿真，不连接机械臂。请预留 50 GB 空间。
首次运行会按需下载依赖、训练数据和约 14.5 GB 底模。
程序根据空闲显存试跑第一批，确认梯度和动作有效后开始训练。
训练共 2048 步。新旧模型各评测 32 局，窗口会显示结果和报告位置。
在训练面板选择相同配置即可查看进度或申请暂停。请等“已暂停”再关机。
默认配置也可双击「训练进度.html」或「暂停训练.cmd」。
Ubuntu 可在相同配置下运行 bash tools/study11.sh pause。运行期间请避免休眠。

训练日志   $log
保存断点   $model/expert-resume.pt

再次双击并确认后，会从最近一次完整断点继续。
如果训练已经完成，只会补做未完成的仿真评测。
HELP
    printf '按 Y 开始或继续，按 N 退出。 '
    read -r -n 1 answer || answer=''
    echo
    if [[ $answer != [Yy] ]]; then
        echo '已取消。'
        exit 0
    fi
fi

system_packages() {
    local packages=(python3.12-venv libosmesa6 libgl1 libglfw3 libglib2.0-0t64 ffmpeg)
    local install=''
    if ! command -v ffmpeg >/dev/null || ! python3.12 -B -c '
import ctypes, sys
if sys.argv[1] == "1":
    import ensurepip, venv
for name in ("libOSMesa.so.8", "libGL.so.1", "libglib-2.0.so.0"):
    ctypes.CDLL(name)
' "$managed" 2>/dev/null; then
        if [[ -t 0 ]] && command -v sudo >/dev/null; then
            echo "Ubuntu 缺少仿真组件。需要更新软件列表并安装 ${packages[*]}。"
            printf '按 Y 自动安装，其他键退出。可能需要在本窗口输入 Ubuntu 密码，输入时不显示字符。 '
            read -r -n 1 install || install=''
            echo
            [[ $install == [Yy] ]] || { echo '已取消安装，未开始训练。'; exit 0; }
            sudo apt-get update && sudo apt-get install -y "${packages[@]}" ||
                fail '系统组件安装失败，请查看上方提示。完成安装后可以再次双击。'
        else
            fail "请在 Ubuntu 终端运行以下一行，完成后重新打开训练。"$'\n'"sudo apt update && sudo apt install -y ${packages[*]}"
        fi
    fi
}

prepare_python() {
    if [[ $managed == 1 && ( ! -x $python || ! -f $venv/.ready ) ]]; then
        echo '正在 Linux 用户目录创建独立训练环境，首次安装需要联网。'
        python3.12 -m venv "$venv" || fail '虚拟环境创建失败。请检查 Ubuntu 用户目录可用空间和写入权限。'
        export PIP_REQUIRE_VIRTUALENV=1 PIP_NO_INPUT=1
        "$python" -m pip install --upgrade pip &&
        "$python" -m pip install "${torch_versions[@]}" --index-url "$torch_index" &&
        "$python" -m pip install -r requirements-pi05.txt &&
        "$python" -m pip check ||
            fail '安装依赖失败。请检查 Ubuntu 的网络和磁盘空间，再次打开训练即可重试。'
        touch "$venv/.ready"
    fi
    "$python" -B -c 'import torch
x = torch.ones(32,32,device="cuda",dtype=torch.bfloat16)
if not torch.cuda.is_bf16_supported() or (x@x)[0,0].item()!=32: raise RuntimeError("BF16 unavailable")
print("GPU",torch.cuda.get_device_name(0),torch.cuda.get_device_capability(), "PyTorch",torch.__version__)' ||
        fail '无法使用 CUDA。请检查 NVIDIA 驱动是否支持 CUDA 13.2，以及 WSL 是否能使用显卡。'
}

check_gpu() {
    local gpu free total
    gpu=$(nvidia-smi -i 0 --query-gpu=memory.free,memory.total --format=csv,noheader,nounits) ||
        fail 'WSL 无法读取 NVIDIA 显卡，请检查 Windows 显卡驱动和 WSL。'
    IFS=, read -r free total <<< "${gpu//[[:space:]]/}"
    [[ $free =~ ^[0-9]+$ && $total =~ ^[0-9]+$ ]] || fail '无法读取空闲显存。'
    echo "显存空闲 $free MiB，共 $total MiB。"
    (( free >= min_gib * 1024 )) || fail "可用显存不足 $min_gib GiB，请释放显存再重新打开训练。"
}

show_stage() {
    if [[ $mode == train ]]; then
        python3 -B "$monitor" stage "$1" || {
            local rc=$?
            if [[ $rc == 75 ]]; then exit 0; fi
            exit "$rc"
        }
    fi
}

# Both legacy launchers may use this GPU. Never truncate or remove their locks.
(( EUID != 0 )) || fail '请先在 Ubuntu 24.04 中配置普通用户，然后重新打开训练。'
mkdir -p models outputs
[[ -w models && -w outputs ]] || fail '请确认项目中的 models 和 outputs 目录存在且可写。'
exec 8>>outputs/study-05.lock
flock -n 8 || fail '另一个训练或评测窗口正在运行，请等它结束。'
exec 9>>models/.study.lock
flock -n 9 || fail '另一个训练或评测窗口正在运行，请等它结束。'
trap 'echo "已中止。保留最近的完整断点，下次双击并确认后可继续。"; exit 130' INT
{
    printf '\n%s  第 11 轮  正在检查本机环境。\n' "$(date -Is)"
    if pgrep -f '^([^ ]*/)?python[0-9.]* .*([/]?study_[0-9]+\.py (train|start|resume|compare|eval|probe)|study_certify_05\.py|lerobot\.scripts\.lerobot_train)' >/dev/null; then
        fail '检测到其他训练或评测进程，请等它结束后再试。'
    fi
    if [[ $mode == prompt ]]; then mode=train; fi
    if [[ $mode == train ]]; then
        export SO101_OWNER=$BASHPID
        python3 -B "$monitor" begin
        trap 'python3 -B "$monitor" exit || true' EXIT
        if [[ -n $suffix ]]; then
            echo "自定义实验 $output。请在训练面板使用相同配置查看进度和申请暂停。"
        else
            echo '可随时双击「训练进度.html」查看进度。暂停请双击「暂停训练.cmd」。'
        fi
    fi
    check_gpu
    system_packages
    show_stage '正在准备并校验 110 条示范和配对权重'
    python3.12 -B tools/prepare_study11.py || fail '训练数据准备未完成。请检查上方提示。'
    show_stage '正在准备 Python 依赖并检查 GPU 计算'
    prepare_python
    show_stage '正在下载或校验官方底模和分词器，首次需要约 14.5 GB'
    echo '正在检查底模和分词器，缺失文件将自动下载。即使不下载，校验大文件也要几分钟。'
    env -u HF_HUB_OFFLINE "$python" -B tools/prepare_models.py pi05 ||
        fail '底模或分词器准备失败。请检查网络、可用空间和上方校验信息，保留已有文件后重试。'
    check_gpu
    echo "正在核对示范、训练配置和断点。完整日志保存在 $log。"
    "$python" -B "$entry" "$mode" || {
        rc=$?
        echo "训练或评测未完成。请保留断点并查看 $log 中的错误信息。"
        exit "$rc"
    }
} 2>&1 | tee -i -a "$log"
