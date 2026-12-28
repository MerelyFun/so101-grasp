"""Read-only readiness hints for the study-11 panel. No CUDA context or installation."""
import csv
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess


APT = ("在 Ubuntu 终端执行 sudo apt update && sudo apt install -y python3.12-venv "
       "libosmesa6 libgl1 libglfw3 libglib2.0-0t64 ffmpeg")
REQUIRED = ("tools/study11.sh", "tools/prepare_models.py", "tools/prepare_study11.py",
            "tools/pi05-tokenizer-config.json", "requirements-pi05.txt", "requirements-sim.txt",
            "assets/so101/study_11.py", "assets/so101/study_11_config.py",
            "assets/so101/study_11_progress.py", "assets/so101/study_11_data.py")


def _row(key, label, detail, status="ok", fix=""):
    return dict(key=key, label=label, detail=detail, status=status, fix=fix)


def _system():
    try:
        os_info = platform.freedesktop_os_release()
        name = (os_info["NAME"] + " " + os_info.get("VERSION_ID", "")).strip()
    except (OSError, AttributeError, KeyError):
        name = platform.system()
    release = platform.release().lower()
    if "microsoft" in release:
        name = ("WSL2" if "wsl2" in release or "standard" in release else "WSL") + " · " + name
    try:
        kb = next(row.split()[1] for row in Path("/proc/meminfo").read_text().splitlines()
                  if row.startswith("MemTotal:"))
        ram = round(int(kb)/2**20, 1)
    except (OSError, ValueError, StopIteration, IndexError):
        ram = None
    return name, ram


def _number(value):
    try:
        return round(float(value))
    except (OverflowError, ValueError):
        return None


def _gpu():
    # Some WSL drivers omit temperature or utilization. The launcher only needs memory.
    for extra in (",utilization.gpu,temperature.gpu", ""):
        cmd = ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.free,memory.total"+extra,
               "--format=csv,noheader,nounits"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                                    timeout=3, check=True)
            fields = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            name, free, total, util, temp = (fields + ["", ""])[:5]
            free, total = _number(free), _number(total)
            if free is not None and total and 0 <= free <= total:
                return name, free, total, _number(util), _number(temp)
        except (OSError, subprocess.TimeoutExpired):
            break
        except (subprocess.CalledProcessError, ValueError, csv.Error, StopIteration):
            continue
    return "", None, None, None, None


def _present(path):
    try:
        info = path.stat()
        return stat.S_ISREG(info.st_mode) and info.st_size > 0
    except OSError:
        return False


def _package():
    missing = [name for name in REQUIRED if not _present(Path(name))]
    if not (_present(Path("models/pi05_base/tokenizer/tokenizer.json"))
            or _present(Path("tools/tokenizer-template.json"))):
        missing.append("tools/tokenizer-template.json")
    if missing:
        return _row("package", "项目文件", "缺少 " + missing[0], "error", "请重新完整解压第 11 轮训练包。")
    return _row("package", "项目文件", "训练入口和依赖清单齐全")


def _managed_ready():
    # Mirror study11.sh's per-directory environment key without executing the launcher.
    try:
        lines = Path("tools/study11.sh").read_text(encoding="utf-8").splitlines()
        versions = next(line for line in lines if line.startswith("torch_versions=("))
        index = next(line for line in lines if line.startswith("torch_index="))
        parts = [str(Path.cwd()), *versions.split("(", 1)[1].rstrip(")").split(), index.partition("=")[2]]
        for path in sorted(Path(".").glob("requirements-*.txt")):
            parts.append(sha256(path.read_bytes()).hexdigest()+"  "+path.name)
        key = sha256(("\n".join(parts)+"\n").encode()).hexdigest()[:16]
        directory = Path.home()/".local/share/so101-pi05"/("study11-"+key)
        return (directory/".ready").is_file() and os.access(directory/"bin/python", os.X_OK)
    except (OSError, ValueError, StopIteration):
        return False


def _runtime():
    specified = os.environ.get("SO101_VENV")
    python = Path(specified or ".venv")/"bin/python"
    managed = not (python.is_file() and os.access(python, os.X_OK))
    if specified and managed:
        env = _row("python", "Python 环境", "找不到指定的解释器", "error",
                   "请检查 SO101_VENV 指向的环境是否有可执行的 bin/python。")
    elif managed and not _managed_ready():
        env = _row("python", "Python 环境", "首次运行将联网安装", "warn",
                   "GPU 自检或训练会自动安装 PyTorch 和 LeRobot，请保持联网。")
    else:
        env = _row("python", "Python 环境", "已找到训练解释器")
    # Match system_packages in study11.sh. Never import model code or PyTorch here.
    code = "import ctypes\n"
    if managed and not specified:
        code += "import ensurepip, venv\n"
    code += 'for lib in ("libOSMesa.so.8", "libGL.so.1", "libglib-2.0.so.0"): ctypes.CDLL(lib)'
    try:
        ready = (shutil.which("ffmpeg") and subprocess.run(
            ["python3.12", "-I", "-B", "-c", code], capture_output=True, timeout=3).returncode == 0)
    except (OSError, subprocess.TimeoutExpired):
        ready = False
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        system = _row("system", "系统环境", "正在使用 root 账户", "error", "请使用 Ubuntu 普通用户启动面板。")
    elif not ready:
        system = _row("system", "系统环境", "缺少 Python 3.12、仿真库或 FFmpeg", "error", APT)
    else:
        system = _row("system", "系统环境", "Python 3.12 · OSMesa · FFmpeg")
    return system, env


def _data():
    label = "示范与对照权重"
    try:
        if __package__:
            from . import prepare_study11 as data
        else:
            import prepare_study11 as data
        index = Path(data.INDEX)
        # Verify only the small index. GPU self-test and training verify all payloads.
        files = data.expected_files(index.read_bytes()) if index.is_file() else data.FIXED
        missing = [name for name in files if not _present(Path(name))]
    except ImportError:
        return _row("data", label, "缺少数据准备脚本", "error", "请完整解压训练包。")
    except (OSError, ValueError, KeyError):
        return _row("data", label, "数据索引不符或无法读取", "error", "请在新目录中解压原始第 11 轮数据包。")
    if not missing or (missing == [data.REFERENCE] and _present(Path(data.LOCAL_REFERENCE))):
        return _row("data", label, f"{data.NUM_DEMOS} 条示范 · 08 / 09 权重已找到")
    if _present(Path(data.ARCHIVE)):
        return _row("data", label, "检测到数据压缩包", "warn", "GPU 自检或训练会自动校验并导入数据。")
    return _row("data", label, "缺少 " + missing[0], "warn",
                f"GPU 自检或训练会自动下载。也可从 GitHub v1.3.0 下载 {data.ARCHIVE} 放到项目根目录。")


def _model():
    base = Path("models/pi05_base")
    files = ("config.json", "model.safetensors", "tokenizer/tokenizer.json",
             "tokenizer/tokenizer.model", "tokenizer/tokenizer_config.json")
    if all(_present(base/name) for name in files):
        return _row("model", "π0.5 底模", "已找到底模与分词器")
    return _row("model", "π0.5 底模", "首次运行将补齐文件", "warn",
                "请保持联网。底模约 14.5 GB，GPU 自检或训练时自动准备。")


def _disk():
    try:
        free = round(shutil.disk_usage(".").free/2**30, 1)
    except OSError:
        return None, _row("disk", "项目磁盘", "无法获取剩余空间", "warn", "请核对项目所在磁盘的剩余空间。")
    for folder in (Path("models"), Path("outputs")):
        target = folder if folder.exists() else folder.parent
        if not target.is_dir() or not os.access(target, os.W_OK | os.X_OK):
            return free, _row("disk", "项目磁盘", f"无法写入 {folder}", "error", "请确认普通用户有权写入项目目录。")
    detail = f"可用 {free:g} GiB"
    if free < 50:
        return free, _row("disk", "项目磁盘", detail, "warn", "首次安装建议预留 50 GB，另需空间保存断点和录像。")
    return free, _row("disk", "项目磁盘", detail)


def inspect_environment():
    """Run in the project root. No model loading, directory creation or package changes."""
    system, ram = _system()
    gpu, free, total, util, temp = _gpu()
    if gpu:
        device = _row("gpu", "NVIDIA 驱动", "可读取显卡与显存")
    else:
        fix = ("请更新 Windows NVIDIA 驱动，并在 Ubuntu 运行 nvidia-smi。" if "WSL" in system
               else "请检查 Linux NVIDIA 驱动，并运行 nvidia-smi。")
        device = _row("gpu", "NVIDIA 驱动", "无法读取显卡或显存", "error", fix)
    space, disk = _disk()
    return dict(gpu=gpu, free_mib=free, total_mib=total, util_pct=util, temp_c=temp,
                ram_gib=ram, disk_gib=space, system=system,
                checks=[device, *_runtime(), _package(), _data(), _model(), disk])
