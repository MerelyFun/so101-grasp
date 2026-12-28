"""VLA-JEPA readiness and locked launcher. Never import torch in the dashboard."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from .jepa_config import FILES, MIN_GIB, from_env
    from .panel_environment import _gpu, _present, _row
else:
    from jepa_config import FILES, MIN_GIB, from_env
    from panel_environment import _gpu, _present, _row


REQUIREMENTS = Path("tools/jepa-requirements.txt")
TRAINER = Path("tools/jepa_train.py")
SCRIPTS = (TRAINER, REQUIREMENTS, Path("tools/jepa.sh"), Path("tools/jepa_config.py"),
           Path("tools/jepa_environment.py"), Path("tools/panel_environment.py"))
TORCH = ("torch==2.15.0", "torchvision==0.29.1")
INDEX = "https://download.pytorch.org/whl/cu132"
KIT = "公开版可查看 JEPA 成果。训练需在新目录完整解压本地双模型一体包，保留原有实验。"
VENV = "请在 Ubuntu 终端执行 sudo apt update && sudo apt install -y python3.12-venv"
LOCKS = (Path("outputs/study-05.lock"), Path("models/.study.lock"))
DISK_MIN = 6
DISK_FIX = f"请为动作专家、完整断点和临时文件预留至少 {DISK_MIN} GiB 可用空间。"


@dataclass(frozen=True)
class Runtime:
    folder: Path
    extra: str = ""
    install: bool = False

    @property
    def python(self):
        return self.folder/"bin/python"


def _executable(path):
    return path.is_file() and os.access(path, os.X_OK)


def _runtime():
    """Only reuse a complete environment. Never pip-install into an existing user venv."""
    specified = os.environ.get("SO101_VENV")
    home = Path.home()
    candidates = [Path(specified)] if specified else [Path(".venv"), home/"LeRobotProj/.venv"]
    for folder in candidates:
        if not _executable(folder/"bin/python"):
            if specified:
                raise ValueError("SO101_VENV 指向的 Python 解释器不可用。")
            continue
        extra = [Path(x) for x in os.environ.get("SO101_PYTHONPATH", "").split(os.pathsep) if x]
        sites = extra + list((folder/"lib").glob("python*/site-packages"))
        legacy = home/".cache/lerobot-so101-vla-jepa/deps"
        if not any((p/"diffusers").is_dir() for p in sites) and (legacy/"diffusers").is_dir():
            extra.append(legacy)
            sites.append(legacy)
        modules = ("torch", "lerobot/policies/vla_jepa", "diffusers", "transformers", "safetensors")
        if all(any((p/m).is_dir() for p in sites) for m in modules):
            return Runtime(folder.absolute(), os.pathsep.join(map(str, extra)))
    key = sha256(("\n".join([str(Path.cwd()), *TORCH, INDEX])+"\n").encode()+REQUIREMENTS.read_bytes())
    folder = home/".local/share/so101-jepa"/key.hexdigest()[:16]
    ready = _executable(folder/"bin/python") and (folder/".ready").is_file()
    return Runtime(folder, install=not ready)


def _python_checks():
    system = _row("system", "系统环境", "使用预先计算的特征，无需仿真组件")
    if os.geteuid() == 0:
        system = _row("system", "系统环境", "正在使用 root 账户", "error", "请改用 Ubuntu 普通用户。")
    try:
        runtime = _runtime()
    except (ValueError, OSError) as exc:
        return system, _row("python", "Python 环境", str(exc), "error",
                            "请检查 SO101_VENV 和双模型一体包中的依赖清单。")
    if not runtime.install:
        return system, _row("python", "Python 环境", "已找到 LeRobot 和 Diffusers")
    try:
        subprocess.run(["python3.12", "-I", "-B", "-c", "import venv, ensurepip"],
                       capture_output=True, check=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        system = _row("system", "系统环境", "缺少 Python 3.12 虚拟环境组件", "error", VENV)
    return system, _row("python", "Python 环境", "尚未准备 JEPA 依赖", "warn",
                        "GPU 首批自检或训练会联网创建独立环境。CPU 数据检查只使用已装好的依赖。")


def _inputs():
    missing = next((p for p in SCRIPTS if not _present(p)), None)
    if missing:
        yield _row("package", "项目文件", f"缺少 {missing}", "error", KIT)
    else:
        yield _row("package", "项目文件", "训练入口和依赖清单齐全")
    for folder, key, label, detail in (
        ("outputs", "data", "冻结特征与索引", "47 条示范 · 939 个窗口"),
        ("models", "model", "动作专家", "已找到模型配置与 IK 第 2 轮起始权重"),
    ):
        for path, digest in FILES.items():
            if path.parts[0] != folder:
                continue
            if not _present(path):
                yield _row(key, label, f"缺少 {path}", "error", KIT)
                break
            # Only hash small JSON metadata while polling. The worker verifies all five files.
            if path.suffix == ".json":
                try:
                    if sha256(path.read_bytes()).hexdigest() == digest:
                        continue
                except OSError:
                    pass
                yield _row(key, label, f"校验未通过 {path}", "error", KIT)
                break
        else:
            yield _row(key, label, detail)


def inspect_jepa(env):
    """Replace model-specific checks without mutating the shared hardware snapshot."""
    checks = [c for c in env["checks"] if c["key"] == "gpu"]
    checks.extend(_python_checks())
    checks.extend(_inputs())
    for disk in env["checks"]:
        if disk["key"] != "disk":
            continue
        free = env.get("disk_gib")
        if disk["status"] != "error" and free is not None:
            disk = _row("disk", "项目磁盘", disk["detail"])
            if free < DISK_MIN:
                disk.update(status="error", detail=f"可用 {free:g} GiB，训练至少需要 {DISK_MIN} GiB",
                            fix=DISK_FIX)
        checks.append(disk)
    return dict(env, checks=checks)


@contextmanager
def _locked(readonly):
    """Keep the same lock order as study11.sh and pass ownership through exec."""
    import fcntl
    with ExitStack() as stack:
        for path in LOCKS:
            try:
                lock = stack.enter_context(path.open("rb" if readonly else "ab"))
            except FileNotFoundError:
                if readonly:
                    continue
                raise
            try:
                fcntl.flock(lock, (fcntl.LOCK_SH if readonly else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("已有训练或评测占用项目锁，请等待任务结束。") from None
            os.set_inheritable(lock.fileno(), True)
        yield


def _prepare(runtime):
    print("正在 Linux 用户目录创建独立 JEPA 环境，首次安装需要联网。", flush=True)
    try:
        subprocess.run(["python3.12", "-m", "venv", runtime.folder], check=True)
    except (OSError, subprocess.SubprocessError):
        raise ValueError(f"创建虚拟环境失败，请检查磁盘空间。{VENV}") from None
    pip = [runtime.python, "-m", "pip", "--require-virtualenv", "--no-input"]
    try:
        subprocess.run([*pip, "install", *TORCH, "--index-url", INDEX], check=True)
        subprocess.run([*pip, "install", "-r", REQUIREMENTS], check=True)
        subprocess.run([*pip, "check"], check=True)
    except subprocess.CalledProcessError:
        raise ValueError("JEPA 依赖安装失败，请检查网络和用户目录空间，修复后可重试。") from None
    (runtime.folder/".ready").touch()


def _gpu_check(minimum):
    # Some older experiments predate the common project locks.
    pattern = (r"^([^ ]*/)?python[0-9.]* .*(study_[0-9]+\.py (train|start|resume|compare|eval|probe)"
               r"|study_certify_05\.py|lerobot\.scripts\.lerobot_train"
               r"|vla_jepa_so101/(ik_train|ik_refine|ik_eval|snack_train|snack_eval|snack_cache)\.py)")
    if subprocess.run(["pgrep", "-f", pattern], stdout=subprocess.DEVNULL).returncode == 0:
        raise ValueError("检测到其他训练或评测进程，请等待任务结束。")
    free = _gpu()[1]
    if free is None:
        raise ValueError("无法读取 NVIDIA 显存，请检查驱动和 nvidia-smi。")
    if free < minimum*1024:
        raise ValueError(f"此 JEPA 档位至少需要 {minimum} GiB 空闲显存，请关闭其他占显存的程序。")


def _disk_check():
    # Keep the previous complete checkpoint until its replacement is fully written.
    if shutil.disk_usage("models").free < DISK_MIN*2**30:
        raise ValueError("模型目录磁盘空间不足。" + DISK_FIX)


def launch(mode):
    if mode not in ("check", "probe", "train"):
        raise ValueError("请选择 check、probe 或 train。")
    if os.geteuid() == 0:
        raise ValueError("请在 Ubuntu 中使用普通用户。")
    minimum = MIN_GIB[from_env()["profile"]]
    for row in _inputs():
        if row["status"] == "error":
            raise ValueError(row["detail"] + "。" + row["fix"])
    runtime = _runtime()
    with _locked(mode == "check"):
        if mode == "check":
            if runtime.install:
                raise ValueError("缺少 JEPA 依赖，CPU 数据检查不会安装。请先运行 GPU 首批自检。")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        else:
            if mode == "train":
                _disk_check()
            _gpu_check(minimum)
            if runtime.install:
                _prepare(runtime)
                if mode == "train":
                    _disk_check()
                _gpu_check(minimum)
        os.environ["PATH"] = str(runtime.python.parent) + os.pathsep + os.environ["PATH"]
        if runtime.extra:
            os.environ["PYTHONPATH"] = runtime.extra
        os.execv(runtime.python, [runtime.python, "-B", TRAINER, mode])


if __name__ == "__main__":
    try:
        launch(sys.argv[1] if len(sys.argv) == 2 else None)
    except (ValueError, OSError) as exc:
        sys.exit(f"JEPA 无法继续。{exc}")
