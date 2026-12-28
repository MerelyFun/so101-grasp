"""Loopback-only control surface for π0.5 and VLA-JEPA (no ML imports)."""
import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets/so101"))
import study_11_config as pi05
from study_11_config import DEFAULTS
import study_11_progress as monitor
if __package__:
    from . import jepa_config as jepa
    from . import panel_files, panel_results
    from .jepa_environment import inspect_jepa
    from .panel_environment import inspect_environment
else:
    import jepa_config as jepa
    import panel_files
    import panel_results
    from jepa_environment import inspect_jepa
    from panel_environment import inspect_environment


ROOT = Path(__file__).resolve().parents[1]
PORT = 8711
WORKSPACE = hashlib.sha256(os.fsencode(ROOT)).hexdigest()[:16]
ACTIONS = {"check": "CPU 数据检查", "probe": "GPU 首批自检", "train": "第 11 轮训练"}


def backend(cfg):
    # The pre-existing π0.5 launcher and its recipes have no model field.
    # A foreign or unknown model name must never fall through to that launcher.
    if isinstance(cfg, dict) and "model" in cfg:
        if cfg["model"] != "jepa":
            raise ValueError("训练模型不正确。")
        return jepa
    return pi05


def normalize(cfg):
    return backend(cfg).normalize(cfg)


def suffix(cfg):
    return backend(cfg).suffix(cfg)


def read_json(path):
    try:
        obj = json.loads(path.read_bytes())
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def tail(path, limit=12000):
    try:
        with path.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - limit))
            return f.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def cpu_name():
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
    except OSError:
        pass
    return ""


def other_task():
    # Observe existing advisory locks without creating or truncating either file.
    import fcntl
    for name in ("outputs/study-05.lock", "models/.study.lock"):
        try:
            with open(name, "rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except FileNotFoundError:
            pass
        except OSError:
            return True
    return False


def catalog(engine=pi05):
    """Only admit configuration-derived experiment names, never take a path from HTTP."""
    choices = []
    output = jepa.OUTPUT if engine is jepa else "outputs/study-11"
    model_prefix = jepa.MODEL if engine is jepa else "models/study-dual-11"
    for path in Path("outputs").glob(Path(output).name+"*-progress.js"):
        match = re.fullmatch(re.escape(output)+r"(-[0-9a-f]{12})?-progress\.js", path.as_posix())
        if not match:
            continue
        state = monitor.read_snapshot(path)
        if not state:
            continue
        tag = match[1] or ""
        try:
            cfg = normalize(state.get("config", {}))
            if backend(cfg) is not engine or suffix(cfg) != tag:
                continue
            active = bool(monitor.active(state))
            choices.append(dict(tag=tag, config=cfg, step=state.get("step", 0), active=active,
                                updated=state.get("updated", 0)))
        except (TypeError, ValueError, KeyError):
            continue
    # A snapshot can be lost during transfer. A saved recipe can still recover the run.
    seen = {c["tag"] for c in choices}
    for model in Path("models").glob(Path(model_prefix).name+"*"):
        tag = model.as_posix()[len(model_prefix):]
        if tag in seen or not re.fullmatch(r"(-[0-9a-f]{12})?", tag):
            continue
        recipe = read_json(model/"recipe.json")
        if recipe:
            try:
                cfg = normalize(recipe["config"] if engine is jepa else
                                dict(recipe.get("hyperparameters", {}), profile=recipe["profile"]))
                if backend(cfg) is engine and suffix(cfg) == tag:
                    choices.append(dict(tag=tag, config=cfg, step=None, active=False, updated=0))
            except (TypeError, ValueError, KeyError):
                continue
    return sorted(choices, key=lambda c: (c["active"], c["updated"] or 0), reverse=True)


def log_progress(path, total=2048):
    """Older runs can have a JSONL log but no snapshot. Never infer a saved step here."""
    series = []
    latest = {}
    try:
        with path.open("rb") as log:
            for line in log:
                row = json.loads(line)
                if row["step"] != len(series)+1 or not math.isfinite(row["loss"]):
                    break
                series.append(row["loss"])
                latest = row
                if len(series) == total:
                    break
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not series:
        return {}
    window = series[jepa.FLOW:] if total == jepa.STEPS and len(series) > jepa.FLOW else series
    return dict(step=len(series), loss=series[-1], series=series, lr=latest.get("lr"),
                mean=sum(window[-32:])/min(len(window), 32), mean_steps=min(len(window), 32))


def experiment(cfg):
    engine = backend(cfg)
    is_jepa = engine is jepa
    tag = suffix(cfg)
    total = jepa.STEPS if is_jepa else 2048
    model, out = jepa.paths(cfg) if is_jepa else (Path("models/study-dual-11"+tag), Path("outputs/study-11"+tag))
    state = monitor.read_snapshot(Path(f"{out}-progress.js"))
    if not state:
        state = log_progress(model/"training.jsonl", total)
    live = bool(monitor.active(state))
    saved = monitor.saved_step(state, model)
    checkpoint = (model/"expert-resume.pt").is_file()
    finished = (model/"finished.json").is_file()
    if is_jepa:
        done = read_json(model/"finished.json") if finished else {}
        if done.get("complete") is True and done.get("steps") == total:
            done = dict(assessment="动作专家训练已完成。可查看两个阶段的训练集拟合误差。",
                        fits=[read_json(model/f"fit-{n}.json").get("mae") for n in (jepa.FLOW, total)])
        else:
            done = {}
    else:
        done = read_json(out/"done.json") if finished else {}
    profile, conflict = None, ""
    if checkpoint:
        recipe = read_json(model/"recipe.json")
        try:
            profile = engine.check_recipe(recipe, cfg)
        except ValueError as exc:
            conflict = str(exc)
            if isinstance(recipe.get("profile"), str) and recipe["profile"] in engine.MIN_GIB:
                profile = recipe["profile"]
    elif finished or out.exists() or (is_jepa and model.exists() and not live):
        conflict = "缺少完整断点，已有结果受保护。请检查目录与备份。"
    if is_jepa and finished and not done:
        conflict = "完成记录不完整，请核对 VLA-JEPA 训练目录与备份。"
    phase = state.get("phase", "idle")
    hint = state.get("hint", "")
    if done and not live:
        phase, hint = "done", done.get("assessment", "")
        state.update(step=total, evaluated=None if is_jepa else 64)
    elif not live:
        if phase in monitor.ACTIVE or phase == "done":
            phase, hint = "stopped", "任务已中断。继续时会核对完整断点。"
        elif phase == "idle" and (checkpoint or state.get("step")):
            phase, hint = "stopped", "上次记录已保留，继续时会核对完整断点。"
        if finished and not is_jepa:
            phase, hint = "paused", "训练已完成，继续时只补做未完成的配对评测。"
            state["step"] = 2048
    if live and state.get("run") and tail(Path(f"{out}-pause.txt"), 128) == state["run"]:
        phase, hint = "pausing", "已申请暂停，等待当前操作和保存完成。"
    info = {k: state.get(k) for k in ("run", "loss", "mean", "mean_steps", "lr", "step", "speed", "series",
            "peak_mib", "updated", "version", "evaluated", "micro", "gpu")}
    return dict(**info, tag=tag, live=live, checkpoint=checkpoint, saved=saved, finished=finished,
                phase=phase, hint=hint, profile=profile or state.get("profile"), conflict=conflict,
                eta=state.get("eta") if live and phase == "train" else None, done=done,
                model=str(model), output=str(out), total=total,
                log=tail(Path(f"{out}-panel.log" if is_jepa else f"{out}.log")))


@dataclass
class Job:
    proc: subprocess.Popen
    action: str
    config: dict
    path: Path
    start: int

    def info(self):
        code = self.proc.poll()
        if code == 75 and self.action == "train":  # pause before the first step
            code = 0
        return dict(action=self.action, code=code, config=self.config,
                    log=tail(self.path, max(0, min(self.path.stat().st_size-self.start, 12000)))
                    if self.path.exists() else "")


class Panel:
    def __init__(self):
        self.lock = threading.RLock()
        self.job = None
        self.environment = None
        self.jepa_environment = None
        self.expiry = 0
        self.token = secrets.token_urlsafe(32)
        self.files = panel_files.FileStore(ROOT)

    def results(self, data, *, reveal=False):
        # A results selection never changes the training configuration or acquires its lock.
        cfg = normalize(data.get("config"))
        is_jepa = backend(cfg) is jepa
        history = data.get("history", False)
        if type(history) is not bool:
            raise ValueError("请选择当前实验或历史实验。")
        tag = suffix(cfg)
        if reveal:
            if data.get("confirm") != "folder":
                raise ValueError("请确认打开模型目录。")
            model, _ = panel_results.paths(is_jepa, tag, history, root=ROOT)
            panel_files.open_folder(ROOT, model)
            return {"opened": True}
        return panel_results.collect(self.files, is_jepa, tag, history, summary=data.get("summary") is True)

    def status(self, cfg=None, refresh=False):
        with self.lock:
            if refresh or time.monotonic() > self.expiry or not self.environment:
                self.environment = dict(inspect_environment(), cpu=cpu_name())
                self.jepa_environment = None
                self.expiry = time.monotonic()+4
            env = self.environment
            catalogs = {pi05: catalog(), jepa: catalog(jepa)}
            gpu = env["gpu"]
            recommended = ("resident8" if "5090" in gpu and (env["total_mib"] or 0) >= 26*1024 else
                           "split4" if "4070" in gpu or (env["total_mib"] or 0) < 19*1024 else "auto")
            options = dict(pi05=dict(DEFAULTS, profile=recommended),
                           jepa=dict(jepa.DEFAULTS, profile="resident8" if recommended == "resident8" else "split4"))
            job = self.job.info() if self.job else None
            running = job if job and job["code"] is None else None
            active = next((r["config"] for group in catalogs.values() for r in group if r["active"]), None)
            if running:
                active = running["config"]
            if active:
                cfg = active
            engine = backend(cfg)
            runs = catalogs[engine]
            is_jepa = engine is jepa
            defaults = options["jepa" if is_jepa else "pi05"]
            if is_jepa:
                if self.jepa_environment is None:
                    self.jepa_environment = inspect_jepa(env)
                env = self.jepa_environment
            if cfg is None:
                cfg = runs[0]["config"] if runs else defaults
            cfg = normalize(cfg)
            state = experiment(cfg)
            if job and (job["config"] != cfg or (not running and state["live"])):
                job = None
            busy = bool(active or state["live"] or other_task())
            if running and not state["live"] and not state["done"]:
                if running["action"] != "train" or state["phase"] not in ("paused", "pausing"):
                    label = "VLA-JEPA 训练" if is_jepa and running["action"] == "train" else ACTIONS[running["action"]]
                    state.update(phase="setup" if running["action"] == "train" else running["action"],
                                 hint="正在执行 "+label)
            if job:
                state["log"] = job.pop("log")
            profile = (state["profile"] if state["checkpoint"] else None) or cfg["profile"]
            minimum = engine.MIN_GIB.get(profile, engine.MIN_GIB["split4"])
            blocks = [c["detail"] for c in env["checks"] if c["status"] == "error"]
            if state["conflict"]:
                blocks.append(state["conflict"])
            if env["free_mib"] is not None and env["free_mib"] < minimum*1024:
                blocks.insert(0, f"至少需要 {minimum} GiB 空闲显存")
            if busy and not (running or state["live"]):
                blocks.insert(0, "已有训练或评测占用项目锁，请等待任务结束。")
            return dict(workspace=WORKSPACE, token=self.token, env=env, defaults=defaults, models=options, runs=runs,
                        config=cfg, state=state, minGiB=minimum, blocks=blocks, busy=busy, job=job)

    def action(self, body):
        action = body.get("action")
        if action not in (*ACTIONS, "pause") or body.get("confirm") != action:
            raise ValueError("只接受已确认的面板操作。")
        cfg = normalize(body.get("config"))
        is_jepa = backend(cfg) is jepa
        if is_jepa and body["config"].keys() != jepa.DEFAULTS.keys():
            raise ValueError("请核对 VLA-JEPA 的两个阶段与完整配置。")
        with self.lock:
            status = self.status(cfg, refresh=action in ("probe", "train"))
            state = status["state"]
            env = dict(os.environ)
            env.pop("SO101_PANEL_CONFIG", None)
            env.pop("SO101_JEPA_CONFIG", None)
            env["SO101_JEPA_CONFIG" if is_jepa else "SO101_PANEL_CONFIG"] = json.dumps(cfg, allow_nan=False)
            cmd = ["bash", "tools/jepa.sh" if is_jepa else "tools/study11.sh", action]
            if action == "pause":
                if not state["live"] or body.get("run") != state["run"] or cfg != status["config"]:
                    raise ValueError("任务已变化，请刷新面板后再申请暂停。")
                if is_jepa:
                    jepa.pause(cfg, state["run"])
                else:
                    subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, check=True, timeout=12)
                return self.status(cfg)
            if status["busy"]:
                raise ValueError("已有任务正在运行，请等当前操作完成。")
            if action != "check" and status["blocks"]:
                raise ValueError(status["blocks"][0])
            if action == "train" and (state["done"] or body.get("run") != state["run"]):
                raise ValueError("训练记录已经变化或已完成，请刷新。")
            # Never inherit the panel terminal. The launcher still owns the global locks,
            # durable log, validation and pause protocol, even across browser restarts.
            path = Path(f"{state['output']}-panel.log")
            path.parent.mkdir(exist_ok=True)
            with path.open("ab") as log:
                label = "VLA-JEPA 训练" if is_jepa and action == "train" else ACTIONS[action]
                log.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')}  {label}\n".encode())
                log.flush()
                start = log.tell()
                proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            self.job = Job(proc, action, cfg, path, start)
            return self.status(cfg)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, obj, code=200):
        html = isinstance(obj, bytes)
        data = obj if html else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Panel-Results", "1")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; media-src 'self'; "
                         "frame-ancestors 'none'; form-action 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self):
        host = f"127.0.0.1:{self.server.server_port}"
        app = self.server.panel
        if self.headers.get("Host") != host:
            return self.answer({"error": "请使用面板给出的本机地址。"}, 403)
        if self.command in ("GET", "HEAD") and self.path.startswith("/api/file/"):
            return app.files.send(self)
        if self.command == "GET":
            if self.path == "/":
                return self.answer((ROOT/"训练面板.html").read_bytes())
            if self.path == "/api/identity":
                return self.answer({"workspace": WORKSPACE})
            if self.path == "/api/status":
                return self.answer(app.status())
        elif self.command == "POST" and self.path in ("/api/status", "/api/action", "/api/results", "/api/folder"):
            if (self.headers.get("Origin") != "http://"+host or
                    self.headers.get_content_type() != "application/json" or
                    self.headers.get("X-Panel-Token") != app.token):
                return self.answer({"error": "页面已过期，请刷新后重试。"}, 403)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("请求长度不正确。")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            if self.path == "/api/status":
                return self.answer(app.status(normalize(data.get("config")), data.get("refresh") is True))
            if self.path in ("/api/results", "/api/folder"):
                return self.answer(app.results(data, reveal=self.path == "/api/folder"))
            return self.answer(app.action(data))
        return self.answer({"error": "未找到页面。"}, 404)

    def do_GET(self):
        try:
            self.handle_request()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, TypeError, RecursionError) as exc:
            self.answer({"error": str(exc)}, 400)
        except (OSError, subprocess.SubprocessError) as exc:
            self.answer({"error": f"本机操作失败。{exc}"}, 500)

    do_POST = do_GET
    do_HEAD = do_GET


def open_browser(url):
    if os.environ.get("WSL_DISTRO_NAME") and shutil.which("explorer.exe"):
        subprocess.Popen(["explorer.exe", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        webbrowser.open(url)


def listen(port=PORT):
    """Do not interrupt an older, already running panel for this workspace."""
    url = f"http://127.0.0.1:{port}/"
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler), url
    except OSError:
        conn = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", "/api/identity")
            response = conn.getresponse()
            if json.loads(response.read(256)).get("workspace") != WORKSPACE:
                raise ValueError()
            if response.getheader("X-Panel-Results") == "1":
                return None, url
        except (OSError, ValueError, AttributeError):
            sys.exit(f"本机端口 {port} 正在被其他服务或另一份训练包使用，请先关闭对应窗口。")
        finally:
            conn.close()
    if port != PORT:
        sys.exit("检测到两个旧版面板，请在任务结束后关闭旧面板再打开新版。")
    print(f"同一项目的旧版面板仍在使用端口 {port}。新版训练成果使用端口 {port+1}。")
    return listen(port+1)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    server, url = listen()
    if server is None:
        print("面板已经打开", url)
        if not args.no_open:
            open_browser(url)
        return
    server.panel = Panel()
    print("训练面板", url, "\n请保留此窗口。关闭网页不会暂停训练，请在面板申请暂停并等待保存。", flush=True)
    if not args.no_open:
        threading.Timer(1, open_browser, args=(url,)).start()
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("面板服务已关闭。")


if __name__ == "__main__":
    main()
