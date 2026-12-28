"""Offline study-11 monitor. Only the training process writes the snapshot.

The snapshot is informational. The trainer always validates the actual checkpoint
and recipe before restoring, even when a recent saved step is shown here.
"""
import json
import os
from itertools import islice
from pathlib import Path
import sys
from time import monotonic, time
from uuid import uuid4

from study_11_config import from_env, suffix

CONFIG = from_env()
SUFFIX = suffix(CONFIG)
MODEL = Path(f"models/study-dual-11{SUFFIX}")
OUTPUT = Path(f"outputs/study-11{SUFFIX}")
SNAPSHOT = Path(f"{OUTPUT}-progress.js")
REQUEST = Path(f"{OUTPUT}-pause.txt")
PREFIX = "window.SO101_PROGRESS = "
ACTIVE = {"setup", "probe", "train", "screen", "eval"}


class Paused(Exception):
    """Raised only at a recoverable boundary."""


def _write(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_snapshot(path=None):
    try:
        raw = (path or SNAPSHOT).read_text(encoding="utf-8").strip()
        if raw.startswith(PREFIX) and raw.endswith(";"):
            state = json.loads(raw[len(PREFIX):-1])
            if isinstance(state, dict) and state.get("run"):
                return state
    except (OSError, ValueError):
        pass
    return {}


def _started(pid):
    # Linux process start tick keeps a recycled PID from accepting a stale request.
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return None


def active(state):
    return (state.get("phase") in ACTIVE and state.get("started")
            and state["started"] == _started(state.get("owner", 0)))


def _signature(model):
    try:
        stat = (model/"expert-resume.pt").stat()
        return [stat.st_size, stat.st_mtime_ns]
    except OSError:
        return None


def saved_step(state, model=MODEL):
    if state.get("file") and state["file"] == _signature(model):
        return state.get("saved")
    return None


def pause():
    state = read_snapshot()
    if not active(state):
        print("目前没有可暂停的第 11 轮任务。下次启动不会受影响。")
        return
    _write(REQUEST, state["run"])
    print("已申请暂停。请保留训练窗口，等它显示“已暂停”或“已完成”。")
    print("准备或自检会先完成当前操作，训练会保存当前步，评测会先写完当前 8 局。")


def duration(seconds):
    if seconds is None:
        return "估算中"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes//60:02d}:{minutes%60:02d}:{seconds:02d}"


def describe(state):
    step = state.get("step", 0)
    total = state.get("total", 2048)
    text = f"训练 {step}/{total}（{step/total:.1%}）"
    if step and state.get("loss") is not None:
        text += f"  损失 {state['loss']:.5f}  近 {state.get('mean_steps',min(32,step))} 步均值 {state['mean']:.5f}"
    if state.get("phase") == "train":
        text += f"  训练剩余约 {duration(state.get('eta'))}"
    return text + (f"  已保存 {state['saved']} 步" if state.get("saved") else "  尚无已确认断点")


def status():
    state = read_snapshot()
    if not state:
        return False
    if state.get("phase") in ACTIVE and not active(state):
        print("上一次任务已中断。请在原目录重新启动，程序会核对断点。")
    else:
        print(state["hint"])
    state["saved"] = saved_step(state)
    print(describe(state))
    print(f"已保存评测 {state.get('evaluated', 0)}/64 局。详细记录见 {OUTPUT}.log。")
    return True


class Controller:
    def __init__(self, *, fresh=False, model=MODEL, output=OUTPUT, config=CONFIG, total=2048,
                 phase_start=0, owner=None):
        self.model = model
        self.snapshot = Path(f"{output}-progress.js")
        self.request = Path(f"{output}-pause.txt")
        self.interval = config["interval"]
        self.total = total
        self.phase_start = phase_start  # reset loss statistics when the objective changes
        self.requested = False
        self.last_print = monotonic()
        self.timings = []
        self.warned = False
        owner = owner or int(os.getenv("SO101_OWNER", os.getpid()))
        old = read_snapshot(self.snapshot)
        if not fresh and old.get("owner") == owner and active(old):
            self.state = old
        else:
            saved = saved_step(old, model)
            self.state = dict(run=uuid4().hex, owner=owner, started=_started(owner), config=config, total=total,
                              saved=saved, step=saved or 0, file=old.get("file") if saved else None,
                              series=old.get("series", [])[:saved] if saved else [],
                              evaluated=old.get("evaluated", 0) if saved == total else 0)
        self.since = self.state.get("since", time())

    def publish(self, **values):
        self.state.update(values, since=self.since, updated=time())
        try:
            data = json.dumps(self.state, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            _write(self.snapshot, PREFIX + data + ";\n")
        except (OSError, ValueError) as exc:
            if not self.warned:
                print("进度页写入失败，请查看训练窗口。", exc, flush=True)
                self.warned = True

    def interrupt(self, signum, frame):
        # No I/O from a signal handler, especially during torch.save.
        self.requested = True

    def pending(self):
        if not self.requested:
            try:
                self.requested = self.request.read_text(encoding="utf-8") == self.state["run"]
            except (OSError, ValueError):
                pass
        return self.requested

    def boundary(self):
        if self.pending():
            hint = "已暂停。请在原目录选用相同配置继续。"
            self.publish(phase="paused", hint=hint, eta=None)
            print(hint, describe(self.state), flush=True)
            raise Paused()

    def stage(self, phase, hint, **values):
        self.publish(phase=phase, hint=hint, **values)
        self.boundary()

    def _average(self, series):
        n = len(series)
        count = min(32, n-self.phase_start if n > self.phase_start else n)
        return dict(mean=sum(series[-count:])/count if count else None, mean_steps=count)

    def start(self, out, step, phase="train", hint="正在学习抓取动作"):
        self.model = out
        rows = []
        if step:
            with (out/"training.jsonl").open(encoding="utf-8") as log:
                rows = [json.loads(line) for line in islice(log, step)]
        # The log may have been longer than the last committed checkpoint.
        series = [round(row["loss"], 7) for row in rows]
        self.timings.clear()
        self.previous = monotonic()
        self.stage(phase, hint, step=step, saved=step or None,
                   file=_signature(out), series=series, speed=None, eta=None,
                   lr=rows[-1].get("lr") if rows else None,
                   peak_mib=rows[-1].get("peak_mib") if rows else self.state.get("peak_mib"),
                   loss=series[-1] if series else None,
                   **self._average(series))

    def update(self, row):
        now = monotonic()
        if self.phase_start and row["step"] == self.phase_start+1:
            self.timings.clear()
        self.timings = (self.timings + [now-self.previous])[-32:]
        self.previous = now
        speed = sum(self.timings)/len(self.timings)
        step = row["step"]
        series = self.state["series"]
        series.append(round(row["loss"], 7))
        self.publish(phase="train", hint="正在学习抓取动作", step=step, loss=row["loss"],
                     **self._average(series), speed=speed, lr=row["lr"],
                     peak_mib=round(row["peak_mib"]), eta=(self.total-step)*speed if len(self.timings)>=3 else None)
        if step > 1 and step % self.interval and (step <= 3 or now-self.last_print >= 5):
            print(describe(self.state), flush=True)
            self.last_print = now

    def should_save(self, step):
        return step in (1, self.phase_start, self.total) or step % self.interval == 0 or self.pending()

    def saved(self, step):
        self.publish(saved=step, file=_signature(self.model))
        self.last_print = monotonic()
        print(describe(self.state), flush=True)
        self.boundary()

    def screen(self, step):
        hint = f"第 {step} 步已保存，正在检查首段动作"
        print(hint, flush=True)
        self.stage("screen", hint, eta=None)

    def after_screen(self):
        self.previous = monotonic()
        self.boundary()

    def decision(self, index, total):
        self.publish(hint=f"第 {self.state['version']} 轮 · 本组 8 局 · 决策 {index}/{total}")

    def group(self, index):
        count = (32 if self.state["version"] == "09" else 0) + index*8
        count = max(count, self.state["evaluated"])
        hint = f"第 {self.state['version']} 轮 · 已保存 {count}/64 局"
        self.stage("eval", hint, evaluated=count)
        print(hint, flush=True)


def launcher(command, *args):
    """Called by the locked shell before the Python environment is ready."""
    if command == "begin":
        Controller(fresh=True).publish(phase="setup", hint="正在检查显卡和系统环境")
    elif command == "stage":
        control = Controller()
        try:
            control.stage("setup", args[0])
        except Paused:
            sys.exit(75)
    elif command == "exit":
        control = Controller()
        if control.state.get("phase") in ACTIVE:
            control.publish(phase="stopped", hint=f"任务已停止，请检查训练窗口或 {OUTPUT}.log。")


if __name__ == "__main__":
    launcher(*sys.argv[1:])
