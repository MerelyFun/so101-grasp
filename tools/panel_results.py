"""Read-only artifact index. Use fixed experiment layouts, never a path from the browser."""
import math
from pathlib import Path
import re

if __package__:
    from . import jepa_config as jepa
else:
    import jepa_config as jepa


TASKS = {"apple": "苹果", "banana": "香蕉", "snack_carton": "燕麦饼干盒", "soft_bread": "面包",
         "jelly_pouch": "果冻袋", "chips_bag": "薯片袋", "table_chip": "桌面薯片", "bowl_chip": "碗中薯片"}
METRICS = ("strict_grasp", "strict_placement", "target_contact", "target_pinched",
           "wrong_contact", "wrong_grasp", "damage", "warning")
RELEASE = "https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/"
PUBLISHED = {
    "models/study-dual-09/step-2048.safetensors": (
        "c3964dd6a1bb6db435c434ce63e6154c7037167a1469d086f2fa7ff3fbf2be0d", "study09-step-2048.safetensors", 7197200),
    "expert-2304.safetensors": (
        "49200de43048124ab3b3f0e397ef9a9d529c5b1298fcebabc4af16e2c0f13996", "jepa01-expert-2304.safetensors", 620742520),
}


def paths(is_jepa, tag, history, *, root=None):
    if not re.fullmatch(r"(?:-[0-9a-f]{12})?", tag):
        raise ValueError("实验标识无效。")
    if history:
        if is_jepa:
            return Path("models/vla-jepa-snacks-01"), Path("outputs/vla-jepa-so101/snack01")
        model = Path("models/study-dual-09")
        reference = Path("models/study-reference-09")
        if root is not None and not _directory(root, model) and _directory(root, reference):
            model = reference
        return model, Path("outputs/study-09")
    if is_jepa:
        return Path(jepa.MODEL+tag), Path(jepa.OUTPUT+tag)
    return Path("models/study-dual-11"+tag), Path("outputs/study-11"+tag)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def _count(value, maximum=100000):
    return value if type(value) is int and 0 <= value <= maximum else None


def _scores(values, count):
    return {k: _count(values.get(k), count) for k in METRICS}


def _trial(row):
    """Display only recorded values. Some PI05 trials only have a group-level strict score."""
    name = row.get("target")
    if not isinstance(name, str) or name not in TASKS:
        return None
    details = dict(label=TASKS[name], seed=_count(row.get("seed"), 2**33))
    for key in ("target_contact", "target_pinched", "strict_grasp", "strict_placement"):
        if type(row.get(key)) is bool:
            details[key] = row[key]
    physics = _dict(row.get("physics"))
    item = _dict(_dict(physics.get("items")).get(str(physics.get("selected"))))
    for key in ("held_seconds", "peak_mm"):
        value = item.get(key, row.get(key))
        if type(value) in (int, float) and abs(value) < 1e6:
            details[key] = value
    return details


def _items(scores):
    if isinstance(scores, list):
        scores = {r["name"]: r for r in _rows(scores) if isinstance(r.get("name"), str)}
    items = []
    for name, label in TASKS.items():
        row = _dict(_dict(scores).get(name))
        n = _count(row.get("count", row.get("n")))
        if n:
            items.append(dict(name=name, label=label, n=n, **_scores(row, n)))
    return items


def _directory(root, path):
    try:
        folder = root/path
        return folder.is_dir() and folder.resolve(strict=True) == folder
    except (OSError, RuntimeError):
        return False


class Results:
    def __init__(self, files, summary):
        self.files = files
        self.summary = summary
        self.reports = []
        self.videos = []
        self.issues = []
        self.assessment = ""
        self.published = None

    def release_weight(self, source, filename):
        # A matching report may enable a fixed Release link. Never follow a URL from disk.
        source = _dict(source)
        digest, name, size = PUBLISHED[filename]
        if source.get("sha256") == digest and source.get("file") == filename:
            self.published = dict(name=name, size=size, url=RELEASE+name, sha256=digest)

    def read(self, path):
        file = self.files.info(path)
        doc = self.files.read_json(file) if file else {}
        if file and not doc:
            self.issues.append(f"{path.name} 暂时无法读取，请稍后刷新。")
        return file, doc

    def clip(self, path, group, label, report=None, target=None, trials=()):
        if path.suffix not in (".mp4", ".webm"):
            return
        file = self.files.info(path)
        if file and not any(v["file"]["url"] == file["url"] for v in self.videos):
            self.videos.append(dict(group=group, label=label, target=target, file=file, report=report,
                                    trials=[v for r in trials if (v := _trial(r))]))

    def score(self, title, file, totals, n, scores=None, *, kind="dev", complete=True, step=None, reference=False):
        items = _items(scores)
        if kind == "dev" and items:
            complete = complete and len(items) == 8 and all(r["n"] == 4 for r in items)
        if not totals and items:
            n = sum(row["n"] for row in items)
            totals = {k: sum(r[k] for r in items) for k in METRICS if all(r[k] is not None for r in items)}
        n = _count(n)
        good = complete and n == (20 if kind == "cert" else 32)
        self.reports.append(dict(kind=kind, title=title, file=file, n=n, complete=good, step=step, reference=reference,
                                 totals=_scores(totals, n or 0) if good else {}, items=items))

    def pi05(self, out, history):
        if history:
            groups = [(f"开发评测 · {step:,} 步", out/f"weighted-{step}", None, step)
                      for step in (2048, 1024, 512, 256)]
            paired, comparison, paired_ready = None, {}, False
        else:
            groups = [("第 11 轮 · 2,048 步", out/"dev-2048", "11", 2048),
                      ("第 09 轮复测 · 2,048 步", out/"reference-09-2048", "09", 2048)]
            paired, comparison = self.read(out/"comparison.json")
            if not comparison:
                paired, comparison = self.read(out/"done.json")
            both = all(_dict(_dict(comparison.get("totals")).get(v)) for v in ("09", "11"))
            paired_ready = both and comparison.get("count_per_version", 32) == 32 and comparison.get("complete", True) is True
            if paired_ready and isinstance(comparison.get("assessment"), str):
                self.assessment = comparison["assessment"][:500]
        for title, folder, version, step in groups:
            if not _directory(self.files.root, folder) and not comparison:
                continue
            file, report = self.read(folder/"development.json")
            if history and step == 2048:
                self.release_weight(report.get("source"), "models/study-dual-09/step-2048.safetensors")
            totals = _dict(_dict(comparison.get("totals")).get(version))
            scores = _dict(comparison.get("scores")).get(version)
            if paired_ready or ((totals or scores) and report.get("complete") is not True):
                self.score(title, paired, totals, 32, scores or report.get("scores"), complete=paired_ready,
                           step=step, reference=version == "09")
            elif report:
                self.score(title, file, {}, None, report.get("scores"), complete=report.get("complete") is True,
                           step=step, reference=version == "09")
            if self.summary:
                continue
            for noise in ((101, 102) if history else (201, 202)):
                for layout in ("original", "swap"):
                    batch = folder/f"noise-{noise}-{layout}"
                    raw, evidence = self.read(batch/"report.json")
                    for trial in _rows(evidence.get("trials")):
                        name = trial.get("target")
                        if not isinstance(name, str) or name not in TASKS:
                            continue
                        swap = layout == "swap"
                        filename = name + ("-swap" if swap else "") + ".mp4"
                        if trial.get("video") not in (filename, name+".mp4"):
                            continue
                        label = f"{TASKS[name]} · {'换位' if swap else '原位'} · 噪声 {noise}"
                        self.clip(batch/trial["video"], title, label, raw, name, [trial])
        if not history:
            return
        # The independent test belongs to the selected 1024-step candidate, not the last step.
        root = Path("outputs/study-grasp-tests/81000")
        _, lock = self.read(root/"commit.json")
        if _dict(lock.get("source")).get("file") != "models/study-dual-09/step-1024.safetensors":
            return
        file, cert = self.read(root/"trials/report.json")
        if not cert:
            return
        title = "独立验收 · 1,024 步 · 薯片袋"
        self.score(title, file, _dict(cert.get("totals")), cert.get("count"), kind="cert",
                   complete=len(_rows(cert.get("trials"))) == 20, step=1024)
        if not self.summary:
            for i, trial in enumerate(_rows(cert.get("trials"))):
                seed = 81000+i
                if trial.get("video") == f"{i:03d}-{seed}.mp4":
                    self.clip(root/"trials"/trial["video"], title, f"薯片袋 · 第 {i+1} 局 · 场景 {seed}",
                              file, "chips_bag", [trial])

    def jepa(self, model, out, history):
        _, finished = self.read(model/"finished.json")
        weights = {r["step"]: r.get("sha256") for r in _rows(finished.get("weights")) if _count(r.get("step"))}
        for step, phase in ((jepa.FLOW, "流匹配"), (jepa.STEPS, "动作精调")):
            file, fit = self.read(model/f"fit-{step}.json")
            if history and not file and step == jepa.STEPS:
                file, fit = self.read(out/"development"/"fit-2304.json")
            if not fit:
                continue
            if weights.get(step) and fit.get("weights_sha256", weights[step]) != weights[step]:
                self.issues.append(f"第 {step} 步拟合记录与完成记录的权重不一致，已跳过。")
                continue
            mae = fit.get("mae")
            if type(mae) not in (int, float) or not 0 <= mae < math.inf:
                mae = None
            self.reports.append(dict(kind="fit", title=f"{phase} · {step:,} 步", file=file,
                                     n=_count(fit.get("windows")), mae=mae, step=step))
        # Optional offline simulation reports. The training launcher never runs simulation.
        folder = out/"development"
        file, report = self.read(folder/"report.json")
        if not file and not history:
            folder = out
            file, report = self.read(out/"report.json")
        expert = _dict(report.get("expert"))
        step = _count(expert.get("step"))
        if report and (step and step not in (jepa.FLOW, jepa.STEPS)
                       or weights.get(step) and expert.get("sha256", weights[step]) != weights[step]
                       or finished.get("recipe_sha256") and report.get("recipe_sha256", finished["recipe_sha256"]) != finished["recipe_sha256"]):
            self.issues.append("闭环报告与实验记录不匹配，已跳过该报告和录像。")
            return
        title = "闭环开发评测" + (f" · {step:,} 步" if step else "")
        if history and step == jepa.STEPS:
            self.release_weight(expert, "expert-2304.safetensors")
        if report:
            totals = _dict(report.get("totals"))
            self.score(title, file, totals, totals.get("n", report.get("count")), report.get("by_task"),
                       complete=report.get("complete") is True, step=step)
        if self.summary:
            return
        trials = _rows(report.get("results", report.get("trials")))
        if history:
            videos = out.with_name("snack01-videos")
            # These are multi-view renders, not additional trials. Match the recorded trajectories.
            for stem, label, name in (("development-group-0", "八项任务 · 原位 · 噪声 201", None),
                                      ("development-pair-chips_bag", "薯片袋 · 微调前后对比", "chips_bag")):
                _, meta = self.read(videos/(stem+".json"))
                sources = _rows(meta.get("original"))
                linked = [r for r in trials if r.get("trajectory_sha256") and any(
                    s.get("folder") == "snack01/development/"+str(r.get("id"))
                    and s.get("sha256") == r["trajectory_sha256"] for s in sources)]
                self.clip(videos/(stem+".mp4"), title, label, file, name, linked)
            support = out.with_name("snack01-support")
            _, meta = self.read(support/"report.json")
            linked = [r for r in trials if r.get("id") and r["id"] == meta.get("case")
                      and r.get("trajectory_sha256") == meta.get("trajectory_sha256")]
            self.clip(support/"carton-slow.mp4", title, "燕麦饼干盒 · 0.2 倍慢放", file, "snack_carton", linked)
            return
        for trial in trials:
            video, target = trial.get("video"), trial.get("target")
            if not isinstance(video, str) or not re.fullmatch(r"(?:videos/)?[\w-]{1,100}\.(?:mp4|webm)", video):
                continue
            target = target if isinstance(target, str) and target in TASKS else None
            self.clip(folder/video, title, f"{TASKS.get(target, '回放')} · {Path(video).stem}", file, target, [trial])
        for videos in dict.fromkeys((out/"videos", folder/"videos")):
            if _directory(self.files.root, videos):
                for path in sorted(videos.iterdir()):
                    if re.fullmatch(r"[\w-]{1,100}\.(?:mp4|webm)", path.name):
                        self.clip(path, "实验录像", path.stem)


def collect(files, is_jepa, tag, history=False, *, summary=False):
    model, out = paths(is_jepa, tag, history, root=files.root)
    archive, old_out = paths(is_jepa, "", True, root=files.root)
    has_history = _directory(files.root, archive) or _directory(
        files.root, old_out/"development" if is_jepa else old_out)
    available = _directory(files.root, model)
    steps = (jepa.STEPS, jepa.FLOW) if is_jepa else (2048, 1024, 512, 256, 96, 1)
    prefix = "expert" if is_jepa else "step"
    legacy = is_jepa and history
    weights = []
    if available:
        for step in steps:
            file = files.info(model/f"{prefix}-{step}.safetensors")
            if file:
                weights.append(dict(**file, step=step, final=step == steps[0]))
    index = Results(files, summary)
    if is_jepa:
        index.jepa(model, out, history)
    else:
        index.pi05(out, history)
    return dict(model=model.as_posix(), output=out.as_posix(), available=available,
                history=history, hasHistory=has_history, weights=weights,
                published=None if any(w["final"] for w in weights) else index.published,
                checkpoint=files.info(model/("resume.pt" if legacy else "expert-resume.pt")),
                log=files.info(model/("train.jsonl" if legacy else "training.jsonl")),
                reports=index.reports, videos=index.videos, issues=index.issues, assessment=index.assessment)
