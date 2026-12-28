"""Pinned VLA-JEPA snack inputs, editable optimizer settings and run identity.

All inspection paths use only the standard library. The data itself is included
only in the dual-model kit. No reference to a local Python or machine is needed.
"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"assets/so101"))
import study_11_progress as monitor

Paused = monitor.Paused
BASE = Path("models/VLA-JEPA-SO101-30")
PARENT = Path("models/vla-jepa-ik-02/expert-640.safetensors")
PACK = Path("outputs/vla-jepa-so101/snack01-input/frozen.safetensors")
AUDIT = PACK.with_name("audit.json")
INDEX = Path("outputs/vla-jepa-so101/snack01/demonstrations/index.json")
FILES = {
    BASE/"config.json": "5082e9451b3306084d067adbf1f1f9760093a005ee0be907624614ceac8aa5fb",
    PARENT: "673828cb101e087099fc0d2131a4615430a2145b9c49d22febafcb536b3dcff9",
    PACK: "fbb618f22dcc5fa1b035676ecca82c75bd90464df0f112ca607498bd2faff995",
    AUDIT: "4df9638ccbfb88f454350884eb92052b900f094598ff9bd73f800e643a59b807",
    INDEX: "877fb234b30a99d29fbe82ac50790e2b079f73d8100d353458061ae042b702f2",
}
TASKS = {key: f"Pick up {noun} and place it in the green tray." for key, noun in (
    ("apple", "the apple"), ("banana", "the banana"), ("snack_carton", "the oat cracker box"),
    ("soft_bread", "the bread"), ("jelly_pouch", "the jelly pouch"), ("chips_bag", "the bag of chips"),
    ("table_chip", "the potato chip from the table"), ("bowl_chip", "one potato chip from the bowl"),
)}
FLOW, STEPS = 1024, 2304
DEFAULTS = dict(model="jepa", profile="split4", lr=5e-5, decay_lr=3e-6,
                refine_lr=2.25e-5, refine_decay_lr=3e-7,
                weight_decay=1e-8, grad_clip=1., interval=128)
MIN_GIB = {"split4": 5, "resident8": 6}
MODEL = "models/vla-jepa-snacks-02"
OUTPUT = "outputs/jepa-snacks-02"


def validate_inputs():
    """Do the expensive, offline byte checks only on an explicit action."""
    for path, expected in FILES.items():
        if not path.is_file():
            raise ValueError(f"缺少 {path}，请完整解压双模型训练包。")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{path} 校验失败。请在新目录解压原双模型训练包。")
    audit = json.loads(AUDIT.read_bytes())
    data = json.loads(INDEX.read_bytes())
    accepted = [row for row in data["episodes"] if row["accepted"]]
    counts = Counter(row["object"] for row in accepted)
    if not (audit["complete"] and data["complete"] and data["exact_command_roundtrip"]
            and audit["cache_hash"] == FILES[PACK] and audit["index_hash"] == FILES[INDEX]
            and audit["parent_sha256"] == FILES[PARENT]
            and audit["scale_rad"] == data["scale_rad"] == [2, 1, 2, 2, 2, 2]
            and data["instructions"] == TASKS and data["hz"] == 20 and data["chunk"] == 7
            and len(accepted) == len(audit["examples"]) == 47
            and audit["counts"] == data["counts"] == counts and counts.keys() == TASKS.keys()
            and sum(r["windows"] for r in accepted) == data["windows"] == audit["windows"] == 939):
        raise ValueError("VLA-JEPA 示范、特征或动作尺度与既有配方不一致。")
    for row in accepted:
        feature = audit["examples"][row["key"]]
        if not (row["task"] == TASKS[row["object"]] == feature["prompt"]
                and row["windows"] == feature["windows"] and row["sha256"] == feature["input"]):
            raise ValueError(f"VLA-JEPA 指令或特征对齐错误，示范 {row['key']}。")
    return audit


def normalize(obj):
    if not isinstance(obj, dict) or obj.keys()-DEFAULTS.keys() or obj.get("model", "jepa") != "jepa":
        raise ValueError("VLA-JEPA 配置含有未知字段或模型不正确。")
    cfg = {**DEFAULTS, **obj}
    if not isinstance(cfg["profile"], str) or cfg["profile"] not in MIN_GIB:
        raise ValueError("请选择 VLA-JEPA 分批或整批档位。")
    if type(cfg["interval"]) is not int or cfg["interval"] not in (32, 64, 128, 256):
        raise ValueError("VLA-JEPA 保存间隔只能为 32、64、128 或 256 步。")
    for field, low, high, label in (
        ("lr", 1e-6, 1e-3, "流匹配峰值学习率"), ("decay_lr", 0, cfg["lr"], "流匹配末期学习率"),
        ("refine_lr", 1e-6, 1e-3, "精调峰值学习率"),
        ("refine_decay_lr", 0, cfg["refine_lr"], "精调末期学习率"),
        ("weight_decay", 0, .2, "权重衰减"), ("grad_clip", .1, 5, "梯度裁剪"),
    ):
        n = cfg[field]
        if type(n) not in (int, float) or not low <= n <= high:
            raise ValueError(f"{label}应介于 {low} 和 {high} 之间。")
        cfg[field] = float(n) if n else 0.
    return cfg


def from_env():
    return normalize(json.loads(os.getenv("SO101_JEPA_CONFIG", "{}")))


def phases(cfg):
    return [dict(name="flow", steps=FLOW, per_task=3, peak=cfg["lr"], end=cfg["decay_lr"], warmup=48),
            dict(name="sampled_huber", steps=STEPS-FLOW, per_task=2, peak=cfg["refine_lr"],
                 end=cfg["refine_decay_lr"], warmup=48)]


def micro(cfg):
    return (12, 8) if cfg["profile"] == "split4" else (24, 16)


def suffix(cfg):
    params = {k: v for k, v in normalize(cfg).items() if k not in ("interval", "profile", "model")}
    if all(v == DEFAULTS[k] for k, v in params.items()):
        return ""
    data = json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
    return "-" + hashlib.sha256(data).hexdigest()[:12]


def paths(cfg):
    tag = suffix(cfg)
    return Path(MODEL+tag), Path(OUTPUT+tag)


def check_recipe(recipe, cfg):
    raw = recipe.get("config")
    if not isinstance(raw, dict) or raw.keys() != DEFAULTS.keys():
        raise ValueError("VLA-JEPA 缺少完整的原实验配置。请检查断点。")
    saved = normalize(raw)
    if saved["profile"] != cfg["profile"]:
        who = "4070 Laptop 分批" if saved["profile"] == "split4" else "5090 整批"
        raise ValueError(f"此实验使用 {who}。续训须保持原微批量，请切回原档位。")
    if {**saved, "interval": cfg["interval"]} != cfg:
        raise ValueError("VLA-JEPA 断点的超参数与当前实验不一致。请恢复原配置。")
    return saved["profile"]


class Controller(monitor.Controller):
    def __init__(self, cfg):
        model, output = paths(cfg)
        super().__init__(fresh=True, model=model, output=output, config=cfg,
                         total=STEPS, phase_start=FLOW, owner=os.getpid())
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.interrupt)
        self.publish(phase="setup", hint="正在核对 VLA-JEPA 冻结特征与起始权重", profile=cfg["profile"])


def pause(cfg, run):
    _, out = paths(cfg)
    state = monitor.read_snapshot(Path(f"{out}-progress.js"))
    if not monitor.active(state) or state.get("run") != run or state["config"] != cfg:
        raise ValueError("VLA-JEPA 任务已经变化，请刷新后再申请暂停。")
    monitor._write(Path(f"{out}-pause.txt"), run)


if __name__ == "__main__":
    try:
        settings = from_env()
        print(MIN_GIB[settings["profile"]], paths(settings)[1])
    except ValueError as exc:
        raise SystemExit(f"训练配置无效。{exc}") from None
