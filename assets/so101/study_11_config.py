"""Validated study-11 options shared by the launcher, trainer and local panel."""
import hashlib
import json
import os


DEFAULTS = dict(profile="auto", lr=0.00025, decay_lr=0.000025, weight_decay=0.01,
                grad_clip=1.0, interval=16)
MIN_GIB = {"auto": 6, "split4": 6, "resident4": 19, "resident8": 26}
OPTIMIZER_FIELDS = {
    "lr": "optimizer_lr",
    "decay_lr": "scheduler_decay_lr",
    "weight_decay": "optimizer_weight_decay",
    "grad_clip": "optimizer_grad_clip_norm",
}


def normalize(obj):
    """Accept JSON numbers only. Never use user-provided strings as paths."""
    if not isinstance(obj, dict) or obj.keys() - DEFAULTS.keys():
        raise ValueError("训练配置含有未知字段或格式不正确。")
    opts = {**DEFAULTS, **obj}
    if not isinstance(opts["profile"], str) or opts["profile"] not in MIN_GIB:
        raise ValueError("请选择自动、split4、resident4 或 resident8。")
    if type(opts["interval"]) is not int or opts["interval"] not in (8, 16, 32, 64):
        raise ValueError("保存间隔只能为 8、16、32 或 64 步。")
    for key, low, high, label in (
        ("lr", 1e-6, 1e-3, "峰值学习率"),
        ("decay_lr", 0, opts["lr"], "衰减目标学习率"),
        ("weight_decay", 0, 0.2, "权重衰减"),
        ("grad_clip", 0.1, 5, "梯度裁剪"),
    ):
        value = opts[key]
        if type(value) not in (float, int) or not low <= value <= high:
            raise ValueError(f"{label}应介于 {low} 和 {high} 之间。")
        opts[key] = float(value) if value else 0.0
    return opts


def from_env():
    return normalize(json.loads(os.environ.get("SO101_PANEL_CONFIG", "{}")))


def hyperparameters(config):
    """Only changes to optimization create a separate experiment."""
    return {k: config[k] for k in OPTIMIZER_FIELDS}


def suffix(config):
    params = hyperparameters(normalize(config))
    if params == hyperparameters(DEFAULTS):
        return ""
    data = json.dumps(params, sort_keys=True, separators=(",", ":")).encode()
    return "-" + hashlib.sha256(data).hexdigest()[:12]


def apply_optimizer(cfg, config):
    # PI05Config.get_optimizer_preset() and get_scheduler_preset() use these fields.
    for key, field in OPTIMIZER_FIELDS.items():
        setattr(cfg, field, config[key])


def recipe_options(cfg, config):
    if any(getattr(cfg, field) != config[k] for k, field in OPTIMIZER_FIELDS.items()):
        raise ValueError("优化器或调度器参数与训练配置不一致。")
    # Keep the original, pinned recipe byte-for-byte compatible with existing runs.
    return {"hyperparameters": hyperparameters(config)} if suffix(config) else {}


def check_recipe(recipe, config):
    expected = hyperparameters(config) if suffix(config) else None
    if recipe.get("hyperparameters") != expected:
        raise ValueError("断点的优化器超参数与当前实验不一致。请恢复原配置。")
    saved = recipe.get("profile")
    if not isinstance(saved, str) or saved not in MIN_GIB or saved == "auto":
        raise ValueError("断点缺少有效的显存档位。")
    if config["profile"] not in ("auto", saved):
        raise ValueError(f"断点使用 {saved}。续训须选择该档位或自动。")
    return saved


def profiles(free_gib, profile="auto"):
    """Only automatic selection on a new run may fall back after CUDA OOM."""
    minimum = MIN_GIB[profile]
    if free_gib < minimum:
        raise ValueError(f"当前档位至少需要 {minimum} GiB 空闲显存，请释放显存再重试。")
    if profile != "auto":
        return [profile]
    return [p for p in ("resident8", "resident4", "split4") if free_gib >= MIN_GIB[p]]


if __name__ == "__main__":
    # Bash reads only a validated integer and the optional generated directory suffix.
    try:
        options = from_env()
        print(MIN_GIB[options["profile"]], suffix(options))
    except ValueError as exc:
        raise SystemExit(f"训练配置无效。{exc}") from None
