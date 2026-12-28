"""Study 11. Only verified 50-action windows, no disturbance labels or padding."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from official_run import (OBS_LANGUAGE_TOKENS, RGB, STATE, check, file_hash, make_batch,
                          make_pi05_pre_post_processors, torch)
import numpy as np
from snacks_joint import ENGLISH, prompt
from study_06 import TARGETS
from study_11_config import recipe_options
from study_relative_check import NAMES, relative_stats

INDEX = Path("outputs/study-data-11b/index.json")
INDEX_SHA = "c93cf79a01b623c6738b0917b244ca70265c472ff555cd99a90f1a4790e10ed4"
PARENT = Path("models/study-dual-08/step-2048.safetensors")
PARENT_SHA = "377ee9a9b1c6768c605dcafd3a4da3240f57e64730da26744a4e3bfed8159c51"
STEPS, SEED = 2048, 50002
DEV = dict(scene_seed=61010, noise_seeds=[201, 202])
SAMPLING = "recovery_and_withdrawal_v2"
PROFILES = {"resident8": 8, "resident4": 4, "split4": 4}
PLAN_SHA = "30bb8e4f2051f497163ee28b94fe66f978cf43f00c9d28ed5ea5e5752a2112c2"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load_data():
    check(file_hash(INDEX) == INDEX_SHA, "第 11 轮数据索引已变更，请恢复原包或另建实验。")
    manifest = json.loads(INDEX.read_bytes())
    check((manifest["hz"], manifest["observation_stride"], manifest["chunk"]) == (20, 4, 50),
          "采集频率或动作长度不一致。")
    rows = manifest["episodes"]
    check(Counter(r["object"] for r in rows) == manifest["counts"], "示范数量不符。")
    pools = {name: [] for name in ENGLISH}
    demos, unique, initial = [], set(), {}
    for e, r in enumerate(rows):
        name, path, frames = r["object"], Path(r["file"]), r["starts"]
        check(not path.is_absolute() and ".." not in path.parts and path.parts[0] == "outputs"
              and path.suffix == ".npz" and file_hash(path) == r["sha256"], f"示范校验失败 {path}")
        score = r["score"]
        p = score["physics"]
        check(r["accepted"] and score["success"] and p["strict_success"] and
              not (p["broken_chips"] or p["non_target_lifts"] or p["non_target_contacts"]
                   or p["non_target_tray_contacts"] or p["mujoco_warning"]) and
              p["items"][p["selected"]]["held_seconds"] >= .15 and
              p["physics_steps"] == r["frames"]*25, f"物理评分未通过 {path}")
        check(50000 <= r["seed"] < 60000 and r["seed"] != DEV["scene_seed"]
              and name in ENGLISH and r["task"] == prompt(name) and r["task"].isascii(),
              f"场景或指令不符 {path}")
        check(r["layout"] == "original_six" or
              (name == "bowl_chip" and r["layout"] == "one_centered"), f"未知布局 {path}")
        check(r["kind"] in ("base", "paired", "recovery", "withdrawal") and frames and
              frames == list(range(frames[0], frames[-1]+1, 4)) and frames[0] >= 0 and
              frames[-1]+50 <= r["frames"], f"动作窗口越界 {path}")
        if r["kind"] == "recovery":
            t, width = r["perturbation"][:2]
            check(frames == list(range(t, t+width, 4)) and t > 0 and
                  r["deviation_mm"] >= 5 and r["return_error_mm"] < min(5, r["deviation_mm"]/2),
                  f"恢复区间无效 {path}")
        elif r["kind"] == "withdrawal":
            n = r["original_frames"]
            check(frames == [i for i in range(0, n, 4) if i >= r["release"] and n < i+50 <= r["frames"]]
                  and r["frames"] == min(n+50, 250), f"撤离观测时刻不符 {path}")
        else:
            check(frames == list(range(0, r["frames"]-49, 4)), f"完整轨迹窗口不符 {path}")
        with np.load(path, allow_pickle=False) as npz:
            check(str(npz["task"]) == r["task"], f"英文任务不一致 {path}")
            actions = npz["actions"]
            n = len(frames)
            if "observation_frames" in npz:
                check(np.array_equal(npz["observation_frames"], frames) and
                      str(npz["start_digest"]) == r["start"], f"观测时刻不对应 {path}")
                stored = n
            else:
                check(r["kind"] == "base", f"新增示范缺少时间戳 {path}")
                stored = (len(actions)+3)//4
            check(actions.shape == (r["frames"], 6) and np.isfinite(actions).all() and
                  hashlib.sha256(actions.tobytes()).hexdigest() == r["action_sha256"], f"控制量不符 {path}")
            identity = (r["start"], name, r["action_sha256"])
            check(identity not in unique, f"同初态重复示范 {path}")
            unique.add(identity)
            states = npz["states"]
            check(states.shape == (stored, 6) and np.isfinite(states).all(), f"关节状态无效 {path}")
            # Existing make_batch indexes actions at 4*i. Crop actions at the same
            # boundary as the *observations*. No perturbation prefix can reach the loss.
            demo = {STATE: states[:n].astype(np.float32), "action": actions[frames[0]:].astype(np.float32),
                    "task": r["task"]}
            for k in RGB:
                img = npz[k]
                check(img.shape == (stored, 224, 224, 3) and img.dtype == np.uint8, f"相机数据不符 {path}")
                demo[k] = img[:n].copy()
            if frames[0] == 0:
                start = hashlib.sha256(b"".join(demo[k][0].tobytes() for k in (*RGB, STATE))).hexdigest()
                check(initial.setdefault(r["start"], start) == start, f"相同初态图像或关节不一致 {path}")
            for i, frame in enumerate(frames):
                check(np.array_equal(demo["action"][4*i:4*i+50], actions[frame:frame+50]),
                      f"动作与观测错位 {path}")
                pools[name].append((e, i))
        demos.append(demo)
    check(all(pools.values()), "八项任务必须全部保留。")
    states = np.concatenate([d[STATE] for d in demos])
    stats = {STATE: dict(q01=np.quantile(states, .01, axis=0).tolist(),
                         q99=np.quantile(states, .99, axis=0).tolist(),
                         mean=states.mean(0).tolist(), std=states.std(0).tolist(),
                         min=states.min(0).tolist(), max=states.max(0).tolist())}
    return rows, demos, pools, stats


def plan_for(data):
    rows, demos, pools, _ = data
    rng, focus_rng = random.Random(SEED), random.Random(SEED + 1)
    # Keep a separate unweighted stream so the shared trainer can verify its RNG
    # at each update, including the first update after restoring a checkpoint.
    remaining = {name: [] for name in pools}
    groups, queues, counts = {}, {}, {}
    for name, pool in pools.items():
        buckets = {k: [] for k in ("full", "approach", "recovery", "close", "open", "withdrawal")}
        for e, i in pool:
            if rows[e]["kind"] in ("recovery", "withdrawal"):
                buckets[rows[e]["kind"]].append((e, i))
                continue
            t = 4*i
            jaw = demos[e]["action"][:, 5]
            c = int(jaw.argmin())
            r = c + int(np.flatnonzero(jaw[c:] >= jaw[c]+.02)[0])
            buckets["full"].append((e, i))
            if t <= 20:
                buckets["approach"].append((e, i))
            if t <= c < t+10:
                buckets["close"].append((e, i))
            if t <= r < t+10:
                buckets["open"].append((e, i))
        check(all(buckets[k] for k in ("full", "approach", "close", "open")), f"{name} 缺少关键动作")
        groups[name] = buckets
        counts[name] = Counter()

    baseline, weighted = [], []
    cycle = ["full", "approach", "full", "recovery", "full", "close", "full", "open"]
    cycle += ["withdrawal"] + cycle[1:]
    for step in range(STEPS):
        original, actual = [], []
        for j, (name, pool) in enumerate(pools.items()):
            if not remaining[name]:
                remaining[name] = rng.sample(pool, len(pool))
            original.append(list(remaining[name].pop()))
            which = cycle[(step+j) % len(cycle)]
            if which == "withdrawal" and not groups[name][which]:
                which = "full"
            if which == "recovery" and len(groups[name][which]) < 4:
                # One or zero valid perturbations should not dominate one task.
                which = "full" if (step//8) % 4 or not groups[name][which] else "recovery"
            queue = queues.setdefault((name, which), [])
            if not queue:
                queue.extend(groups[name][which])
                focus_rng.shuffle(queue)
            actual.append(list(queue.pop()))
            counts[name][which] += 1
        baseline.append(original)
        weighted.append(actual)
    for j, (name, pool) in enumerate(pools.items()):
        check({tuple(b[j]) for b in weighted} == set(pool), f"{name} 窗口未全部覆盖")
    check(digest(weighted) == PLAN_SHA, f"本机生成的采样顺序与第 11 轮配方不符。{digest(weighted)}")
    return dict(study=11, baseline=baseline, weighted=weighted, sampling=SAMPLING, counts=counts,
                development=DEV, baseline_sha256=digest(baseline), plan_sha256=digest(weighted))


def recipe_for(recipe, args, cfg):
    options = recipe_options(cfg, args.training_config)
    check(recipe["mode"] == "dual" and recipe["steps"] == STEPS and
          recipe["micro"] == PROFILES.get(args.profile) and
          args.training_config["profile"] in ("auto", args.profile) and
          recipe["params"] == 1795072 and args.train_seed == SEED and args.targets == TARGETS and
          args.parent == {"file": PARENT.as_posix(), "sha256": PARENT_SHA} and
          args.plan_sha == PLAN_SHA == digest(args.plan["weighted"]) and args.plan["sampling"] == SAMPLING and
          args.plan["development"] == DEV and cfg.chunk_size == 50 and cfg.num_inference_steps == 10 and
          cfg.use_relative_actions and cfg.relative_exclude_joints == ["gripper"] and
          cfg.action_feature_names == NAMES and cfg.freeze_vision_encoder,
          "第 11 轮模型或训练参数发生变化。")
    check(recipe["sources"] == json.loads(INDEX.read_bytes())["episodes"] and file_hash(INDEX) == INDEX_SHA,
          "训练过程中数据索引发生变化。")
    return dict(recipe, base="models/pi05_base", seed=SEED, study=11, parent=args.parent, profile=args.profile,
                optimizer_reset=True, index_sha256=INDEX_SHA, peft_targets=TARGETS, r=16, lora_alpha=32,
                relative=True, action_feature_names=NAMES, relative_exclude_joints=["gripper"],
                plan_sha256=args.plan_sha, sampling=SAMPLING, development=DEV, expanded=True,
                baseline_sha256=args.plan["baseline_sha256"], sample_counts=args.plan["counts"], **options)


def checked_data(cfg):
    data = load_data()
    rows, demos, pools, _ = data
    stats, count = relative_stats(cfg, data)
    ids = [pair for pool in pools.values() for pair in pool]
    check(len(ids) == count, "发现尾部填充。")
    data = (rows, demos, pools, stats)
    plan = plan_for(data)
    pre, post = make_pi05_pre_post_processors(cfg, stats)
    maximum = 0.
    lo, hi = [torch.tensor(stats["action"][k], dtype=torch.float32) for k in ("q01", "q99")]
    for j in range(0, len(ids), 16):
        raw = make_batch(demos, ids[j:j+16], cfg)
        cmd = raw["action"].clone()
        expected = cmd.clone()
        expected[:, :, :5] -= raw[STATE][:, None, :5]
        batch = pre(raw)
        norm = batch["action"].clone()
        check(torch.allclose(norm, 2*(expected-lo)/(hi-lo)-1, rtol=1e-4, atol=1e-5),
              "五轴相对动作或夹爪绝对开度不一致。")
        maximum = max(maximum, float((post(norm)-cmd).abs().max()))
    check(maximum < 1e-5, "动作还原误差过大。")
    raw = make_batch(demos, plan["weighted"][0], cfg)
    check(raw["task"] == [prompt(k) for k in ENGLISH], "英文任务顺序错误。")
    encoded = pre(raw)[OBS_LANGUAGE_TOKENS].tolist()
    check(len(set(map(tuple, encoded))) == 8, "实际任务编码未区分八项指令。")
    audit = dict(episodes=len(rows), by_task=Counter(s["object"] for s in rows),
                 recoveries=Counter(s["object"] for s in rows if s["kind"] == "recovery"),
                 withdrawals=Counter(s["object"] for s in rows if s["kind"] == "withdrawal"),
                 windows=count, max_roundtrip_rad=maximum, index_sha256=INDEX_SHA,
                 stats_sha256=digest(stats), plan_sha256=plan["plan_sha256"],
                 sample_counts=plan["counts"], development=DEV)
    return data, plan, audit
