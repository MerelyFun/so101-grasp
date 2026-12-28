"""Local and portable PI05 training entry. Run through tools/study11.sh."""
import argparse
import gc
import json
import math
from pathlib import Path
import signal
import sys
from time import time_ns, monotonic
from types import SimpleNamespace
import study_11_progress as monitor
from study_11_config import apply_optimizer, check_recipe, profiles

CONFIG = monitor.CONFIG
MODEL = monitor.MODEL
OUTPUT = monitor.OUTPUT
DONE = OUTPUT/"done.json"


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def status():
    # Intentionally needs no virtual environment, GPU or network.
    finished, log = MODEL/"finished.json", MODEL/"training.jsonl"
    if DONE.exists() and finished.exists():
        result = read(DONE)
        print("第 11 轮训练和开发评测已完成。再次打开不会重复训练。")
        for name, row in result["totals"].items():
            print(f"第 {name} 轮仿真开发集持续抓起 {row['strict_grasp']}/32，"
                  f"完整入盘 {row['strict_placement']}/32，误碰 {row['wrong_contact']}/32。")
        print(result["assessment"])
        print("逐项结果", result["report"])
    elif monitor.status():
        return
    elif finished.exists():
        print("训练已完成。按原配置再次确认后，只会继续未完成的仿真开发评测。")
    elif log.exists() and log.stat().st_size:
        for line in reversed(log.read_bytes().splitlines()):
            try:
                progress(json.loads(line))
                break
            except (ValueError, KeyError):
                continue
        print("显示的是最近日志。按原配置再次确认后，程序会核对完整断点。")
    else:
        print("此配置尚无已记录的训练步。请在训练面板确认配置后启动。" if monitor.SUFFIX else
              "第 11 轮尚无已记录的训练步。双击 一键训练.cmd 并按 Y 可启动。")


def progress(row):
    step = row["step"]
    left = max(0, round((2048-step)*row["seconds"]/step/60))
    print(f"训练 {step:4d}/2048  {step/2048:5.1%}   损失 {row['loss']:.5f}   "
          f"预计还需 {left} 分钟（不含评测）", flush=True)


def validate_saved(data, plan, control=None):
    import torch
    from safetensors.torch import load_file
    from study_11_data import (INDEX_SHA, PARENT, PARENT_SHA, SEED, STEPS, TARGETS,
                               SAMPLING, check, DEV, PROFILES)
    if not MODEL.exists():
        check(not OUTPUT.exists(), "已有同名评测目录但没有训练记录，已停止以保护文件。")
        return "fresh"
    resume = MODEL/"expert-resume.pt"
    finished = MODEL/"finished.json"
    if not resume.exists():
        # Only a failed initialization of this specific run may be archived.
        check(not finished.exists() and not OUTPUT.exists() and
              {p.name for p in MODEL.iterdir() if not p.name.startswith(".expert-")} <=
              {"recipe.json", "recipe.tmp", "training.jsonl", "step-1.safetensors"}, "缺少断点，已保护原目录。")
        if (MODEL/"recipe.json").exists():
            check(read(MODEL/"recipe.json").get("index_sha256") == INDEX_SHA, "数据集不符，拒绝覆盖。")
        return "uninitialized"
    recipe = read(MODEL/"recipe.json")
    check_recipe(recipe, CONFIG)
    check(recipe.get("profile") in PROFILES, "断点缺少设备配置，请使用对应的训练版本。")
    expected = dict(study=11, mode="dual", steps=STEPS, seed=SEED, micro=PROFILES[recipe["profile"]], batch=8,
                    stats=data[3], sources=data[0], index_sha256=INDEX_SHA, peft_targets=TARGETS,
                    parent=dict(file=str(PARENT), sha256=PARENT_SHA), optimizer_reset=True,
                    plan_sha256=plan["plan_sha256"], sampling=SAMPLING, development=DEV)
    check(all(recipe.get(k) == v for k, v in expected.items()), "断点的模型、数据或采样方案与原配方不同。")
    state = torch.load(resume, map_location="cpu", weights_only=True)
    step = state["step"]
    opt = state["optimizer"]["state"]
    check(type(step) is int and 1 <= step <= STEPS and
          len(state["weights"]) == len(opt) == 104 and all(int(o["step"]) == step for o in opt.values())
          and state["scheduler"]["last_epoch"] == step and state["cuda"] is not None and
          state["cpu"] is not None and state["rng"] and state["remaining"] is not None,
          "断点不完整或优化器步数不一致。")
    lines = (MODEL/"training.jsonl").read_bytes().splitlines()
    check(len(lines) >= step, "训练日志短于断点。")
    for i, line in enumerate(lines[:step]):
        row = json.loads(line)
        check(row["step"] == i+1 and row["ids"] == plan["weighted"][i] and math.isfinite(row["loss"])
              and row["tasks"] == [data[0][e]["task"] for e, _ in row["ids"]], "训练日志与实际采样不符。")
    if finished.exists() or step == STEPS:
        weights = load_file(str(MODEL/f"step-{STEPS}.safetensors"))
        check(step == STEPS and weights.keys() == state["weights"].keys() and
              all(torch.equal(v, weights[k]) for k, v in state["weights"].items()), "最终权重与断点不同。")
    print(f"已验证第 {step} 步完整断点。")
    if control:
        control.start(MODEL, step, "setup", f"已核对第 {step} 步完整断点")
    if finished.exists():
        mark = read(finished)
        check(mark["step"] == step and mark["plan_sha256"] == plan["plan_sha256"], "训练完成记录不符。")
        return "evaluate"
    return "resume"


def prepare(control=None):
    from study_06 import native
    from study_11_data import PARENT, PARENT_SHA, check, checked_data, file_hash
    import pi05_snacks_pilot as sim
    from official_run import read_data
    check(file_hash(PARENT) == PARENT_SHA, "第 08 轮起始权重无效。")
    reference()
    # run_screen uses seven of the original matched examples during training.
    read_data(Path("outputs/native-bowl-03/index.json"))
    cfg = native.configuration("cpu")
    cfg.chunk_size = cfg.n_action_steps = 50
    apply_optimizer(cfg, CONFIG)
    optimizer, schedule = cfg.get_optimizer_preset(), cfg.get_scheduler_preset()
    check(optimizer.lr == schedule.peak_lr == CONFIG["lr"] and schedule.decay_lr == CONFIG["decay_lr"]
          and optimizer.weight_decay == CONFIG["weight_decay"] and optimizer.grad_clip_norm == CONFIG["grad_clip"],
          "本机 LeRobot 优化器或调度器未应用所选超参数。")
    print(f"训练配置 {MODEL.name}", json.dumps(CONFIG), flush=True)
    data, plan, audit = checked_data(cfg)
    scene = sim.build_model(sim.SOFT_SCENE, "tray")
    env = sim.SnackPolicyEnv(scene, sim.mj.MjData(scene), None)
    starts = [sim.reset(env, plan["development"]["scene_seed"], swap) for swap in (False, True)]
    check(len(set(starts)) == 2 and not set(starts).intersection(r["start"] for r in data[0]),
          "开发布局与训练布局重合。")
    audit.update(development_starts=starts)
    mode = validate_saved(data, plan, control)
    print(f"示范 {audit['episodes']} 条，其中纠偏 {sum(audit['recoveries'].values())} 条。"
          f"全部 {audit['windows']} 个窗口通过动作核验。开发集初态无重合。", flush=True)
    return data, plan, audit, mode


def configure(cfg):
    from study_relative_check import NAMES
    apply_optimizer(cfg, CONFIG)
    cfg.use_relative_actions = True
    cfg.action_feature_names = NAMES.copy()
    cfg.relative_exclude_joints = ["gripper"]
    cfg.validate_features()


def fit(data, plan, resume, profile="split4", *, probe=False):
    import torch
    from safetensors.torch import load_file
    from official_study import active, train
    from study_04 import screen
    from study_06 import dual_load
    from study_11_data import STEPS, SEED, PARENT, PARENT_SHA, TARGETS, PROFILES, check
    from functools import partial
    torch.manual_seed(50001)
    cfg, policy = dual_load(resident_vision=True, full_resident=profile.startswith("resident"))
    configure(cfg)
    if not resume:
        weights, params = load_file(str(PARENT)), active(policy)
        check(weights.keys() == params.keys(), "起始参数不匹配。")
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(weights[k])
                check(torch.equal(v.cpu(), weights[k]), "起始权重加载失败。")
    args = SimpleNamespace(model=MODEL, resume=resume, mode="dual", steps=STEPS, micro=PROFILES[profile],
        profile=profile, probe=probe, training_config=CONFIG,
        plan=plan, plan_sha=plan["plan_sha256"], relative=True, expanded=True, targets=TARGETS,
        screen=partial(screen, callback=lambda: None), output=OUTPUT, train_seed=SEED,
        parent=dict(file=str(PARENT), sha256=PARENT_SHA), progress=progress)
    train(args, cfg, policy, data)
    if probe:
        policy.zero_grad(set_to_none=True)
        from official_run import make_batch, make_pi05_pre_post_processors
        from study_screen_04 import _evaluation
        pre, post = make_pi05_pre_post_processors(cfg, data[3])
        raw = make_batch(data[1], plan["weighted"][0], cfg)
        del raw["action"]
        with _evaluation(policy), torch.no_grad():
            cmd = post(policy.predict_action_chunk(pre(raw)))
            check(tuple(cmd.shape) == (8,50,6) and torch.isfinite(cmd).all(), "首批动作推理未通过。")
        with torch.no_grad():
            check(all(torch.equal(v.cpu(),weights[k]) for k,v in params.items()), "自检期间权重发生改变。")
        return args, cfg, policy


def choose_profile(choices, trial):
    import torch
    for name in choices:
        try:
            return name, trial(name)
        except torch.cuda.OutOfMemoryError:
            print(f"{name} 预检显存不足。未更新权重。", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    raise RuntimeError("显存不足。请释放显存后重试，续训需沿用原断点配置。")


def device_probe(data, plan, resume):
    import torch
    from importlib.metadata import version
    from study_11_data import PROFILES
    free, total = torch.cuda.mem_get_info()
    requested = check_recipe(read(MODEL/"recipe.json"), CONFIG) if resume else CONFIG["profile"]
    choices = profiles(free/2**30, requested)
    def trial(profile):
        print(f"首批自检 {profile}，微批 {PROFILES[profile]}，每次更新共 8 个样本。", flush=True)
        torch.cuda.reset_peak_memory_stats()
        return fit(data, plan, False, profile, probe=True)
    started = monotonic()
    profile, bundle = choose_profile(choices, trial)
    torch.cuda.synchronize()
    report = dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
        total_mib=total//2**20, free_before_mib=free//2**20, peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20, profile=profile, micro=PROFILES[profile],
        batch=8, cuda=torch.version.cuda, seconds=round(monotonic()-started,2),
        versions={k:version(k) for k in ("torch","torchvision","lerobot","peft","transformers","mujoco")},
        checked_gradients=104, prediction=[8,50,6], parent_unchanged=True)
    print("GPU 自检通过", json.dumps(report,ensure_ascii=False), flush=True)
    return bundle, report


def reference():
    from official_run import file_hash, check
    base = Path("models/study-reference-09")
    if not (base/"step-2048.safetensors").exists():
        base = Path("models/study-dual-09")
    source = Path("outputs/study-relative-fruits-05/report.json")
    check(file_hash(base/"step-2048.safetensors")=="c3964dd6a1bb6db435c434ce63e6154c7037167a1469d086f2fa7ff3fbf2be0d"
          and file_hash(source)=="9107a74831e19812a619770a810ffc8b3e0761c5c89c62c05a581e7d40c30902",
          "第 09 轮配对评测权重或归一化统计不符。")
    return base, read(source)["stats"]


def paired_summary(reports, starts):
    from official_run import check
    fields = ("target_contact", "target_pinched", "strict_grasp", "strict_placement",
              "wrong_contact", "wrong_grasp", "damage", "warning")
    check(len(starts["09"]) == len(starts["11"]) == 32 and starts["09"] == starts["11"],
          "两版的初始状态、相机、任务或噪声条件不匹配。")
    rows, totals = {}, {}
    for version in ("09","11"):
        report = reports[version]
        rows[version] = {r["name"]: r for r in report["scores"]}
        check(report["complete"] and len(rows[version])==8 and all(r["count"]==4 for r in report["scores"]),
              "任一版本不足八项各四局，不能比较。")
        totals[version] = {f:sum(r[f] for r in report["scores"]) for f in fields}
    check(rows["09"].keys()==rows["11"].keys(), "评测任务不同。")
    delta = {obj:{f:rows["11"][obj][f]-old[f] for f in fields} for obj,old in rows["09"].items()}
    changes = {f:totals["11"][f]-totals["09"][f] for f in fields}
    if any(changes[k]>0 for k in ("wrong_grasp","damage","warning","wrong_contact")):
        note="误碰、误抬、破损或仿真警告有增加，请先检查失败录像。"
    elif changes["strict_grasp"]>0 and changes["strict_placement"]>=0:
        note="本组持续抓起增加，完整入盘未下降。仅为开发集观察，仍需独立验收。"
    else:
        note="本组尚未同时满足抓起增加、完整入盘不下降，建议先检查逐项差异。"
    return dict(count_per_version=32, totals=totals, delta_11_minus_09=delta,
                total_change=changes, assessment=note, scores=rows,
                sources={v:r["source"] for v,r in reports.items()})


def evaluate_last(stats, audit, control=None):
    import torch
    from official_run import file_hash, make_pi05_pre_post_processors, check
    from study_04 import evaluate
    from study_06 import dual_load
    from study_11_data import DEV, STEPS, digest
    from study_rank_05 import rank
    torch.manual_seed(50001)
    profile = read(MODEL/"recipe.json")["profile"]
    cfg, policy = dual_load(resident_vision=False, full_resident=profile.startswith("resident"))
    configure(cfg)
    conditions = [(s, swap) for s in DEV["noise_seeds"] for swap in (False, True)]
    reports, starts = {}, {}
    for name, (model, norm) in (("11", (MODEL, stats)), ("09", reference())):
        if control:
            control.stage("eval", f"第 {name} 轮 · 正在核对评测条件和首段动作", version=name)
        print(f"第 {name} 轮末步权重，正在评测 32 局。", flush=True)
        folder = OUTPUT/(f"dev-{STEPS}" if name=="11" else f"reference-09-{STEPS}")
        folder.mkdir(exist_ok=True)
        inputs = dict(stats_sha256=digest(norm), checkpoint=file_hash(model/f"step-{STEPS}.safetensors"),
                      profile=profile, development=DEV)
        if (folder/"inputs.json").exists():
            check(read(folder/"inputs.json")==inputs, "评测条件改变，保留旧结果并停止。")
        else:
            check(not (folder/"source.json").exists(), "缺少原始评测配置，拒绝合并不同实验。")
            atomic(folder/"inputs.json",inputs)
        pre, post = make_pi05_pre_post_processors(cfg,norm)
        evaluate(policy, pre, post, model, STEPS, folder, conditions, callback=lambda: None,
                 scene_seed=DEV["scene_seed"], **({"control":control} if control else {}))
        report = rank(folder, **DEV)
        starts[name] = []
        for seed, swap in conditions:
            dest=folder/f"noise-{seed}-{'swap' if swap else 'original'}"
            raw=read(dest/"report.json")
            for t in raw["trials"]:
                check(t["start"]==audit["development_starts"][int(swap)] and
                      all((dest/t[key]).stat().st_size>0 for key in ("actions","video")),
                      "评测初态或录像文件不完整。")
                starts[name].append((seed,swap,t["start"],t["camera_hash"],t["task"]))
        report.update(development=DEV,stats_sha256=inputs["stats_sha256"])
        atomic(folder/"development.json",report)
        reports[name]=report
    result=paired_summary(reports,starts)
    result.update(development=DEV, profile=profile,
                  stats_sha256={v:r["stats_sha256"] for v,r in reports.items()})
    path=OUTPUT/"comparison.json"
    atomic(path,result)
    atomic(DONE,dict(totals=result["totals"],assessment=result["assessment"],report=str(path),
                     report_sha256=file_hash(path)))
    if control:
        control.publish(phase="done", hint=result["assessment"], evaluated=64, totals=result["totals"])
    status()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["status", "pause", "check", "probe", "train"])
    cmd = ap.parse_args().command
    if cmd == "status":
        return status()
    if cmd == "pause":
        return monitor.pause()
    if cmd == "train" and DONE.exists() and (MODEL/"finished.json").exists():
        return status()
    control = None
    if cmd == "train":
        control = monitor.Controller()
        control.stage("setup", "正在核对示范、动作和完整断点")
    print("正在读取训练数据和官方处理器，检查双相机、英文指令、关节及动作。", flush=True)
    data, plan, audit, mode = prepare(control)
    if cmd == "check":
        print(json.dumps(audit, ensure_ascii=False))
        print("CPU 预检通过。未训练、未调用显卡。")
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA 显卡。")
    if cmd == "probe":
        device_probe(data,plan,mode in ("resume","evaluate"))
        print("自检完成，未执行优化器更新。")
        return
    device_path = Path(f"{OUTPUT}-device.json")
    if mode == "uninitialized":
        archive = MODEL.with_name(f"{MODEL.name}-before-first-checkpoint-{time_ns()}")
        MODEL.rename(archive)
        print("已保留首次断点之前的中断记录", archive)
    if mode != "evaluate":
        print("从完整断点恢复。" if mode == "resume" else "从第 08 轮权重开始第 11 轮。", flush=True)
        from official_study import train
        control.stage("probe", "正在检查显存、首批梯度和动作预测", gpu=torch.cuda.get_device_name())
        (args,cfg,policy), device = device_probe(data,plan,mode=="resume")
        atomic(device_path,device)
        control.stage("probe", "首批自检通过，正在准备优化器", micro=device["micro"], profile=device["profile"],
                      total_mib=device["total_mib"], peak_mib=device["peak_allocated_mib"])
        args.resume, args.probe, args.control = mode=="resume", False, control
        signal.signal(signal.SIGINT, control.interrupt)
        train(args,cfg,policy,data)
        del args, cfg, policy
        if validate_saved(data, plan) != "evaluate":
            raise RuntimeError("还没有完整的末步权重。请再次启动以继续训练。")
    else:
        profile = check_recipe(read(MODEL/"recipe.json"), CONFIG)
        profiles(torch.cuda.mem_get_info()[0]/2**30, profile)
        if device_path.is_file():
            device = read(device_path)
            control.publish(gpu=device["gpu"], micro=device["micro"], profile=profile, total_mib=device["total_mib"])
    signal.signal(signal.SIGINT, control.interrupt)
    control.stage("eval", "训练已完成，正在准备新旧模型配对评测", eta=0)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic(OUTPUT/"data-audit.json", audit)
    stats = data[3]
    del data, plan
    gc.collect()
    torch.cuda.empty_cache()
    print("训练完成。开始两组各 32 局配对仿真，不使用独立验收组。", flush=True)
    evaluate_last(stats, audit, control)


if __name__ == "__main__":
    try:
        main()
    except monitor.Paused:
        pass
    except KeyboardInterrupt:
        print("已中断。按原配置再次确认后，将从最近的完整断点继续。")
        sys.exit(130)
    except FileNotFoundError as exc:
        sys.exit(f"缺少文件 {exc.filename}，请确认已完整解压并保留目录结构。")
