"""Controlled PI05 comparison with study-09. Only training-window frequency changes."""
import argparse
from collections import Counter
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from official_study import active, train
from official_run import check, file_hash, make_pi05_pre_post_processors, read_data, save, torch
from study_04 import evaluate, screen
from study_06 import TARGETS, dual_load, native, relative_stats
from study_08 import FRUIT, plan_for
from study_rank_05 import rank

MODEL = Path("models/study-dual-10")
OUTPUT = Path("outputs/study-10")
REFERENCE = Path("models/study-reference-09")
PARENT = Path("models/study-dual-08/step-2048.safetensors")
PARENT_SHA = "377ee9a9b1c6768c605dcafd3a4da3240f57e64730da26744a4e3bfed8159c51"
REFERENCE_SHA = {
    256: "39f37c9ef883c4e00d2392e8c63dbb1b1e060d84ae545cbf5a1746079a6dfce3",
    512: "79d9737e6b08fad0e085575001ba0dc9a5e624ce865fafeedcbeaed05d4ad68a",
    1024: "237b4434573ac4a1c939d35c7d6777bb82c6342c4f2d7356a3cfa7b52b2f6750",
    2048: "c3964dd6a1bb6db435c434ce63e6154c7037167a1469d086f2fa7ff3fbf2be0d",
}
SEED = 50002
BASELINE = "b2bc355f6e45a7bba0f29f08258ce1efc326b9f6d80f5d55b5ec7ea5de24db71"
WEIGHTED = "424cac9318cfc9f0d5e93dcdb34628c4b065ca7e37a7a9b70e93cb16437cf41f"
SAMPLING = "close_window_v1"
DEV = dict(scene_seed=61010, noise_seeds=[201, 202])


def sampling_plan(data):
    rows, demos, pools, _ = data
    plan, original = plan_for(pools, SEED)
    check(original == BASELINE and len(rows) == 47, "Study-09 baseline changed")
    check(DEV["scene_seed"] not in {r["seed"] for r in rows}, "Development seed in training")
    # All times are action frames (20 Hz). Only every fourth frame has an observation.
    close, donors = {}, set()
    for e, demo in enumerate(demos):
        jaw = demo["action"][:, 5]
        c = int(jaw.argmin())
        opened = np.flatnonzero(jaw[c:] >= jaw[c] + 0.02)
        check(len(opened) > 0, "Missing reopening")
        r = c + int(opened[0])
        full = range(0, len(jaw) - 50 + 1, 4)
        close[e] = [t // 4 for t in full if c - 14 <= t <= c + 10]
        check(len(close[e]) == 6 and min(close[e]) > 0, "Unexpected closure windows")
        donors.update((e, t // 4) for t in full if c + 10 < t and t + 9 < r)

    # plan_for shares both lists. Keep the original for the per-update RNG check.
    baseline = plan["baseline"]
    weighted = deepcopy(baseline)
    seen, replaced = Counter(), Counter()
    for step, batch in enumerate(weighted, 1):
        for pair in batch:
            e, i = pair
            seen[e, i] += 1
            if ((e, i) in donors and seen[e, i] >= 3 and seen[e, i] % 2
                    and all(seen[e, k] for k in close[e])):
                pair[1] = close[e][replaced[e] % len(close[e])]
                replaced[e] += 1
        if step in REFERENCE_SHA:
            counts = Counter(tuple(pair) for b in weighted[:step] for pair in b)
            check(counts.keys() == seen.keys(), "Window coverage changed")
            bag = list(pools).index("chips_bag")
            def frequency(batches):
                return sum(b[bag][1] in close[b[bag][0]] for b in batches[:step])
            print("Step", step, "bag closure samples", frequency(baseline), "->", frequency(weighted))
    digest = hashlib.sha256(json.dumps(weighted).encode()).hexdigest()
    print("Reassigned", sum(replaced.values()), "of 16384 samples. Plan", digest, flush=True)
    check(len(counts) == 1786 and min(counts.values()) >= 2, "Insufficient coverage")
    check(sum(replaced.values()) == 1771 and digest == WEIGHTED, "Unexpected sampling plan")
    plan.update(weighted=weighted, sampling=SAMPLING, baseline_sha256=original, development=DEV)
    return plan


def verify_recipe(data, stats, plan, resume):
    recipe = json.loads((MODEL / "recipe.json").read_text())
    expected = dict(plan_sha256=WEIGHTED, baseline_sha256=BASELINE, sampling=SAMPLING,
                    seed=SEED, optimizer_reset=True, stats=stats, sources=data[0], peft_targets=TARGETS,
                    parent=dict(file=str(PARENT), sha256=PARENT_SHA), development=DEV)
    check(all(recipe.get(k) == v for k, v in expected.items()), "Study-10 recipe mismatch")
    if resume:
        state = torch.load(MODEL / "expert-resume.pt", map_location="cpu", weights_only=True)
        step = state["step"]
        log = (MODEL / "training.jsonl").read_bytes().splitlines()
        check(1 <= step <= 2048 and len(log) >= step and
              len(state["weights"]) == len(state["optimizer"]["state"]) == 104,
              "Incomplete checkpoint")
        for j, line in enumerate(log[:step]):
            row = json.loads(line)
            check(row["step"] == j + 1 and row["ids"] == plan["weighted"][j], "Log or plan mismatch")
        print("Verified study-10 resume step", step, flush=True)


def compare(cfg, policy, stats, step, output):
    check(file_hash(REFERENCE / f"step-{step}.safetensors") == REFERENCE_SHA[step],
          "Study-09 reference changed")
    output.mkdir(parents=True, exist_ok=False)
    conditions = [(s, swap) for s in DEV["noise_seeds"] for swap in (False, True)]
    pre, post = make_pi05_pre_post_processors(cfg, stats)
    reports = {}
    for name, model in (("09", REFERENCE), ("10", MODEL)):
        folder = output / name
        evaluate(policy, pre, post, model, step, folder, conditions,
                 callback=lambda: None, scene_seed=DEV["scene_seed"])
        report = rank(folder, **DEV)
        check(report["complete"], "Incomplete development report")
        report.update(development=DEV)
        save(folder / "development.json", report)
        reports[name] = {row["name"]: row for row in report["scores"]}
    # Compare identical physical starts. Diagnostics never feed back into controller inputs.
    forecasts = {name: [] for name in reports}
    for seed, swap in conditions:
        tag = f"noise-{seed}-{'swap' if swap else 'original'}"
        starts = []
        for name in reports:
            folder = output / name / tag
            trials = json.loads((folder / "report.json").read_text())["trials"]
            starts.append([(r["start"], r["camera_hash"], r["task"]) for r in trials])
            bag = next(r for r in trials if r["target"] == "chips_bag")
            with np.load(folder / bag["actions"]) as rollout:
                pred = rollout["predicted"]
                forecasts[name].append([float(pred[k, 40 - 10*k, 5]) for k in range(5)])
        check(starts[0] == starts[1], "Unpaired development trials")
    fields = ("target_contact", "target_pinched", "strict_grasp", "strict_placement",
              "wrong_contact", "wrong_grasp", "damage", "warning")
    delta = {obj: {k: reports["10"][obj][k] - row[k] for k in fields}
             for obj, row in reports["09"].items()}
    save(output / "comparison.json", dict(step=step, development=DEV, scores=reports,
         delta_10_minus_09=delta, bag_frame40_jaw_rad=forecasts))
    print("Study 10 minus 09", delta, flush=True)
    print(output / "comparison.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["check", "probe", "start", "resume", "eval"])
    ap.add_argument("--step", type=int, choices=tuple(REFERENCE_SHA))
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.phase == "eval":
        if not args.step or not args.output or args.output.exists():
            ap.error("Use eval --step STEP --output NEW_DIRECTORY")
        check((MODEL / f"step-{args.step}.safetensors").is_file(), "Missing study-10 weights")
    elif args.step or args.output:
        ap.error("Only eval accepts --step and --output")
    if args.phase == "start":
        check(not MODEL.exists() and not OUTPUT.exists(), "Need fresh study-10 directories")
    resume = args.phase == "resume"
    if resume:
        check((MODEL / "expert-resume.pt").is_file() and not (MODEL / "finished.json").exists(),
              "Missing checkpoint or finished")
    check(file_hash(PARENT) == PARENT_SHA, "Parent changed")
    check(file_hash(FRUIT) == "73254b19076eb91977006d3cd18bea1359e2f31c72baab217520005b60005397",
          "Fruit manifest changed")
    data = read_data(Path("outputs/native-bowl-03/index.json"), fruit_index=FRUIT)
    plan = sampling_plan(data)
    torch.manual_seed(50001)
    if args.phase == "check":
        cfg = native.configuration("cpu")
        cfg.chunk_size = cfg.n_action_steps = 50
    else:
        check(torch.cuda.is_available(), "CUDA required")
        cfg, policy = dual_load(resident_vision=args.phase != "eval")
    stats, count = relative_stats(cfg, data)
    check(count == 1222 and stats == json.loads(Path("outputs/study-relative-fruits-05/report.json")
                                               .read_text())["stats"], "Wrong normalization")
    if resume or args.phase == "eval" or (args.phase == "check" and MODEL.exists()):
        verify_recipe(data, stats, plan, resume or args.phase == "check")
    if args.phase == "check":
        print("Study-10 inputs OK. 47 demonstrations, 1786 observations, 1222 full windows.")
        return
    if args.phase == "eval":
        compare(cfg, policy, stats, args.step, args.output)
        return
    from safetensors.torch import load_file
    weights = load_file(str(PARENT))
    params = active(policy)
    check(params.keys() == weights.keys(), "Parent mismatch")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])
            check(torch.equal(p.cpu(), weights[name]), "Warm start failed")
    print("Warm start verified", PARENT_SHA, flush=True)
    opts = SimpleNamespace(model=MODEL, resume=resume, mode="dual", steps=2048, micro=4,
        plan=plan, plan_sha=WEIGHTED, relative=True, expanded=True, targets=TARGETS,
        screen=partial(screen, callback=lambda: None), output=OUTPUT, train_seed=SEED,
        parent=dict(file=str(PARENT), sha256=PARENT_SHA), probe=args.phase == "probe")
    train(opts, cfg, policy, (*data[:3], stats))


if __name__ == "__main__":
    main()
