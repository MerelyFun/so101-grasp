"""Evaluate Pi05 instruction-conditioned fruit placement with stage feedback."""

import argparse
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
# Initialize LeRobot's Torch dependencies before MuJoCo's OSMesa backend in WSL.
from lerobot.policies.utils import prepare_observation_for_inference
import mujoco

from pi05_snacks_data import (
    SNACK_ACTION_ROWS,
    SNACK_OBJECTS,
    SNACK_SCENE,
    SNACK_SECONDS,
    SNACK_SETTLE_S,
    SNACK_STAGES,
    SnackPolicyEnv,
    snack_instruction,
)
from pi05_sort import load_pi05, pickup_noise, pickup_sampling_settings
from smolvla_data import IMAGE_KEY, JOINTS, PROJECT, STATE_KEY
from smolvla_eval import OUTPUTS, VIDEO_FRAME_STRIDE, TrialVideo


DEFAULT_SNACK_ADAPTER = PROJECT / "models" / "so101_pi05_snacks" / "adapter.safetensors"
LIFT_STAGE = SNACK_STAGES.index("lift")
GRIP_HOLD_STAGES = frozenset(("lift", "carry", "lower"))


def make_snack_predictor(policy, preprocessor, postprocessor, device, sampler_steps, noise_seed, *, attempt=0):
    """Select the waypoint for this stage from a newly sampled action chunk."""
    device = torch.device(device)
    noise = pickup_noise(policy.config, noise_seed, device)
    grasp_noise = noise
    if attempt:
        # Explore a slightly different grasp. Carry and release use the trained sampler.
        variation = pickup_noise(policy.config, noise_seed + attempt, device)
        grasp_noise = noise + min(0.035 * attempt, 0.10) * variation

    @torch.inference_mode()
    def predict(observation, object_name, stage_index):
        inputs = prepare_observation_for_inference(
            dict(observation), device, task=snack_instruction(object_name, stage_index),
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            stage_noise = grasp_noise if stage_index <= LIFT_STAGE else noise
            chunk = policy.predict_action_chunk(preprocessor(inputs), noise=stage_noise, num_steps=sampler_steps)
        targets = postprocessor(chunk.float()).squeeze(0).cpu().numpy()
        if targets.shape != (policy.config.chunk_size, len(JOINTS)) or not np.isfinite(targets).all():
            raise ValueError(f"Invalid Pi05 action chunk for {object_name}/{SNACK_STAGES[stage_index]}: {targets.shape}")
        return targets[SNACK_ACTION_ROWS[stage_index]]

    return predict


def measure_snack_result(env, object_name):
    placements = {name: env.measure_placement(name) for name in SNACK_OBJECTS}
    target_placed = placements[object_name]["placed"]
    wrong_object_placed = any(placement["placed"] for name, placement in placements.items() if name != object_name)
    return {
        "success": bool(target_placed and not wrong_object_placed),
        "target_placed": bool(target_placed),
        "wrong_object_placed": bool(wrong_object_placed),
        "placements": placements,
    }


def rollout_snacks(env, predict, object_name, *, hold_grip=False, check_lift=False):
    """Apply one model target per fresh observation, then measure both fruits."""
    if object_name not in SNACK_OBJECTS:
        raise ValueError(f"Unsupported snack placement target: {object_name}")
    if check_lift:
        from pi05_snacks_lift_check import confirm_empty_lift
        from pi05_snacks_retry import park_after_empty_pick
    initial_centers = {name: env.data.body(name).xpos.tolist() for name in SNACK_OBJECTS}
    stages = []
    early_empty_stage = None
    for stage_index, (stage, seconds) in enumerate(zip(SNACK_STAGES, SNACK_SECONDS, strict=True)):
        observation = env.observe()
        if check_lift and stage_index == 0:
            before_overhead = observation[IMAGE_KEY].copy()
            before_overview = env.camera_image("snack_overview")
        state = observation[STATE_KEY].tolist()
        image_digest = sha256(observation[IMAGE_KEY].tobytes()).hexdigest()[:16]
        start = time.perf_counter()
        predicted = predict(observation, object_name, stage_index)
        inference_s = time.perf_counter() - start
        applied = np.clip(predicted, env.control_limits[:, 0], env.control_limits[:, 1])
        if hold_grip and stage in GRIP_HOLD_STAGES:
            applied[-1] = min(applied[-1], env.data.ctrl[env.jaw_ctrl])
        env.step(seconds, joints=applied[:5], jaw=applied[5])
        stages.append({
            "stage": stage,
            "input_instruction": snack_instruction(object_name, stage_index),
            "observed_image_digest": image_digest,
            "observed_joint_state_rad": state,
            "predicted_joint_target_rad": predicted.tolist(),
            "applied_joint_target_rad": applied.tolist(),
            "object_centers_after_m": {name: env.data.body(name).xpos.tolist() for name in SNACK_OBJECTS},
            "inference_s": round(inference_s, 4),
        })
        if hasattr(predict, "last_visual_correction"):
            stages[-1]["visual_correction"] = predict.last_visual_correction
        if check_lift and stage in ("lift", "carry"):
            check = confirm_empty_lift(
                before_overhead, env.camera_image("overhead"), object_name,
                overview_pair=(before_overview, env.camera_image("snack_overview")),
            )
            stages[-1]["empty_pick_check"] = check
            if check["confirmed_empty"] and park_after_empty_pick(env):
                early_empty_stage = stage
                break
    if early_empty_stage is None:
        env.step(SNACK_SETTLE_S)

    max_target_z = max(stage["object_centers_after_m"][object_name][2] for stage in stages)
    peak_stage_rise = max(0.0, max_target_z - initial_centers[object_name][2])
    return {
        "object": object_name,
        **measure_snack_result(env, object_name),
        "initial_object_centers_m": initial_centers,
        "max_target_rise_at_stage_end_m": peak_stage_rise,
        "early_empty_stage": early_empty_stage,
        "stages": stages,
    }


def summarize_tasks(trials):
    tasks = {}
    for object_name in SNACK_OBJECTS:
        matching = [trial for trial in trials if trial["object"] == object_name]
        if matching:
            tasks[object_name] = {"trials": len(matching), "successes": sum(trial["success"] for trial in matching)}
    return tasks


def evaluate_snacks(policy, preprocessor, postprocessor, device, output_dir, cases, *,
                    checkpoint, adapter, video_cases=(), max_attempts=1, inject_first_miss=False,
                    hold_grip=False, visual_adapter=None, adapt_on_retry_only=False, check_lift=False):
    """Run independent (layout seed, target fruit) trials with a loaded policy."""
    cases = list(cases)
    if not cases:
        raise ValueError("At least one snack placement trial is required")
    if any(seed < 0 or name not in SNACK_OBJECTS for seed, name in cases):
        raise ValueError("Trial cases must have a nonnegative seed and a supported fruit")
    if max_attempts < 1:
        raise ValueError("At least one attempt is required")
    if adapt_on_retry_only and (visual_adapter is None or max_attempts < 2):
        raise ValueError("Using the visual adapter only on retries needs the adapter and at least two attempts")
    correction = None
    if visual_adapter is not None:
        from pi05_snacks_visual_adapter import VisualActionAdapter
        correction = VisualActionAdapter.load(visual_adapter, adapter)
    verify_and_retry = max_attempts > 1 or inject_first_miss or check_lift
    if verify_and_retry:
        from pi05_snacks_retry import rollout_snacks_with_retry
    sampling = pickup_sampling_settings(adapter)
    if sampling is None:
        raise ValueError(f"The snack adapter is missing Pi05 sampling settings: {adapter}")
    sampler_steps, noise_seed, image_size = sampling
    predict = make_snack_predictor(policy, preprocessor, postprocessor, device, sampler_steps, noise_seed)
    rollout = partial(rollout_snacks, hold_grip=hold_grip, check_lift=check_lift)

    def predictor_for_attempt(attempt):
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()
        current = predict if not attempt else make_snack_predictor(
            policy, preprocessor, postprocessor, device, sampler_steps, noise_seed, attempt=attempt,
        )
        if correction is not None and (attempt or not adapt_on_retry_only):
            current = correction.wrap(current)
        return current

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    video_cases = set(video_cases)
    model = mujoco.MjModel.from_xml_path(str(SNACK_SCENE))
    data = mujoco.MjData(model)
    trials = []
    with mujoco.Renderer(model, height=image_size, width=image_size) as renderer:
        env = SnackPolicyEnv(model, data, renderer)
        fps = round(1 / (model.opt.timestep * env.frame_steps * VIDEO_FRAME_STRIDE))
        for seed, object_name in cases:
            env.reset_layout(seed)
            video_name = f"{object_name}_{seed}.mp4" if (seed, object_name) in video_cases else None
            video = TrialVideo(output_dir / video_name, model, data, fps) if video_name else None
            try:
                with (video if video is not None else nullcontext()) as capture:
                    if video is not None:
                        video.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        video.camera.fixedcamid = model.camera("snack_overview").id
                        env.frame_callback = capture
                        capture()
                    if verify_and_retry:
                        result = rollout_snacks_with_retry(
                            env, predictor_for_attempt, object_name, rollout=rollout,
                            max_attempts=max_attempts, inject_first_miss=inject_first_miss,
                        )
                        # Grade the final physical state separately from the camera's stop decision.
                        result.update(measure_snack_result(env, object_name))
                    else:
                        result = rollout(env, predictor_for_attempt(0), object_name)
            finally:
                env.frame_callback = None
            result.update(seed=seed, video=video_name)
            trials.append(result)
            print(
                f"Snack seed {seed}, {object_name}: success={result['success']}, "
                f"target placed={result['target_placed']}, wrong fruit placed={result['wrong_object_placed']}",
                flush=True,
            )
            if verify_and_retry:
                print(f"  Visual stop: {result['stop_reason']}, retries={result['retry_count']}", flush=True)

    summary = {"trials": len(trials), "successes": sum(trial["success"] for trial in trials)}
    report = {
        "scene": SNACK_SCENE.name,
        "checkpoint": str(checkpoint),
        "adapter": str(adapter),
        "controller": "stage_feedback_with_image_retry" if verify_and_retry else "stage_feedback",
        "camera": "overhead",
        "image_size": image_size,
        "joints": JOINTS,
        "stage_durations_s": dict(zip(SNACK_STAGES, SNACK_SECONDS, strict=True)),
        "hold_after_retreat_s": SNACK_SETTLE_S,
        "inference_steps": sampler_steps,
        "fixed_noise_seed": noise_seed,
        "hold_grip": hold_grip,
        "check_lift": check_lift,
        "visual_adapter": str(visual_adapter) if visual_adapter is not None else None,
        "adapt_on_retry_only": adapt_on_retry_only,
        "summary": summary,
        "tasks": summarize_tasks(trials),
        "trials": trials,
    }
    if verify_and_retry:
        first_results = [trial["attempts"][0] if trial["attempts"] else trial for trial in trials]
        report["retry"] = {
            "max_attempts": max_attempts,
            "first_miss_injected": inject_first_miss,
            "first_attempt_tasks": summarize_tasks(first_results),
            "retried_trials": sum(trial["retry_count"] > 0 for trial in trials),
            "recovered_trials": sum(
                trial["retry_count"] > 0 and trial["success"] and not first["success"]
                for trial, first in zip(trials, first_results, strict=True)
            ),
        }
    report_path = output_dir / "snack_report.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Snack placement: {summary['successes']}/{summary['trials']} successful. Report: {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "models" / "pi05_base")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_SNACK_ADAPTER)
    parser.add_argument("--output-dir", type=Path, help="Defaults to a new directory under outputs.")
    parser.add_argument("--task", choices=(*SNACK_OBJECTS, "both"), default="both")
    parser.add_argument("--seed", type=int, default=36202)
    parser.add_argument("--trials", type=int, default=1, help="Number of layouts per requested task.")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--attempts", type=int, default=1, help="Maximum attempts per trial, including the first")
    parser.add_argument("--inject-first-miss", action="store_true",
                        help="In simulation, hold the jaws open on the first grasp to exercise retry")
    parser.add_argument("--hold-grip", action="store_true",
                        help="Keep the jaws from reopening during lift, carry and lower")
    parser.add_argument("--check-lift", action="store_true",
                        help="Use overhead and oblique RGB after lifting and carrying to return early on a confirmed empty pick")
    parser.add_argument("--visual-adapter", type=Path, help="Learned joint correction using the visible fruit pose")
    parser.add_argument("--adapt-on-retry-only", action="store_true", help="Use the visual adapter after a missed attempt")
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("--seed must be nonnegative and --trials must be positive")
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    if args.visual_adapter is not None and not args.visual_adapter.is_file():
        parser.error(f"Visual joint-correction adapter is missing: {args.visual_adapter}")
    if args.adapt_on_retry_only and (args.visual_adapter is None or args.attempts < 2):
        parser.error("--adapt-on-retry-only requires --visual-adapter and at least two attempts")
    if not args.adapter.is_file():
        parser.error(f"Snack adapter is missing: {args.adapter}")
    stats_path = args.adapter.parent / "stats.json"
    if not stats_path.is_file():
        parser.error(f"Snack normalization statistics are missing: {stats_path}")
    if args.output_dir is None:
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        args.output_dir = Path(tempfile.mkdtemp(prefix="so101-pi05-snacks-", dir=OUTPUTS))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, preprocessor, postprocessor = load_pi05(args.checkpoint, device, adapter=args.adapter, stats_path=stats_path)
    objects = SNACK_OBJECTS if args.task == "both" else (args.task,)
    cases = [(seed, name) for seed in range(args.seed, args.seed + args.trials) for name in objects]
    report = evaluate_snacks(
        policy, preprocessor, postprocessor, device, args.output_dir, cases,
        checkpoint=args.checkpoint, adapter=args.adapter, video_cases=() if args.no_video else cases,
        max_attempts=args.attempts, inject_first_miss=args.inject_first_miss, hold_grip=args.hold_grip,
        visual_adapter=args.visual_adapter, adapt_on_retry_only=args.adapt_on_retry_only, check_lift=args.check_lift,
    )
    return int(report["summary"]["successes"] != report["summary"]["trials"])


if __name__ == "__main__":
    raise SystemExit(main())

