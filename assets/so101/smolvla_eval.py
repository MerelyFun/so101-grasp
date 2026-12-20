"""Evaluate LeRobot policies on the simulated SO-101 sorter."""

import argparse
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import tempfile

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import torch
import numpy as np
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import prepare_observation_for_inference
import mujoco

from smolvla_data import IMAGE_KEY, IMAGE_SIZE, JOINTS, SCENE, STAGE_SECONDS, TASK_CHUNKS, TASKS, SmolVLASortEnv
from smolvla_geometry import GeometryController
from smolvla_rank import rank_waypoints


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
VIDEO_FRAME_STRIDE = 2


def load_policy(checkpoint, device):
    policy_type = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))["type"]
    if policy_type != "smolvla":
        raise ValueError("Expected SmolVLA")

    config = SmolVLAConfig.from_pretrained(
        checkpoint, local_files_only=True, cli_overrides=[f"--device={device.type}"]
    )
    if not isinstance(config, SmolVLAConfig):
        raise ValueError("Expected a LeRobot SmolVLA checkpoint")
    images = {key: tuple(feature.shape) for key, feature in config.image_features.items()}
    state = config.robot_state_feature
    action = config.action_feature
    if (
        images != {IMAGE_KEY: (3, IMAGE_SIZE, IMAGE_SIZE)}
        or state is None
        or tuple(state.shape) != (len(JOINTS),)
        or action is None
        or tuple(action.shape) != (len(JOINTS),)
        or config.chunk_size != len(STAGE_SECONDS)
        or config.n_obs_steps != 1
    ):
        raise ValueError("Checkpoint must use the SO-101 camera, six joint values, and seven action stages")
    if torch.device(config.device).type != device.type:
        raise ValueError(f"Checkpoint requested {device} but LeRobot selected {config.device}")
    config.device = str(device)

    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
    preprocessor, postprocessor = make_pre_post_processors(
        config, pretrained_path=checkpoint, preprocessor_overrides={"device_processor": {"device": str(device)}}
    )
    return policy, preprocessor, postprocessor


class TrialVideo:
    """Stream one view of a rollout directly to MP4."""

    def __init__(self, path, model, data, fps):
        self.path = path
        self.model = model
        self.data = data
        self.fps = fps

    def __enter__(self):
        import av

        self.av = av
        self.frames_seen = 0
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (0.22, 0, 0.07)
        self.camera.distance = 0.82
        self.camera.azimuth = 120
        self.camera.elevation = -38
        self.container = av.open(str(self.path), "w")
        try:
            self.stream = self.container.add_stream("libx264", rate=self.fps)
            self.stream.width, self.stream.height = VIDEO_WIDTH, VIDEO_HEIGHT
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"preset": "veryfast"}
            self.renderer = mujoco.Renderer(self.model, height=VIDEO_HEIGHT, width=VIDEO_WIDTH)
        except Exception:
            self.container.close()
            raise
        return self.capture

    def capture(self):
        self.frames_seen += 1
        if (self.frames_seen - 1) % VIDEO_FRAME_STRIDE:
            return
        self.renderer.update_scene(self.data, camera=self.camera)
        image = self.renderer.render()
        frame = self.av.VideoFrame.from_ndarray(image, format="rgb24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            try:
                self.container.close()
            finally:
                # Render makes the recorder's GL context current before MuJoCo
                # frees resources, even if the policy camera rendered last.
                with self.renderer:
                    self.renderer.render()


def choose_ranked(controller, policy, preprocessor, observation, image, mode):
    matching = mode == "matching"
    fallback = "hold" if matching else "direct_fallback"
    candidates = controller.candidates(controller.detail_image() if matching else image, matching=matching)
    if not candidates:
        return None, {"mode": fallback, "reason": "no_feasible_candidate"}
    costs = rank_waypoints(policy, preprocessor, observation, [candidate.waypoints for candidate in candidates])
    choices = [
        {
            "pick_xy": candidate.pick_xy.tolist(),
            "bin_xy": candidate.bin_xy.tolist(),
            "release_xy": candidate.release_xy.tolist(),
            "cost": float(cost) if np.isfinite(cost) else None,
        }
        for candidate, cost in zip(candidates, costs, strict=True)
    ]
    available = np.flatnonzero(np.isfinite(costs))
    if len(available) == 0:
        return None, {"mode": fallback, "reason": "no_finite_rank", "candidates": choices}
    selected = int(available[np.argmin(costs[available])])
    candidate = candidates[selected]
    controller.commit(candidate)
    return candidate, {"mode": mode, "selected": selected, "candidates": choices}


@torch.inference_mode()
def run_trial(
    env, policy, preprocessor, postprocessor, device, task, instruction, seed, inference_seed,
    controller=None, controller_mode="direct",
):
    # Reuse policy sampling noise across instructions on the same layout.
    torch.manual_seed(inference_seed + seed)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    env.reset_layout(seed)
    first_waypoints = None
    adjustments = []
    for _ in range(TASK_CHUNKS[task]):
        observation = env.observe()
        image = observation[IMAGE_KEY]
        observation = prepare_observation_for_inference(observation, device, task=instruction)
        amp = torch.autocast(device_type=device.type) if policy.config.use_amp else nullcontext()
        candidate = None
        with amp:
            waypoints = None
            if controller_mode in ("rank", "matching"):
                candidate, trace = choose_ranked(controller, policy, preprocessor, observation, image, controller_mode)
                adjustments.append(trace)
                if candidate is not None:
                    waypoints = candidate.waypoints
                    trace["attempts"] = 1
                elif trace["mode"] == "hold":
                    waypoints = np.tile(env.data.ctrl[env.control_indices], (len(STAGE_SECONDS), 1))
            if waypoints is None:
                chunk = policy.predict_action_chunk(preprocessor(observation))
                waypoints = postprocessor(chunk.float()).squeeze(0).detach().cpu().numpy()
        if first_waypoints is None:
            first_waypoints = waypoints.tolist()
        if controller_mode == "geometry":
            waypoints, trace = controller.refine(waypoints, image)
            adjustments.append(trace)
        env.execute_chunk(waypoints)
        if controller_mode == "matching" and candidate is not None:
            retry, retry_trace = controller.retry_matching_pick(candidate)
            trace["retry"] = retry_trace
            if retry is not None:
                env.execute_chunk(retry)
                trace["attempts"] += 1
    env.finish()
    return {
        "seed": seed,
        "task": task,
        "instruction": instruction,
        "chunks": TASK_CHUNKS[task],
        "first_waypoints": first_waypoints,
        "adjustments": adjustments,
        **env.score(task),
    }


def summarize(results, tasks, seeds):
    return {
        "successes": sum(trial["success"] for trial in results),
        "trials": len(results),
        "success_rate": sum(trial["success"] for trial in results) / len(results),
        "layouts_passing_all_selected_instructions": sum(
            all(trial["success"] for trial in results if trial["seed"] == seed) for seed in seeds
        ),
        "by_task": {
            task: {
                "successes": sum(trial["success"] for trial in results if trial["task"] == task),
                "trials": len(seeds),
            }
            for task in tasks
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local LeRobot pretrained_model directory")
    parser.add_argument("--output-dir", type=Path, help="Directory for eval_info.json and optional videos")
    parser.add_argument("--trials", type=int, default=3, help="Number of layouts per instruction")
    parser.add_argument("--seed", type=int, default=10_000, help="First of the consecutive layout seeds")
    parser.add_argument("--task", choices=TASKS, action="append", help="Task to run, repeat to select several")
    parser.add_argument("--instruction", help="Custom policy text, with exactly one --task specifying the scoring rule")
    parser.add_argument("--device", default="cuda", help="PyTorch device for inference")
    parser.add_argument(
        "--controller", choices=("direct", "geometry", "rank", "matching"), default="matching",
        help="Execution mode. Matching ranks matching-bin grasp candidates. Direct uses sampled joint targets.",
    )
    parser.add_argument("--inference-seed", type=int, default=42, help="Sampling seed offset for all layouts")
    parser.add_argument("--video", action="store_true", help="Save a video per layout and task")
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0 or args.inference_seed < 0:
        parser.error("--trials must be positive and seeds must be nonnegative")
    if args.instruction is not None and (not args.instruction.strip() or len(args.task or ()) != 1):
        parser.error("--instruction must be nonempty and paired with exactly one --task")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_dir():
        parser.error(f"Checkpoint directory does not exist: {checkpoint}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable, use --device cpu to run on the CPU")
    policy, preprocessor, postprocessor = load_policy(checkpoint, device)
    vision = None
    detail_size = None
    if args.controller != "direct":
        from sort_vision import IMAGE_SIZE as DETECTOR_IMAGE_SIZE, VisionPolicy

        vision = VisionPolicy()
        if args.controller == "matching":
            detail_size = DETECTOR_IMAGE_SIZE

    if args.output_dir is None:
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        output_dir = Path(tempfile.mkdtemp(prefix=f"eval-so101-{policy.name}-", dir=OUTPUTS))
    else:
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

    tasks = list(dict.fromkeys(args.task)) if args.task else list(TASKS)
    instructions = {task: TASKS[task] if args.instruction is None else args.instruction for task in tasks}
    seeds = list(range(args.seed, args.seed + args.trials))
    results = []
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    with ExitStack() as contexts:
        renderer = contexts.enter_context(mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE))
        detail_renderer = None
        if detail_size is not None:
            detail_renderer = contexts.enter_context(mujoco.Renderer(model, height=detail_size, width=detail_size))
        env = SmolVLASortEnv(model, data, renderer)
        fps = round(1 / (model.opt.timestep * env.frame_steps * VIDEO_FRAME_STRIDE))
        for seed in seeds:
            for task, instruction in instructions.items():
                controller = GeometryController(env, vision, detail_renderer) if vision is not None else None
                video_name = f"{task}_{seed}.mp4" if args.video else None
                video = TrialVideo(output_dir / video_name, model, data, fps) if video_name else nullcontext()
                with video as frame_callback:
                    env.frame_callback = frame_callback
                    result = run_trial(
                        env, policy, preprocessor, postprocessor, device, task, instruction, seed, args.inference_seed,
                        controller, args.controller,
                    )
                if video_name:
                    result["video"] = video_name
                results.append(result)
                print(
                    f"{task} seed {seed}: {'success' if result['success'] else 'failed'}, "
                    f"target {result['target']}/{result['expected']}, wrong {result['wrong']}",
                    flush=True,
                )

    summary = summarize(results, tasks, seeds)
    report = {
        "checkpoint": str(checkpoint),
        "policy": policy.name,
        "controller": args.controller,
        "device": str(device),
        "policy_image_size": IMAGE_SIZE,
        "geometry_image_size": (detail_size or IMAGE_SIZE) if vision is not None else None,
        "inference_seed": args.inference_seed,
        "layout_seeds": seeds,
        "instructions": instructions,
        "summary": summary,
        "trials": results,
    }
    report_path = output_dir / "eval_info.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{summary['successes']}/{summary['trials']} successful. Results: {report_path}", flush=True)
    return 0 if summary["successes"] == summary["trials"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

