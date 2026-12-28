"""Paired SO-101 simulation with the public PI05 prediction and processor APIs."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier, BrokenBarrierError
from time import monotonic

import torch
import numpy as np

from native_batch_eval import save_video
from pi05_snacks_rollout import RGB, STATE, observe, sim
from snacks_joint import ENGLISH, prompt, save, score

HORIZON = 250
VIDEO_INTERVAL = 5


@torch.no_grad()
def run(policy, pre, post, folder, seed=50001, stride=10, swap=False, names=None,
        *, noise_seed=101, scorer=score, progress=None):
    """Run one independent world per task, sharing only rendering and policy batching."""
    names = list(ENGLISH if names is None else names)
    if not names or len(set(names)) != len(names) or not set(names).issubset(ENGLISH):
        raise ValueError("Expected distinct supported targets")
    cfg = policy.config
    if stride not in (10, 50) or cfg.chunk_size != 50 or cfg.num_inference_steps != 10:
        raise ValueError("Expected 50-step PI05 chunks, 10 denoising steps and stride 10 or 50")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    tasks = [prompt(n) for n in names]
    count = len(names)
    policy.eval()
    torch.manual_seed(noise_seed)
    model = sim.build_model(sim.SOFT_SCENE, "tray")
    ready, resume = Barrier(count + 1), Barrier(count + 1)
    states, predictions, actions, frames, texts, elapsed = [], [], [], [], [], []

    # Only the main thread touches the renderer. Scorers pause every five
    # commands for video frames, independently of when the policy is queried.
    def commands(i):
        for t in range(0, HORIZON, VIDEO_INTERVAL):
            ready.wait()
            resume.wait()
            offset = t % stride
            yield from actions[-1][i, offset:offset+VIDEO_INTERVAL]

    def trial(i):
        try:
            return scorer(envs[i], names[i], commands(i))
        except BaseException:
            ready.abort()
            resume.abort()
            raise

    start = monotonic()
    with sim.mj.Renderer(model, sim.SIZE, sim.SIZE) as renderer:
        envs = [sim.SnackPolicyEnv(model, sim.mj.MjData(model), renderer) for _ in names]
        starts = [sim.reset(env, seed, swap) for env in envs]
        if len(set(starts)) != 1:
            raise RuntimeError("Physical initial states differ")
        limits = np.stack([env.control_limits for env in envs])
        with ThreadPoolExecutor(max_workers=count) as pool:
            jobs = []
            try:
                for i in range(count):
                    jobs.append(pool.submit(trial, i))
                for t in range(0, HORIZON, VIDEO_INTERVAL):
                    ready.wait()
                    if t % stride:
                        frames.append(np.stack([e.camera_image("snack_overview").copy() for e in envs]))
                        resume.wait()
                        continue
                    obs = observe(envs)
                    if t == 0:
                        if not all(np.all(x == x[0]) for x in obs.values()):
                            raise RuntimeError("Initial camera images or joints differ")
                        digest = sha256(b"".join(obs[k][0].tobytes() for k in sim.CAMERAS)).hexdigest()
                    frames.append(obs["snack_overview"])
                    states.append(obs["states"].copy())
                    before = monotonic()
                    batch = {key: torch.from_numpy(obs[k]).permute(0, 3, 1, 2).float()/255
                             for k, key in RGB.items()}
                    batch[STATE] = torch.from_numpy(obs["states"])
                    batch["task"] = list(tasks)
                    texts.append(batch["task"].copy())
                    # No noise override or custom action decoder. Moving the
                    # result to CPU waits for all CUDA work on this prediction.
                    pred = post(policy.predict_action_chunk(pre(batch))).detach().cpu().numpy()
                    elapsed.append(monotonic()-before)
                    if pred.shape != (count, cfg.chunk_size, 6) or not np.isfinite(pred).all():
                        raise RuntimeError("Invalid postprocessed PI05 action chunk")
                    predictions.append(pred.copy())
                    actions.append(np.clip(pred[:, :stride], limits[:, None, :, 0], limits[:, None, :, 1]))
                    resume.wait()
                    if progress:
                        progress(len(actions), HORIZON // stride)
                    print(folder, "decision", len(actions), "/", HORIZON // stride,
                          "batch inference seconds", round(elapsed[-1], 3), flush=True)
                results = [job.result() for job in jobs]
            except BrokenBarrierError:
                for job in jobs:
                    if job.done() and job.exception() and not isinstance(job.exception(), BrokenBarrierError):
                        raise job.exception()
                raise
            finally:
                ready.abort()
                resume.abort()
        final = observe(envs)
        states.append(final["states"])
        frames.append(final["snack_overview"])

    duration = monotonic()-start
    states, predictions, actions = map(np.stack, (states, predictions, actions))
    trials = []
    for i, name in enumerate(names):
        stem = name + ("-swap" if swap else "")
        np.savez(folder / f"{stem}.npz", states=states[:, i], predicted=predictions[:, i],
                 executed=actions[:, i])
        trials.append(dict(target=name, task=tasks[i], encoder_inputs=[x[i] for x in texts],
                           seed=seed, swap=swap, start=starts[i], camera_hash=digest,
                           clipped=int(np.count_nonzero(predictions[:, i, :stride] != actions[:, i])),
                           frames=HORIZON, actions=f"{stem}.npz", video=f"{stem}.mp4", **results[i]))
    totals = {key: sum(int(row[key]) for row in trials)
              for key in ("target_contact", "target_pinched", "target_lifted", "success", "clipped")}
    report = dict(policy=type(policy).__name__, noise_seed=noise_seed, fresh_noise=True,
                  denoise_steps=cfg.num_inference_steps, chunk=cfg.chunk_size, stride=stride,
                  hz=sim.HZ, batch_size=count, batch_inference_seconds=elapsed,
                  inference_seconds=sum(elapsed), rollout_seconds=duration, trials=trials, totals=totals)
    for i, row in enumerate(trials):
        save_video(folder / row["video"], (image[i] for image in frames), sim.HZ // VIDEO_INTERVAL)
    save(folder / "report.tmp", report)
    (folder / "report.tmp").replace(folder / "report.json")
    print(folder, totals, flush=True)
    return report
