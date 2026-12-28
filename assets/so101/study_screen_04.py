"""Paired development screen on seven commands, never a physical success test."""
import json
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

SEEDS = tuple(range(7101, 7111))


@contextmanager
def _evaluation(base):
    # LeRobot 0.7.0 sample_actions switches the language and expert attention
    # implementations to eager, even if the model was loaded in a different mode.
    modes = [(module, module.training) for module in base.modules()]
    configs = {id(c): c for m, _ in modes
               if (c := getattr(m, "config", None)) is not None
               and hasattr(c, "_attn_implementation")}
    attention = [(c, c._attn_implementation) for c in configs.values()]
    py, numpy = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=None if torch.cuda.is_initialized() else []):
        try:
            base.eval()
            yield
        finally:
            for config, original in attention:
                if config._attn_implementation != original:
                    config._attn_implementation = original
            for module, training in modes:
                module.training = training
            random.setstate(py)
            np.random.set_state(numpy)


def _metrics(x, y):
    # Keep the same float32 convention as study_review_02.screen.
    distances = np.abs(x[:, :, None] - y[None, None]).mean((3, 4))
    own = distances.diagonal(axis1=1, axis2=2)
    others = np.where(np.eye(7, dtype=bool), np.inf, distances)
    hit = own < others.min(2)
    return dict(correct=int(hit.sum()), comparisons=int(hit.size),
                per_task=hit.sum(0).tolist(), mae=float(own.mean()),
                median_trajectory=float(np.abs(y - np.median(y, axis=0)).mean()),
                per_seed=[dict(seed=s, hits=h.tolist(), mae=float(err.mean()))
                          for s, h, err in zip(SEEDS, hit, own, strict=True)])


def summarize(predictions, target):
    if predictions.shape != (10, 7, 50, 6) or target.shape != (7, 50, 6):
        raise ValueError("Expected ten seeds, seven tasks and 50 six-axis actions")
    if not np.isfinite(predictions).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite prediction or demonstration")
    short = _metrics(predictions[:, :, :10], target[:, :10])
    checks = dict(matches=short["correct"] >= 35,
                  coverage=sum(n >= 5 for n in short["per_task"]) >= 5,
                  error=short["mae"] < short["median_trajectory"])
    return dict(passes=all(checks.values()), checks=checks, first10=short,
                first50=_metrics(predictions, target))


@torch.no_grad()
def run_screen(base, pre, post, folder):
    path = Path(folder) / "screen.json"
    if path.exists():
        raise FileExistsError(path)
    cfg = base.config
    if cfg.chunk_size != 50 or cfg.num_inference_steps != 10:
        raise ValueError("Expected 50 actions and 10 denoising steps")
    with _evaluation(base):
        from official_run import OBS_LANGUAGE_TOKENS, RGB, STATE, read_data

        rows, demos, _, _ = read_data(Path("outputs/native-bowl-03/index.json"))
        matched = [(r, d) for r, d in zip(rows, demos, strict=True)
                   if r["seed"] == 50001 and not r["swap"] and r["object"] != "bowl_chip"]
        names = [r["object"] for r, _ in matched]
        if names != ["apple", "banana", "chips_bag", "jelly_pouch",
                     "snack_carton", "soft_bread", "table_chip"]:
            raise ValueError("Unrecognized order of the paired tasks")
        same = [d for _, d in matched]
        for key in (*RGB, STATE):
            if not all(np.array_equal(d[key][0], same[0][key][0]) for d in same):
                raise ValueError(f"Unmatched initial observations: {key}")
        target = np.stack([d["action"][:50] for d in same])
        tasks = [d["task"] for d in same]
        predictions = []
        tokens = None
        for seed in SEEDS:
            raw = {v: torch.from_numpy(np.stack([d[k][0] for d in same])).permute(0, 3, 1, 2).float()/255
                   for k, v in RGB.items()}
            raw[STATE] = torch.from_numpy(np.stack([d[STATE][0] for d in same]))
            raw["task"] = tasks.copy()
            batch = pre(raw)
            encoded = batch[OBS_LANGUAGE_TOKENS].cpu().tolist()
            if len(set(map(tuple, encoded))) != 7 or (tokens is not None and encoded != tokens):
                raise ValueError("Unexpected PI05 command tokens")
            tokens = encoded
            noise = torch.randn((1, 50, cfg.max_action_dim), generator=torch.Generator().manual_seed(seed))
            noise = noise.expand(7, -1, -1).contiguous().to(cfg.device)
            pred = post(base.predict_action_chunk(batch, noise=noise)).cpu().numpy()
            predictions.append(pred.copy())
            print(folder, "shared-noise screen", seed, flush=True)
        values = np.stack(predictions)
        report = summarize(values, target)
        np.savez(path.with_suffix(".npz"),predictions=values,target=target)
        report.update(objects=names, tasks=tasks, tokens=tokens, seeds=list(SEEDS),
                      scene_seed=50001, shared_noise=True, denoise_steps=10)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    tmp.replace(path)
    return report
