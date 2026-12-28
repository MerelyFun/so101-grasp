"""CPU regression for pause and restart in the shared trainer. No PI05 model or dataset."""
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import official_study as runner
import study_04
import study_11_progress as monitor
from snacks_joint import ENGLISH, prompt
from study_11_progress import Controller, Paused, read_snapshot, saved_step


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.4]))

    def forward(self, batch):
        # Dropout-like randomness makes an incorrect torch RNG restore observable.
        return (self.weight * torch.rand(1) - batch["action"].mean()).square().mean(), {}


def fixture():
    # Use the trainer's short expert test path to reach a real screening boundary.
    opt = SimpleNamespace(grad_clip_norm=1., build=lambda p: torch.optim.AdamW(p, lr=.01))
    sched = SimpleNamespace(build=lambda o, n: torch.optim.lr_scheduler.CosineAnnealingLR(o, n))
    cfg = SimpleNamespace(get_optimizer_preset=lambda: opt, get_scheduler_preset=lambda: sched)
    rows = [dict(task=prompt(k)) for k in ENGLISH]
    pools = {k: [(i, j) for j in range(5)] for i, k in enumerate(ENGLISH)}
    seed, steps = 50001, 512
    recipe = dict(mode="expert", base=str(runner.BASE), tasks=[r["task"] for r in rows],
                  sources=rows, stats={}, params=1, steps=steps, micro=4, batch=8, seed=seed,
                  optimizer=str(opt), schedule=str(sched))
    Path("source.json").write_text(json.dumps(recipe))
    rng = random.Random(seed)
    remaining = {k: [] for k in pools}
    batches = []
    for _ in range(steps):
        for k, pool in pools.items():
            if not remaining[k]:
                remaining[k] = rng.sample(pool, len(pool))
        batches.append([list(r.pop()) for r in remaining.values()])
    plan = dict(source="source.json", baseline=batches, weighted=batches)
    args = SimpleNamespace(mode="expert", micro=4, steps=steps, plan=plan,
                           plan_sha="fixture", output=Path("outputs"))
    return cfg, args, (rows, None, pools, {})


def checkpoint(folder):
    return torch.load(folder/"expert-resume.pt", map_location="cpu", weights_only=True)


def history(folder):
    rows = [json.loads(line) for line in (folder/"training.jsonl").read_bytes().splitlines()]
    return [{k: row[k] for k in ("step", "ids", "tasks", "loss", "norm", "lr")} for row in rows]


class TestPause(unittest.TestCase):
    def test_pause_cli_is_scoped_to_the_live_session(self):
        entry = Path(monitor.__file__).resolve().with_name("study_11.py")
        def cli(command):
            return subprocess.check_output([sys.executable, "-B", str(entry), command], text=True)

        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(StringIO()):
            self.assertIn("没有可暂停", cli("pause"))
            self.assertFalse(monitor.REQUEST.exists())
            first = Controller(fresh=True)
            first.stage("setup", "正在准备示范")
            self.assertIn("正在准备示范", cli("status"))
            self.assertIn("已申请暂停", cli("pause"))
            with self.assertRaises(Paused):
                first.boundary()
            self.assertIn("已暂停", cli("status"))
            second = Controller(fresh=True)
            second.stage("probe", "正在自检")
            self.assertFalse(second.pending())
            second.publish(started="not-the-same-process")
            self.assertIn("没有可暂停", cli("pause"))
            self.assertIn("已中断", cli("status"))
            self.assertFalse(second.pending())

    def test_evaluation_only_counts_written_groups_and_resumes(self):
        from safetensors.torch import save_file
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(StringIO()):
            model = Tiny()
            base, folder = Path("model"), Path("outputs/test")
            base.mkdir()
            save_file(model.state_dict(), str(base/"step-2048.safetensors"))
            conditions = [(201,False),(201,True),(202,False),(202,True)]
            calls = []

            def run(policy, pre, post, dest, *, noise_seed, swap, progress, **kwargs):
                calls.append((noise_seed,swap))
                dest.mkdir()
                progress(1,25)
                if len(calls) == 1:
                    monitor.pause()
                    self.assertEqual(read_snapshot()["evaluated"],0)
                progress(25,25)
                (dest/"stub").write_bytes(b"fixture")
                trials = [dict(actions="stub",video="stub") for _ in ENGLISH]
                (dest/"report.json").write_text(json.dumps(dict(trials=trials)))

            def evaluate():
                control = Controller(fresh=True)
                control.stage("eval", "测试评测", version="11")
                study_04.evaluate(model,None,None,base,2048,folder,conditions,callback=lambda:None,control=control)

            with patch.object(study_04,"screen"), patch.object(study_04,"run",side_effect=run):
                with self.assertRaises(Paused):
                    evaluate()
                self.assertEqual(read_snapshot()["evaluated"],8)
                self.assertEqual(calls,conditions[:1])
                partial = folder/"noise-201-swap"
                partial.mkdir()
                (partial/"unfinished").touch()
                evaluate()
                self.assertEqual(calls,conditions)
                self.assertEqual(read_snapshot()["evaluated"],32)
                self.assertTrue(list(folder.glob("noise-201-swap-partial-*/unfinished")))

    def test_pause_during_microbatch_and_at_screen(self):
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(StringIO()):
            cfg, args, data = fixture()
            args.output.mkdir()
            screens = []

            def screen(model, pre, post, folder):
                screens.append(folder.name)
                return {"passes": False}

            args.screen = screen

            def run(folder, pause_at=None):
                args.model = folder
                args.resume = folder.exists()
                args.control = Controller(fresh=True)
                begin = checkpoint(folder)["step"] if args.resume else 0
                calls = 0

                def raw(demos, ids, config):
                    nonlocal calls
                    calls += 1
                    if pause_at and calls == 2 * (pause_at - begin) - 1:
                        args.control.requested = True  # First of two microbatches.
                    return dict(task=[data[0][e]["task"] for e, _ in ids],
                                action=torch.tensor([i / 5 for _, i in ids]))

                with patch.object(runner, "make_batch", raw), patch.object(
                        runner, "make_pi05_pre_post_processors", return_value=(lambda b: b, lambda x: x)):
                    if pause_at is None:
                        runner.train(args, cfg, Tiny(), data)
                    else:
                        with self.assertRaises(Paused):
                            runner.train(args, cfg, Tiny(), data)
                        self.assertEqual(calls, 2 * (pause_at - begin))
                        self.assertEqual(checkpoint(folder)["step"], pause_at)
                        self.assertFalse((folder/"finished.json").exists())
                        state = read_snapshot()
                        self.assertEqual(state["phase"], "paused")
                        self.assertEqual(saved_step(state, folder), pause_at)
                        self.assertEqual(state["series"], [round(row["loss"], 7) for row in history(folder)])

            uninterrupted = Path("control")
            run(uninterrupted)
            expected = history(uninterrupted)
            self.assertEqual(len(expected), 256)
            self.assertEqual(screens, ["weighted-256"])
            screens.clear()

            trial = Path("models/study-dual-11")
            run(trial, pause_at=37)
            self.assertEqual(history(trial), expected[:37])
            # Simulate a hard stop with one uncheckpointed row and a torn last line.
            log = trial/"training.jsonl"
            extra = log.read_bytes() + b'{"step":38,"loss":999}\n{"step":39'
            log.write_bytes(extra)
            run(trial, pause_at=256)
            self.assertEqual(screens, [])
            self.assertIn(extra, [p.read_bytes() for p in trial.glob("interrupted-*.jsonl")])
            run(trial)
            self.assertEqual(screens, ["weighted-256"])
            self.assertEqual(json.loads((trial/"finished.json").read_bytes())["step"], 256)
            self.assertEqual(history(trial), expected)
            # Compare the entire saved state except for measured wall time.
            a, b = checkpoint(uninterrupted), checkpoint(trial)
            del a["seconds"], b["seconds"]
            for key in ("cpu", "weights", "optimizer", "scheduler"):
                torch.testing.assert_close(a.pop(key), b.pop(key), rtol=0, atol=0)
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
