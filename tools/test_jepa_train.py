"""Offline replay tests. All optimizer steps use a tiny synthetic CPU-only fixture."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    import safetensors.torch
except ModuleNotFoundError:
    torch = None
else:
    if __package__:
        from . import jepa_train as engine
    else:
        import jepa_train as engine

    jc = engine.jc

    class ToyHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor([.25]))

        @torch.no_grad()
        def predict_action(self, h, state, *, noise):
            return (h+state+.2*noise)*self.scale

    class ToyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_model = ToyHead()

        def loss(self, h, target, state, mask):
            # Global RNG consumption makes a missed RNG restore fail the replay test.
            out = (state+h+torch.randn_like(h))*self.action_model.scale
            return (out-target).square().mean()


@unittest.skipIf(torch is None, "需要安装训练依赖才能测试 VLA-JEPA 断点")
class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"model"
        previous = torch.get_float32_matmul_precision()
        self.addCleanup(torch.set_float32_matmul_precision, previous)
        self.enterContext(redirect_stdout(io.StringIO()))
        cfg = dict(jc.DEFAULTS)
        self.plan = dict(config=cfg, steps=6, dropout_steps=2, micro=[12, 8], scale_rad=[2, 1, 2, 2, 2, 2],
                         phases=[dict(p, steps=3, warmup=1) for p in jc.phases(cfg)])
        key = torch.tensor([(i, i, j) for i in range(8) for j in (0, 3)])
        self.data = dict(key=key, h=torch.full((16, 7, 6), .4), state=torch.full((16, 1, 6), .1),
                         action=torch.full((16, 7, 6), .3))

    def launch(self, folder, pause=None):
        net = ToyNet()
        state = engine.checked_state(folder, self.plan, net, self.data)
        output = self.root/(folder.name+"-output")
        control = jc.monitor.Controller(fresh=True, model=folder, output=output,
                                        config=self.plan["config"], total=6, phase_start=3)
        update = control.update

        def interrupt(row):
            update(row)
            if row["step"] == pause:
                control.request.write_text(control.state["run"])

        control.update = interrupt
        if pause:
            with self.assertRaises(jc.Paused):
                engine.train(folder, net, self.data, self.plan, state, control)
            self.assertEqual(control.state["phase"], "paused")
            self.assertEqual(control.state["saved"], pause)
        else:
            engine.train(folder, net, self.data, self.plan, state, control)
            self.assertEqual(control.state["phase"], "done")
        return net.action_model.scale.item()

    def test_mid_phase_and_both_boundaries_resume_exactly(self):
        baseline = self.root/"baseline"
        expected = self.launch(baseline)
        for step in (1, 2, 3, 4, 6):
            with self.subTest(step=step):
                folder = self.root/f"resume-{step}"
                self.launch(folder, step)
                self.assertEqual(expected, self.launch(folder))
                self.assertEqual((baseline/"training.jsonl").read_bytes(), (folder/"training.jsonl").read_bytes())
                finished = json.loads((folder/"finished.json").read_bytes())
                self.assertTrue(finished["complete"])
                self.assertEqual([r["step"] for r in finished["weights"]], [3, 6])
                self.assertEqual((baseline/"fit-6.json").read_bytes(), (folder/"fit-6.json").read_bytes())

    def test_uncommitted_log_tail_archived_and_interval_can_change(self):
        self.launch(self.folder, 2)
        log = self.folder/"training.jsonl"
        with log.open("ab") as stream:
            stream.write(b'{"step":3,')
        self.plan["config"]["interval"] = 32
        self.launch(self.folder)
        self.assertEqual(next(self.folder.glob("interrupted-*.jsonl")).read_bytes(), b'{"step":3,')
        self.assertEqual(len(log.read_bytes().splitlines()), 6)

    def test_invalid_recipe_log_or_optimizer_rejected(self):
        self.launch(self.folder, 2)
        cfg = self.plan["config"]
        for change in (dict(lr=1e-4), dict(profile="resident8")):
            with self.assertRaises(ValueError):
                engine.checked_state(self.folder, dict(self.plan, config={**cfg, **change}), ToyNet(), self.data)
        log = self.folder/"training.jsonl"
        raw = log.read_bytes()
        log.write_bytes(raw[:-10])
        with self.assertRaisesRegex(ValueError, "日志"):
            self.launch(self.folder)
        log.write_bytes(raw)
        resume = self.folder/"expert-resume.pt"
        bundle = torch.load(resume, weights_only=True)
        bundle["optimizer"]["state"][0]["step"] += 1
        torch.save(bundle, resume)
        with self.assertRaisesRegex(ValueError, "优化器"):
            self.launch(self.folder)

    def test_probe_backpropagates_both_losses_without_update(self):
        for profile in ("split4", "resident8"):
            net = ToyNet()
            self.plan["micro"] = list(jc.micro(dict(profile=profile)))
            engine.probe(net, self.data, self.plan)
            self.assertEqual(net.action_model.scale.item(), .25)
            self.assertIsNone(net.action_model.scale.grad)

    def test_cpu_flow_uses_fp32_with_bfloat16_cache(self):
        net = ToyNet()
        cached = self.data["h"][:1].bfloat16()
        # Mimic the official loss, which takes the state dtype from the features.
        net.loss = lambda h, a, s, mask: s.to(h.dtype) @ torch.ones(6, 1)
        result = engine.flow_loss(net, cached, self.data["action"][:1], self.data["state"][:1])
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(cached.dtype, torch.bfloat16)

    def test_sampling_and_two_learning_rate_schedules(self):
        groups = engine.pools(self.data["key"])
        for phase, count in zip(jc.phases(jc.DEFAULTS), (3, 2), strict=True):
            ids = engine.sample(groups, phase, torch.Generator().manual_seed(engine.SEED+1))
            self.assertEqual(self.data["key"][ids, 0].bincount().tolist(), [count]*8)
            self.assertEqual(engine.learning_rate(phase, phase["warmup"]), phase["peak"])
            self.assertEqual(engine.learning_rate(phase, phase["steps"]), phase["end"])

    def test_missing_checkpoint_or_mismatched_phase_export_is_protected(self):
        self.folder.mkdir()
        with self.assertRaisesRegex(ValueError, "缺少配方或完整断点"):
            self.launch(self.folder)
        folder = self.root/"phase"
        self.launch(folder, 3)
        path = folder/"expert-3.safetensors"
        safetensors.torch.save_file({"scale": torch.tensor([123.])}, path)
        sha = engine.digest(path)
        with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
            self.launch(folder)
        self.assertEqual(engine.digest(path), sha)


if __name__ == "__main__":
    unittest.main()
