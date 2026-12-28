"""Isolated dual-model panel tests. No training subprocess, CUDA or model weights."""
from contextlib import chdir
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import jepa_config as jepa, training_panel as panel
    from .test_training_panel import write, request, snapshot
else:
    import jepa_config as jepa
    import training_panel as panel
    from test_training_panel import write, request, snapshot


class ModelTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.env = dict(gpu="RTX 4070 Laptop", total_mib=8188, free_mib=5300, checks=[])
        self.enterContext(patch.object(panel, "inspect_environment", return_value=self.env))
        self.enterContext(patch.object(panel, "inspect_jepa", side_effect=lambda env: env))
        self.enterContext(patch.object(panel, "cpu_name", return_value="CPU"))
        self.enterContext(patch.object(panel.monitor, "_started", return_value="now"))
        self.launch = self.enterContext(patch.object(panel.subprocess, "Popen"))
        self.launch.return_value.poll.return_value = None
        self.app = panel.Panel()
        self.cfg = dict(jepa.DEFAULTS)
        self.folder, self.out = jepa.paths(self.cfg)

    def test_recommendations_and_model_specific_limits(self):
        pi = self.app.status()
        self.assertIn("6 GiB", pi["blocks"][0])
        self.assertEqual(pi["models"]["jepa"], self.cfg)
        result = self.app.status(self.cfg)
        self.assertEqual(result["state"]["total"], 2304)
        self.assertEqual(result["minGiB"], 5)
        self.assertFalse(result["blocks"])
        self.assertEqual(result["config"]["lr"], 5e-5)
        other = dict(self.cfg, profile="resident8")
        self.assertIn("6 GiB", self.app.status(other)["blocks"][0])
        self.env.update(gpu="GeForce RTX 5090", total_mib=32768, free_mib=28900)
        s = self.app.status(other, True)
        self.assertEqual(s["defaults"], other)
        self.assertEqual(s["models"]["pi05"]["interval"], 16)
        self.assertFalse(s["blocks"])
        self.assertEqual(jepa.micro(self.cfg), (12, 8))
        self.assertEqual(jepa.micro(other), (24, 16))
        self.assertEqual([p["steps"] for p in jepa.phases(self.cfg)], [1024, 1280])

    def test_experiment_keys_exclude_storage_interval_and_micro(self):
        for key in ("lr", "decay_lr", "refine_lr", "refine_decay_lr", "weight_decay", "grad_clip"):
            custom = dict(self.cfg, **{key: self.cfg[key]*.5})
            self.assertNotEqual(jepa.paths(custom), jepa.paths(self.cfg))
            self.assertEqual(jepa.paths(custom), jepa.paths(dict(custom, profile="resident8", interval=256)))
        self.assertNotIn("snacks-01", str(self.folder))
        self.assertNotEqual(str(self.folder), self.app.status()["state"]["model"])
        self.assertNotEqual(str(self.out), self.app.status()["state"]["output"])
        self.assertEqual(self.app.status()["state"]["total"], 2048)

    def test_invalid_inputs_fail_before_spawn(self):
        for change in ({"model": "some"}, {"model": None}, {"profile": "auto"}, {"profile": []},
                       {"refine_lr": True}, {"refine_decay_lr": 1e-4}, {"lr": 0}, {"interval": 16},
                       {"output": "/tmp"}, {"grad_clip": float("inf")}, {"lr": float("nan")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.app.action(request("train", dict(self.cfg, **change)))
        with self.assertRaises(ValueError):
            self.app.action(request("train", {"model": "jepa"}))
        self.launch.assert_not_called()

    def test_jepa_launch_and_busy_pi05(self):
        for action in ("check", "probe", "train"):
            with self.subTest(action=action):
                cfg = dict(self.cfg, interval=64, lr=2.5e-5, refine_lr=1.125e-5)
                self.launch.return_value = Mock()
                self.launch.return_value.poll.return_value = None
                result = self.app.action(request(action, cfg))
                self.assertEqual(self.launch.call_args.args[0], ["bash", "tools/jepa.sh", action])
                env = self.launch.call_args.kwargs["env"]
                self.assertEqual(json.loads(env["SO101_JEPA_CONFIG"]), cfg)
                self.assertNotIn("SO101_PANEL_CONFIG", env)
                self.assertEqual(result["config"], self.app.status(panel.DEFAULTS)["config"])
                self.assertTrue(result["busy"])
                with self.assertRaisesRegex(ValueError, "已有任务"):
                    self.app.action(request("check", panel.DEFAULTS))
                self.launch.return_value.poll.return_value = 0
        self.assertEqual(self.launch.call_count, 3)
        self.assertFalse(list(Path("outputs").glob("study-11*")))

    def test_no_cross_model_pause_and_lost_browser(self):
        state = dict(config=self.cfg, owner=321, run="exactrun", started="now", step=200,
                     phase="train", updated=4444, total=2304)
        write(str(self.out)+"-progress.js", panel.monitor.PREFIX+json.dumps(state)+";")
        after_restart = self.app.status()
        self.assertTrue(after_restart["busy"])
        self.assertEqual(after_restart["config"], self.cfg)
        for cfg, run in ((panel.DEFAULTS, "exactrun"), (self.cfg, "oldrun"),
                         (dict(self.cfg, profile="resident8"), "exactrun")):
            with self.assertRaises(ValueError):
                self.app.action(request("pause", cfg, run))
        result = self.app.action(request("pause", self.cfg, "exactrun"))
        self.assertEqual(result["state"]["phase"], "pausing")
        self.assertEqual(Path(str(self.out)+"-pause.txt").read_text(), "exactrun")
        self.assertFalse(Path("outputs/study-11-pause.txt").exists())
        self.launch.assert_not_called()

    def test_active_pi05_cannot_be_interrupted_by_jepa(self):
        snapshot(panel.DEFAULTS)
        self.assertEqual(self.app.status(self.cfg)["config"], panel.DEFAULTS)
        with self.assertRaises(ValueError):
            self.app.action(request("pause", self.cfg, "abc"))
        with self.assertRaises(ValueError):
            self.app.action(request("train", self.cfg))
        self.launch.assert_not_called()

    def test_catalog_recovery_and_checkpoint_constraints(self):
        cfg = dict(self.cfg, decay_lr=1.5e-6)
        folder, _ = jepa.paths(cfg)
        write(folder/"recipe.json", {"config": cfg})
        write(folder/"expert-resume.pt", "fixture")
        self.assertFalse(panel.catalog())
        self.assertEqual(panel.catalog(jepa)[0]["config"], cfg)
        self.assertFalse(self.app.status(dict(cfg, interval=256))["state"]["conflict"])
        self.assertIn("微批", self.app.status(dict(cfg, profile="resident8"))["state"]["conflict"])
        write(folder/"recipe.json", {"config": self.cfg})
        self.assertTrue(self.app.status(cfg)["state"]["conflict"])
        with self.assertRaises(ValueError):
            self.app.action(request("train", cfg))
        self.launch.assert_not_called()

    def test_loss_averages_do_not_cross_objectives(self):
        write(self.folder/"training.jsonl",
              "".join(json.dumps({"step": i, "loss": 1 if i <= 1024 else .001})+"\n" for i in range(1, 1026)))
        status = self.app.status(self.cfg)
        self.assertEqual(status["state"]["step"], 1025)
        self.assertEqual(status["state"]["mean"], .001)
        self.assertEqual(status["state"]["mean_steps"], 1)
        self.assertIsNone(status["state"]["saved"])
        self.assertTrue(status["blocks"])

    def test_finished_results_are_fit_only(self):
        write(self.folder/"recipe.json", {"config": self.cfg})
        write(self.folder/"expert-resume.pt", "fixture")
        write(self.folder/"finished.json", dict(complete=True, steps=2304))
        write(self.folder/"fit-1024.json", {"mae": .02})
        write(self.folder/"fit-2304.json", {"mae": .01})
        state = self.app.status(self.cfg)["state"]
        self.assertEqual((state["step"], state["phase"]), (2304, "done"))
        self.assertEqual(state["done"]["fits"], [.02, .01])
        self.assertNotIn("totals", state["done"])
        with self.assertRaises(ValueError):
            self.app.action(request("train", self.cfg))
        self.launch.assert_not_called()

    def test_input_checks_are_pinned_and_offline(self):
        with self.assertRaisesRegex(ValueError, "缺少"):
            jepa.validate_inputs()
        write(jepa.BASE/"config.json", "altered")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            jepa.validate_inputs()
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
