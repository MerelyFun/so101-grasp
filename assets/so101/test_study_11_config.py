"""Offline option/pause tests. No ML dependencies, model files or training."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import study_11 as entry
import study_11_config as settings
import study_11_progress as monitor


class TestOptions(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(settings.normalize({}), settings.DEFAULTS)
        for opts in (None, [], {"path": "/tmp"}, {"profile": "resident16"}, {"profile": []},
                     {"interval": 4}, {"interval": 8.0}, {"lr": None}, {"lr": "0.0001"},
                     {"weight_decay": True}, {"weight_decay": -0.1}, {"weight_decay": 0.21},
                     {"lr": 0.002}, {"lr": 0}, {"lr": 1e-6}, {"decay_lr": -0.1},
                     {"decay_lr": 0.000251}, {"grad_clip": 0.09}, {"grad_clip": 6},
                     {"grad_clip": float("nan")}, {"grad_clip": float("inf")}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                settings.normalize(opts)
        settings.normalize(dict(lr=1e-6, decay_lr=0, weight_decay=0.2, grad_clip=0.1))
        settings.normalize(dict(lr=0.001, decay_lr=0.001, weight_decay=0, grad_clip=5))

    def test_experiment_identity(self):
        for profile in settings.MIN_GIB:
            for interval in (8, 16, 32, 64):
                self.assertEqual(settings.suffix(dict(profile=profile, interval=interval)), "")
        runs = [settings.suffix({field: value}) for field, value in
                (("lr", 1e-4), ("decay_lr", 0), ("grad_clip", 2), ("weight_decay", 0.02))]
        self.assertEqual(len(set(runs)), 4)
        for run in runs:
            self.assertRegex(run, r"^-[0-9a-f]{12}$")
        self.assertEqual(runs[1], settings.suffix(dict(profile="resident4", interval=64, decay_lr=-0.0)))
        self.assertEqual(runs[2], settings.suffix(dict(profile="resident8", grad_clip=2.0)))

    def test_preset_and_resume(self):
        self.assertEqual(entry.profiles(26), ["resident8", "resident4", "split4"])
        self.assertEqual(entry.profiles(19), ["resident4", "split4"])
        self.assertEqual(entry.profiles(6), ["split4"])
        for profile, minimum in settings.MIN_GIB.items():
            with self.assertRaises(ValueError):
                entry.profiles(minimum - 0.001, profile)
            if profile != "auto":
                self.assertEqual(entry.profiles(32, profile), [profile])
        self.assertEqual(settings.check_recipe({"profile": "resident8"}, settings.DEFAULTS), "resident8")
        with self.assertRaises(ValueError):
            settings.check_recipe({"profile": "resident8"}, settings.normalize(dict(profile="split4")))
        with self.assertRaises(ValueError):
            settings.check_recipe({"profile": "auto"}, settings.DEFAULTS)

    def test_optimizer_and_resume_options(self):
        custom = dict(lr=0.0001, decay_lr=0.00001, grad_clip=0.5, weight_decay=0.04)
        config = settings.normalize(custom)
        cfg = SimpleNamespace(validate_features=lambda: None)
        settings.apply_optimizer(cfg, settings.DEFAULTS)
        self.assertEqual(settings.recipe_options(cfg, settings.DEFAULTS), {})
        with patch.object(entry, "CONFIG", config), patch.dict(
                sys.modules, study_relative_check=SimpleNamespace(NAMES=["gripper"])):
            entry.configure(cfg)
        self.assertEqual((cfg.optimizer_lr, cfg.scheduler_decay_lr, cfg.optimizer_grad_clip_norm,
                          cfg.optimizer_weight_decay), (0.0001, 0.00001, 0.5, 0.04))
        recipe = dict(profile="split4", **settings.recipe_options(cfg, config))
        self.assertEqual(recipe["hyperparameters"], custom)
        self.assertEqual(settings.check_recipe(recipe, config), "split4")
        with self.assertRaises(ValueError):
            settings.check_recipe(recipe, settings.DEFAULTS)
        with self.assertRaises(ValueError):
            settings.check_recipe(dict(profile="split4"), config)
        cfg.scheduler_decay_lr = 0
        with self.assertRaises(ValueError):
            settings.recipe_options(cfg, config)

    def test_paths_and_save_interval(self):
        src = Path(__file__).resolve().parent
        options = dict(profile="resident8", lr=0.0002, interval=64)
        suffix = settings.suffix(options)
        env = dict(os.environ, SO101_OWNER=str(os.getpid()), SO101_PANEL_CONFIG=json.dumps(options),
                   PYTHONIOENCODING="utf-8")
        with TemporaryDirectory() as tmp:
            def cli(*args):
                return subprocess.check_output([sys.executable, "-B", *args], env=env, cwd=tmp,
                                               encoding="utf-8").strip()

            self.assertEqual(cli(src/"study_11_config.py"), f"26 {suffix}")
            cli("-c", f"import sys; sys.path.insert(0, {str(src)!r}); import study_11_progress as m; "
                "c = m.Controller(fresh=True); c.stage('setup', 'test'); "
                "assert c.should_save(1) and not c.should_save(16) and c.should_save(64); "
                f"assert c.model.name == 'study-dual-11{suffix}'")
            output = Path(tmp)/"outputs"
            snap = monitor.read_snapshot(output/f"study-11{suffix}-progress.js")
            self.assertEqual(snap["config"], settings.normalize(options))
            self.assertFalse((output/"study-11-progress.js").exists())
            if Path("/proc/self/stat").exists():
                cli(src/"study_11.py", "pause")
                self.assertEqual((output/f"study-11{suffix}-pause.txt").read_text(), snap["run"])
                self.assertFalse((output/"study-11-pause.txt").exists())


if __name__ == "__main__":
    unittest.main()
