"""Offline launcher tests with fake packages, inputs, devices and model workers."""
from contextlib import chdir
from copy import deepcopy
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import jepa_environment as env
else:
    import jepa_environment as env


class JepaEnvironmentTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(root))
        self.enterContext(patch.dict(os.environ, SO101_VENV="", SO101_PYTHONPATH="", SO101_JEPA_CONFIG="{}"))
        self.enterContext(patch.object(Path, "home", return_value=Path(root)))
        self.enterContext(patch.object(os, "geteuid", return_value=1000))
        self.gpu = self.enterContext(patch.object(env, "_gpu"))
        self.gpu.return_value = ("fixture", 5120, 8192, None, None)
        self.run_cmd = self.enterContext(patch.object(subprocess, "run"))
        self.run_cmd.return_value = subprocess.CompletedProcess([], 1)
        self.execute = self.enterContext(patch.object(os, "execv"))
        self.disk = self.enterContext(patch.object(shutil, "disk_usage"))
        self.disk.return_value.free = 6*2**30
        self.state = dict(free_mib=5120, disk_gib=10, checks=[
            env._row("gpu", "驱动", "ok"), env._row("model", "π0.5", "缺失", "error"),
            env._row("system", "仿真", "没有 OSMesa", "error"),
            env._row("disk", "项目磁盘", "可用 10 GiB", "warn", "50 GB")])
        for p in env.SCRIPTS:
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(b"script")
        files = {}
        for p in env.FILES:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"fixture")
            files[p] = sha256(b"fixture").hexdigest()
        self.enterContext(patch.object(env, "FILES", files))

    def venv(self, path=".venv", legacy=False):
        folder = Path(path).absolute()
        (folder/"bin").mkdir(parents=True)
        (folder/"bin/python").symlink_to(sys.executable)
        site = folder/"lib/python3.12/site-packages"
        for name in ("torch", "lerobot/policies/vla_jepa", "transformers", "safetensors"):
            (site/name).mkdir(parents=True)
        diff = Path.home()/".cache/lerobot-so101-vla-jepa/deps" if legacy else site
        (diff/"diffusers").mkdir(parents=True)
        return folder

    def rows(self):
        result = env.inspect_jepa(self.state)
        self.assertEqual(result["free_mib"], self.state["free_mib"])
        return {c["key"]: c for c in result["checks"]}

    def test_only_jepa_assets_and_non_mutating(self):
        original = deepcopy(self.state)
        self.venv()
        rows = self.rows()
        self.assertEqual(set(rows), {"gpu", "python", "system", "package", "disk", "data", "model"})
        self.assertTrue(all(row["status"] == "ok" for row in rows.values()))
        self.assertEqual(self.state, original)
        self.assertNotIn("50 GB", str(rows))
        self.run_cmd.assert_not_called()
        self.gpu.assert_not_called()

    def test_missing_pack_or_wrong_index(self):
        self.venv()
        next(p for p in env.FILES if p.name == "index.json").write_bytes(b"wrong")
        next(p for p in env.FILES if p.suffix == ".safetensors" and p.parts[0] == "models").unlink()
        rows = self.rows()
        self.assertEqual(rows["data"]["status"], "error")
        self.assertIn("双模型", rows["model"]["fix"])
        with self.assertRaisesRegex(ValueError, "校验未通过"):
            env.launch("check")
        self.execute.assert_not_called()

    def test_offline_check_respects_explicit_and_legacy_env(self):
        path = self.venv("LeRobotProj/.venv", legacy=True)
        self.assertEqual(env._runtime().folder, path)
        os.environ.update(SO101_VENV=str(path), SO101_PYTHONPATH="/custom")
        env.launch("check")
        self.execute.assert_called_once_with(path/"bin/python", [path/"bin/python", "-B", env.TRAINER, "check"])
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(os.environ["PYTHONPATH"], f"/custom:{Path.home()}/.cache/lerobot-so101-vla-jepa/deps")
        self.run_cmd.assert_not_called()
        self.gpu.assert_not_called()
        self.assertFalse(any(p.exists() for p in env.LOCKS))
        os.environ["SO101_VENV"] = "missing"
        self.assertEqual(self.rows()["python"]["status"], "error")

    def test_managed_install_is_opt_in_and_scoped(self):
        managed = env._runtime()
        self.assertTrue(managed.install)
        with self.assertRaisesRegex(ValueError, "不会安装"):
            env.launch("check")
        self.run_cmd.assert_not_called()
        self.assertFalse(managed.folder.exists())
        self.assertEqual(self.rows()["python"]["status"], "warn")
        (managed.folder/"bin").mkdir(parents=True)
        managed.python.symlink_to(sys.executable)
        (managed.folder/".ready").touch()
        self.assertFalse(env._runtime().install)
        env.REQUIREMENTS.write_bytes(b"changed")
        self.assertNotEqual(env._runtime().folder, managed.folder)

    def test_either_project_lock_protects_both_models(self):
        self.venv()
        for path in env.LOCKS:
            path.write_bytes(b"history")
            with path.open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for mode in ("train", "probe", "check"):
                    with self.assertRaisesRegex(ValueError, "项目锁"):
                        env.launch(mode)
            self.assertEqual(path.read_bytes(), b"history")
        self.gpu.assert_not_called()
        self.execute.assert_not_called()

    def test_disk_space_guard_before_and_after_install(self):
        self.state["disk_gib"] = 5.9
        self.disk.return_value.free = 6*2**30-1
        self.assertEqual(self.rows()["disk"]["status"], "error")
        with patch.object(env, "_prepare") as install:
            with self.assertRaisesRegex(ValueError, "6 GiB"):
                env.launch("train")
            install.assert_not_called()
            self.disk.return_value.free += 1
            def use_disk(runtime):
                self.disk.return_value.free -= 1
            install.side_effect = use_disk
            with self.assertRaisesRegex(ValueError, "6 GiB"):
                env.launch("train")
            install.assert_called_once()
        self.execute.assert_not_called()

    def test_fake_device_threshold_and_unknown_actions(self):
        self.venv()
        with self.assertRaisesRegex(ValueError, "请选择"):
            env.launch("resume")
        os.environ["SO101_JEPA_CONFIG"] = '{"profile":"resident8"}'
        with self.assertRaisesRegex(ValueError, "6 GiB"):
            env.launch("train")
        self.execute.assert_not_called()
        self.gpu.return_value = ("fixture", 6144, 32768, None, None)
        env.launch("train")
        self.assertEqual(self.execute.call_args.args[1][-1], "train")


if __name__ == "__main__":
    unittest.main()
