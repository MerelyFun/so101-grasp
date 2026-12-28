"""Offline checks. Run python3.12 -B tools/test_panel_environment.py."""
from contextlib import chdir
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import panel_environment as env
    from . import prepare_study11 as data
else:
    import panel_environment as env
    import prepare_study11 as data


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.enterContext(patch.dict(os.environ, {"SO101_VENV": ""}))
        self.enterContext(patch.object(Path, "home", return_value=Path(folder)))
        self.run_cmd = self.enterContext(patch.object(subprocess, "run"))
        self.run_cmd.return_value = subprocess.CompletedProcess([], 0, stdout="")
        self.enterContext(patch.object(env.shutil, "which", return_value="/usr/bin/ffmpeg"))

    def test_gpu_partial_metrics(self):
        self.run_cmd.return_value.stdout = "NVIDIA RTX, 5832, 8188, [N/A], 49.00\n"
        self.assertEqual(env._gpu(), ("NVIDIA RTX", 5832, 8188, None, 49))

    def test_gpu_fallback(self):
        self.run_cmd.side_effect = [subprocess.CalledProcessError(1, []),
                                    subprocess.CompletedProcess([], 0, stdout="RTX, 20480, 32768\n")]
        self.assertEqual(env._gpu(), ("RTX", 20480, 32768, None, None))

    def test_missing_driver_and_data_no_install(self):
        self.run_cmd.side_effect = FileNotFoundError()
        state = env.inspect_environment()
        self.assertIsNone(state["free_mib"])
        rows = {row["key"]: row for row in state["checks"]}
        self.assertEqual(rows["gpu"]["status"], "error")
        self.assertEqual(rows["package"]["status"], "error")
        self.assertEqual(rows["model"]["status"], "warn")
        self.assertEqual(rows["data"]["status"], "warn")
        self.assertEqual(rows["python"]["status"], "warn")
        self.assertEqual(list(Path(".").iterdir()), [])

    def test_archive_and_legacy_reference(self):
        Path(data.ARCHIVE).write_bytes(b"x")
        self.assertEqual(env._data()["status"], "warn")
        for name in [data.INDEX, data.LOCAL_REFERENCE]:
            path = Path(name)
            path.parent.mkdir(parents=True)
            path.write_bytes(b"x")
        self.assertEqual(env._data()["status"], "error")
        with patch.object(data, "expected_files", return_value=[data.INDEX, data.REFERENCE]):
            self.assertEqual(env._data()["status"], "ok")
            self.assertFalse(Path(data.REFERENCE).exists())

    def test_specified_environment_missing(self):
        with patch.dict(os.environ, {"SO101_VENV": "/no-such-venv"}):
            self.assertEqual(env._runtime()[1]["status"], "error")

    def test_managed_environment_matches_launcher(self):
        Path("tools").mkdir()
        Path("tools/study11.sh").write_text("torch_versions=(a b)\ntorch_index=x\n")
        Path("requirements-test.txt").write_bytes(b"test")
        text = f"{Path.cwd()}\na\nb\nx\n{sha256(b'test').hexdigest()}  requirements-test.txt\n"
        key = sha256(text.encode()).hexdigest()[:16]
        base = Path.home()/".local/share/so101-pi05"/("study11-"+key)
        (base/"bin").mkdir(parents=True)
        (base/"bin/python").touch(mode=0o755)
        self.assertFalse(env._managed_ready())
        (base/".ready").touch()
        self.assertTrue(env._managed_ready())


if __name__ == "__main__":
    unittest.main()
