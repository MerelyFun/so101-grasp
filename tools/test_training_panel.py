"""Isolated panel tests. Run python3.12 -B tools/test_training_panel.py in Linux."""
from contextlib import chdir
import fcntl
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import training_panel as panel
else:
    import training_panel as panel
from study_11_config import hyperparameters


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


def snapshot(cfg, **values):
    state = dict(config=cfg, owner=321, run="abc", phase="train", started="now",
                 step=21, updated=12, eta=345)
    state.update(values)
    prefix = "outputs/study-11" + panel.suffix(cfg)
    write(prefix + "-progress.js", panel.monitor.PREFIX + json.dumps(state) + ";\n")


def checkpoint(cfg, profile="split4"):
    model = Path("models/study-dual-11" + panel.suffix(cfg))
    recipe = {"profile": profile}
    if panel.suffix(cfg):
        recipe["hyperparameters"] = hyperparameters(cfg)
    write(model/"recipe.json", recipe)
    write(model/"expert-resume.pt", "fixture")
    return model


def request(action, cfg, run=None):
    return dict(action=action, confirm=action, config=cfg, run=run)


class PanelTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(patch.object(panel, "ROOT", Path.cwd()))
        self.enterContext(patch.object(panel, "cpu_name", return_value="CPU"))
        self.enterContext(patch.object(panel.monitor, "_started",
                                       side_effect=lambda pid: "now" if pid == 321 else None))
        self.popen = self.enterContext(patch.object(subprocess, "Popen"))
        self.popen.return_value.poll.return_value = None
        self.run_command = self.enterContext(patch.object(subprocess, "run"))
        self.env = dict(gpu="NVIDIA GeForce RTX 4070 Laptop GPU", total_mib=8188,
                        free_mib=6400, checks=[])
        self.inspect = self.enterContext(patch.object(panel, "inspect_environment", return_value=self.env))
        self.app = panel.Panel()
        self.cfg = panel.normalize({"profile": "split4"})
        self.custom = panel.normalize(dict(lr=0.0002, decay_lr=0.00002, weight_decay=0.05,
                                          grad_clip=0.8, interval=32, profile="resident8"))

    def test_presets_and_free_memory_boundaries(self):
        self.assertEqual(self.app.status()["defaults"], self.cfg)
        self.env.update(gpu="NVIDIA GeForce RTX 5090", total_mib=32768)
        self.assertEqual(self.app.status(refresh=True)["defaults"]["profile"], "resident8")
        for profile, gib in (("auto", 6), ("split4", 6), ("resident4", 19), ("resident8", 26)):
            with self.subTest(profile=profile):
                cfg = dict(profile=profile)
                self.env["free_mib"] = 1024*gib
                self.assertFalse(self.app.status(cfg, refresh=True)["blocks"])
                self.env["free_mib"] -= 1
                for action in ("probe", "train"):
                    with self.assertRaisesRegex(ValueError, f"{gib} GiB"):
                        self.app.action(request(action, cfg))
        self.popen.assert_not_called()

    def test_cpu_check_without_gpu_busy_and_bounded_logs(self):
        self.env.update(free_mib=None, checks=[dict(status="error", detail="无 GPU")])
        write("outputs/study-11-panel.log", "previous job\n")
        with self.assertRaisesRegex(ValueError, "无 GPU"):
            self.app.action(request("probe", self.cfg))
        result = self.app.action(request("check", self.cfg))
        self.assertTrue(result["busy"])
        self.assertEqual(result["state"]["phase"], "check")
        self.assertEqual(self.popen.call_args.args[0], ["bash", "tools/study11.sh", "check"])
        with self.assertRaises(ValueError):
            self.app.action(request("check", self.cfg))
        self.popen.assert_called_once()
        with self.app.job.path.open("a", encoding="utf-8") as stream:
            stream.write("已核对 110 条示范")
        self.popen.return_value.poll.return_value = 0
        result = self.app.status(self.cfg)
        self.assertFalse(result["busy"])
        self.assertEqual(result["state"]["log"], "已核对 110 条示范")
        self.assertEqual(result["job"]["code"], 0)
        self.assertIsNone(self.app.status(self.custom)["job"])
        write("long.log", "123456789")
        self.assertEqual(panel.tail(Path("long.log"), 4), "6789")

    def test_custom_launch_and_pause_exit_code(self):
        self.env.update(gpu="RTX 5090", total_mib=32768, free_mib=30000)
        for action in ("probe", "train"):
            with self.subTest(action=action):
                self.popen.return_value = Mock()
                self.popen.return_value.poll.return_value = None
                status = self.app.action(request(action, self.custom))
                self.assertTrue(status["busy"])
                self.assertEqual(status["config"], self.custom)
                self.assertEqual(status["state"]["phase"], "probe" if action == "probe" else "setup")
                cmd, = self.popen.call_args.args
                kwargs = self.popen.call_args.kwargs
                self.assertEqual(cmd, ["bash", "tools/study11.sh", action])
                self.assertEqual(json.loads(kwargs["env"]["SO101_PANEL_CONFIG"]), self.custom)
                self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
                self.assertTrue(kwargs["start_new_session"])
                self.assertIn(panel.suffix(self.custom), self.app.job.path.name)
                self.popen.return_value.poll.return_value = 75
                self.assertEqual(self.app.status(self.custom)["job"]["code"], 0 if action == "train" else 75)
        self.assertFalse(Path("outputs/study-11-panel.log").exists())

    def test_existing_locks_are_respected(self):
        for name in ("models/.study.lock", "outputs/study-05.lock"):
            with self.subTest(lock=name):
                write(name, "owner")
                with Path(name).open("r+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    self.assertTrue(self.app.status()["busy"])
                    with self.assertRaises(ValueError):
                        self.app.action(request("train", self.cfg))
                self.assertFalse(self.app.status()["busy"])
                self.assertEqual(Path(name).read_text(), "owner")
        self.popen.assert_not_called()

    def test_live_custom_run_and_pause_identity(self):
        snapshot(self.cfg, phase="paused", updated=19)
        snapshot(self.custom)
        status = self.app.status(self.cfg)
        self.assertEqual(status["config"], self.custom)
        self.assertEqual(status["state"]["eta"], 345)
        self.assertTrue(status["busy"])
        for cfg, run in ((self.cfg, "abc"), (self.custom, "old")):
            with self.assertRaises(ValueError):
                self.app.action(request("pause", cfg, run))
        self.run_command.assert_not_called()
        path = Path(status["state"]["output"]+"-pause.txt")
        self.run_command.side_effect = lambda *a, **kw: write(path, "abc")
        status = self.app.action(request("pause", self.custom, "abc"))
        self.assertEqual(status["state"]["phase"], "pausing")
        self.assertIsNone(status["state"]["eta"])
        self.assertFalse(Path("outputs/study-11-pause.txt").exists())
        self.assertEqual(self.run_command.call_args.args[0], ["bash", "tools/study11.sh", "pause"])
        self.assertEqual(json.loads(self.run_command.call_args.kwargs["env"]["SO101_PANEL_CONFIG"]),
                         self.custom)
        self.popen.assert_not_called()

    def test_stale_snapshot_and_checkpoint_signature(self):
        model = checkpoint(self.cfg)
        snapshot(self.cfg, started="old", saved=16, file=panel.monitor._signature(model))
        status = self.app.status()
        self.assertFalse(status["busy"])
        self.assertEqual(status["state"]["phase"], "stopped")
        self.assertIsNone(status["state"]["eta"])
        self.assertEqual(status["state"]["saved"], 16)
        write(model/"expert-resume.pt", "changed")
        self.assertIsNone(self.app.status()["state"]["saved"])
        for action in ("train", "pause"):
            with self.assertRaises(ValueError):
                self.app.action(request(action, self.cfg, "old"))
        self.run_command.assert_not_called()
        self.popen.assert_not_called()

    def test_recipe_discovery_and_resume_conflicts(self):
        model = checkpoint(self.custom, "resident8")
        snapshot(self.cfg, phase="paused")
        write("outputs/study-11-111111111111-progress.js",
              panel.monitor.PREFIX+json.dumps(dict(run="invalid", config=self.cfg))+";")
        self.assertEqual({r["tag"] for r in panel.catalog()}, {"", panel.suffix(self.custom)})
        auto = dict(self.custom, profile="auto")
        result = self.app.status(auto)
        self.assertEqual(result["minGiB"], 26)
        self.assertEqual(result["state"]["profile"], "resident8")
        self.env.update(total_mib=32768, free_mib=30000)
        with self.assertRaisesRegex(ValueError, "resident8"):
            self.app.action(request("train", dict(auto, profile="split4")))
        write(model/"recipe.json", {"profile": "resident8"})
        with self.assertRaisesRegex(ValueError, "超参数"):
            self.app.action(request("train", auto))
        self.popen.assert_not_called()

    def test_partial_log_and_protected_results(self):
        path = Path("models/study-dual-11/training.jsonl")
        write(path, '{"step":1,"loss":2}\n{"step":2,"loss":1,"lr":0.001}\n{"step":')
        state = self.app.status()["state"]
        self.assertEqual(state["step"], 2)
        self.assertEqual(state["series"], [2, 1])
        self.assertEqual(state["mean"], 1.5)
        self.assertIsNone(state["saved"])
        Path("outputs/study-11").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "断点"):
            self.app.action(request("train", self.cfg))
        self.popen.assert_not_called()

    def test_evaluation_and_done(self):
        model = checkpoint(self.cfg)
        write(model/"finished.json", {"step": 2048})
        self.assertEqual(self.app.status()["state"]["phase"], "paused")
        write("outputs/study-11/done.json", {"assessment": "评测已完成"})
        state = self.app.status()["state"]
        self.assertEqual((state["phase"], state["step"], state["evaluated"]), ("done", 2048, 64))
        self.assertEqual(state["hint"], "评测已完成")
        with self.assertRaises(ValueError):
            self.app.action(request("train", self.cfg))
        self.popen.assert_not_called()

    def test_loopback_http_contract(self):
        write("训练面板.html", "<title>训练面板</title>")
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), panel.Handler))
        server.panel = self.app
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"

        def call(path, body=None, **headers):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                if body is None:
                    conn.request("GET", path, headers=headers)
                else:
                    defaults = {"Origin": origin, "Content-Type": "application/json",
                                "X-Panel-Token": self.app.token}
                    conn.request("POST", path, json.dumps(body), defaults | headers)
                response = conn.getresponse()
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy"))
                raw = response.read()
                return response.status, (json.loads(raw) if path != "/" else raw.decode())
            finally:
                conn.close()

        self.assertEqual(call("/"), (200, "<title>训练面板</title>"))
        self.assertEqual(call("/api/identity"), (200, {"workspace": panel.WORKSPACE}))
        self.assertEqual(call("/api/status")[1]["token"], self.app.token)
        self.assertEqual(call("/api/status", {"config": self.custom})[1]["minGiB"], 26)
        self.assertEqual(call("/api/status", Host="localhost")[0], 403)
        self.assertEqual(call("/api/action")[0], 404)
        self.assertEqual(call("/models/recipe.json")[0], 404)
        valid = request("check", self.cfg)
        for headers in ({"Origin": "null"}, {"X-Panel-Token": "expired"}, {"Content-Type": "text/plain"}):
            self.assertEqual(call("/api/action", valid, **headers)[0], 403)
        for invalid in ([], {"action": "train"}, request("run", self.cfg), dict(valid, confirm="train"),
                        dict(valid, config={"path": "unknown"}), dict(valid, padding="x"*4097)):
            self.assertEqual(call("/api/action", invalid)[0], 400)
        self.popen.assert_not_called()
        self.assertEqual(call("/api/action", valid)[1]["job"]["action"], "check")
        self.popen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
