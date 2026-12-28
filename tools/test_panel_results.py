"""Isolated, CPU-only checks for the two models' local results panel."""
from contextlib import chdir
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

if __package__:
    from . import training_panel as panel
    from .test_training_panel import write
else:
    import training_panel as panel
    from test_training_panel import write


class ResultsTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(patch.object(panel, "ROOT", Path.cwd()))
        launch = self.enterContext(patch.object(panel.subprocess, "Popen"))
        self.addCleanup(launch.assert_not_called)
        self.app = panel.Panel()
        self.jepa = dict(panel.jepa.DEFAULTS)

    def results(self, cfg=None, **opts):
        return self.app.results(dict(config=cfg or {}, **opts))

    def test_untrained_and_stage_files(self):
        write("models/study-dual-08/step-2048.safetensors", "parent")
        write("models/vla-jepa-ik-02/expert-640.safetensors", "parent")
        write("outputs/vla-jepa-so101/snack01/demonstrations/index.json", "{}")
        for cfg in ({}, self.jepa):
            result = self.results(cfg)
            for key in ("weights", "log", "checkpoint", "videos", "reports", "hasHistory"):
                self.assertFalse(result[key])
        model = Path("models/study-dual-11")
        for name in ("step-1.safetensors", "step-256.safetensors", "expert-resume.pt",
                     "training.jsonl", "expert-resume.tmp", "other.safetensors"):
            write(model/name, name)
        write(model/"step-512.safetensors", "")
        result = self.results()
        self.assertEqual([w["step"] for w in result["weights"]], [256, 1])
        self.assertFalse(result["weights"][0]["final"])
        self.assertEqual(result["checkpoint"]["name"], "expert-resume.pt")
        self.assertEqual(result["log"]["name"], "training.jsonl")
        self.assertNotIn("saved", result)

    def test_custom_pi05_paired_and_clips(self):
        cfg = dict(lr=.000125)
        tag = panel.suffix(cfg)
        out = Path("outputs/study-11"+tag)
        write(Path("models/study-dual-11"+tag)/"step-2048.safetensors", "final")
        write(out/"comparison.json", dict(count_per_version=32, assessment="开发集",
              totals={"11": dict(strict_grasp=3), "09": dict(strict_grasp=2)}))
        for folder in ("dev-2048", "reference-09-2048"):
            batch = out/folder/"noise-201-swap"
            write(batch/"report.json", dict(trials=[dict(target="apple", video="apple-swap.mp4",
                                                        physics=dict(selected="apple", items={"apple":{"held_seconds":.1}})),
                                                   dict(target="banana", video="banana-swap.mp4")]))
            write(batch/"apple-swap.mp4", "video")
        result = self.results(cfg)
        self.assertTrue(result["weights"][0]["final"])
        self.assertEqual([r["totals"]["strict_grasp"] for r in result["reports"]], [3, 2])
        self.assertEqual([v["group"] for v in result["videos"]], [r["title"] for r in result["reports"]])
        self.assertEqual(len({v["file"]["url"] for v in result["videos"]}), 2)
        self.assertEqual(result["videos"][0]["report"]["name"], "report.json")
        trial = result["videos"][0]["trials"][0]
        self.assertEqual(trial["held_seconds"], .1)
        self.assertNotIn("strict_grasp", trial)
        self.assertFalse(self.results(cfg, summary=True)["videos"])
        self.assertFalse(self.results()["weights"])
        self.assertFalse(self.results()["reports"])

    def test_partial_comparison_keeps_file_but_does_not_claim_completion(self):
        totals = {"11": dict(strict_grasp=2), "09": dict(strict_grasp=1)}
        for report in (dict(totals={"11": totals["11"]}), dict(totals=totals, complete=False),
                       dict(totals=totals, count_per_version=24)):
            with self.subTest(report=report):
                write("outputs/study-11/comparison.json", report)
                rows = self.results()["reports"]
                self.assertTrue(rows)
                self.assertEqual(rows[0]["file"]["name"], "comparison.json")
                self.assertFalse(any(row["complete"] or row["totals"] for row in rows))

    def test_pi05_history_preserves_independent_denominator(self):
        scores = [dict(name=t, count=4, strict_grasp=int(t == "apple")) for t in panel.jepa.TASKS]
        write("outputs/study-09/weighted-2048/development.json", dict(complete=True, scores=scores))
        write("outputs/study-09/weighted-512/development.json", dict(complete=False, scores=scores[:1]))
        write("outputs/study-09/weighted-256/development.json", "{")
        base = Path("outputs/study-grasp-tests/81000")
        write(base/"commit.json", dict(source=dict(file="models/study-dual-09/step-1024.safetensors")))
        write(base/"trials/report.json", dict(count=20, totals=dict(strict_grasp=2),
              trials=[dict(video="000-81000.mp4")]+[dict(video=None)]*19))
        write(base/"trials/000-81000.mp4", "clip")
        self.assertTrue(self.results()["hasHistory"])
        self.assertFalse(self.results()["reports"])
        result = self.results(history=True)
        dev, partial, cert = result["reports"]
        self.assertEqual((dev["kind"], dev["n"], dev["totals"]["strict_grasp"]), ("dev", 32, 1))
        self.assertFalse(partial["complete"])
        self.assertFalse(partial["totals"])
        self.assertTrue(result["issues"])
        self.assertEqual((cert["kind"], cert["n"], cert["totals"]["strict_grasp"]), ("cert", 20, 2))
        self.assertEqual([v["group"] for v in result["videos"]], [cert["title"]])

    def test_jepa_fits_and_optional_simulation_are_separate(self):
        cfg = dict(self.jepa, grad_clip=1.2)
        model, out = panel.jepa.paths(cfg)
        write(model/"finished.json", dict(weights=[dict(step=2304, sha256="recorded")]))
        for step in (1024, 2304):
            write(model/f"expert-{step}.safetensors", "weights")
            write(model/f"fit-{step}.json", dict(windows=939, mae=.01))
        fits = self.results(cfg)
        self.assertEqual([w["step"] for w in fits["weights"]], [2304, 1024])
        self.assertEqual([r["mae"] for r in fits["reports"]], [.01, .01])
        self.assertTrue(all("totals" not in r for r in fits["reports"]))
        self.assertFalse(self.results(self.jepa)["reports"])
        folder = out/"development"
        report = dict(complete=True, expert=dict(step=2304, sha256="recorded"),
                      totals=dict(n=32, strict_grasp=0), by_task={k: dict(n=4) for k in panel.jepa.TASKS},
                      results=[dict(target="apple", video="videos/apple.webm")])
        write(folder/"report.json", report)
        write(folder/"videos/apple.webm", "clip")
        result = self.results(cfg)
        self.assertEqual([r["kind"] for r in result["reports"]], ["fit", "fit", "dev"])
        self.assertEqual(result["reports"][-1]["totals"]["strict_grasp"], 0)
        self.assertEqual([v["target"] for v in result["videos"]], ["apple"])
        report["expert"]["sha256"] = "different"
        write(folder/"report.json", report)
        changed = self.results(cfg)
        self.assertTrue(changed["issues"])
        self.assertFalse(changed["videos"])
        self.assertEqual(len(changed["reports"]), 2)

    def test_legacy_jepa_artifacts_stay_in_history(self):
        write("models/vla-jepa-snacks-01/resume.pt", "old")
        write("models/vla-jepa-snacks-01/train.jsonl", "log")
        write("outputs/vla-jepa-so101/snack01-videos/development-group-0.mp4", "old clip")
        write("outputs/vla-jepa-so101/snack01-videos/development-group-0.json",
              dict(original=[dict(folder="snack01/development/case1", sha256="first")]))
        write("outputs/vla-jepa-so101/snack01/development/report.json", dict(results=[
            dict(target="apple", id="case1", trajectory_sha256="first", strict_grasp=False),
            dict(target="apple", id="case1", trajectory_sha256="other", strict_grasp=True)]))
        self.assertFalse(self.results(self.jepa)["videos"])
        old = self.results(self.jepa, history=True)
        self.assertEqual(old["checkpoint"]["name"], "resume.pt")
        self.assertEqual(old["log"]["name"], "train.jsonl")
        self.assertEqual(len(old["videos"]), 1)
        self.assertEqual([t["strict_grasp"] for t in old["videos"][0]["trials"]], [False])
        self.assertFalse(self.results(history=True)["videos"])

    def test_local_panel_http(self):
        write("训练面板.html", "panel")
        write("models/vla-jepa-snacks-02/expert-1024.safetensors", "weight")
        write("outputs/jepa-snacks-02/videos/first.mp4", "abcdef")
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), panel.Handler))
        server.panel = self.app
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        headers = {"Origin": f"http://127.0.0.1:{server.server_port}", "Content-Type": "application/json",
                   "X-Panel-Token": self.app.token}

        def call(path, body=None, **extra):
            conn = HTTPConnection(*server.server_address, timeout=3)
            try:
                if body is None:
                    conn.request("GET", path, headers=extra)
                else:
                    conn.request("POST", path, json.dumps(body), headers | extra)
                res = conn.getresponse()
                return res.status, res.headers, res.read()
            finally:
                conn.close()

        self.assertIn("media-src 'self'", call("/")[1]["Content-Security-Policy"])
        body = dict(config=self.jepa)
        for invalid in ({"Origin": "null"}, {"X-Panel-Token": "expired"}, {"Host": "localhost"}):
            self.assertEqual(call("/api/results", body, **invalid)[0], 403)
        self.assertEqual(call("/api/results", dict(config={"path": "some-folder"}))[0], 400)
        status, _, data = call("/api/results", body)
        self.assertEqual(status, 200)
        result = json.loads(data)
        status, meta, raw = call(result["weights"][0]["url"])
        self.assertEqual((status, raw), (200, b"weight"))
        self.assertIn("attachment", meta["Content-Disposition"])
        status, meta, raw = call(result["videos"][0]["file"]["url"], Range="bytes=1-3")
        self.assertEqual((status, meta["Content-Type"], raw), (206, "video/mp4", b"bcd"))
        with patch.object(panel.panel_files, "open_folder") as reveal:
            self.assertEqual(call("/api/folder", body)[0], 400)
            reveal.assert_not_called()
            self.assertEqual(call("/api/folder", dict(body, confirm="folder"))[0], 200)
            reveal.assert_called_once_with(panel.ROOT, Path("models/vla-jepa-snacks-02"))

    def test_older_panel_fallback_is_limited_to_same_workspace(self):
        with patch.object(panel, "ThreadingHTTPServer") as server, patch.object(panel, "HTTPConnection") as conn:
            reply = conn.return_value.getresponse.return_value
            reply.read.return_value = json.dumps({"workspace": "different"})
            server.side_effect = OSError()
            with self.assertRaises(SystemExit):
                panel.listen()
            self.assertEqual(server.call_count, 1)
            reply.read.return_value = json.dumps({"workspace": panel.WORKSPACE})
            reply.getheader.side_effect = [None, "1"]
            self.assertEqual(panel.listen(), (None, "http://127.0.0.1:8712/"))
            self.assertEqual(server.call_count, 3)
            reply.getheader.side_effect = ["1"]
            self.assertEqual(panel.listen(), (None, "http://127.0.0.1:8711/"))


if __name__ == "__main__":
    unittest.main()
