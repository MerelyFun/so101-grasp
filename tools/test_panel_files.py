"""Isolated transfer tests with a loopback server and synthetic data (Ubuntu/WSL)."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

if __package__:
    from .panel_files import FileStore, open_folder
else:
    from panel_files import FileStore, open_folder


class FileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.files = FileStore(self.root)
        self.weights = Path("models/run/step-2048.safetensors")
        self.video = Path("outputs/run/苹果.mp4")
        for path in (self.weights, self.video):
            (self.root/path).parent.mkdir(parents=True)
            (self.root/path).write_bytes(b"0123456789")

    def request(self, url, byte_range=None, method="GET"):
        if not hasattr(self, "server"):
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(handler):
                    self.files.send(handler)

                do_HEAD = do_GET

            self.server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
            thread = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            self.addCleanup(thread.join, 2)
            self.addCleanup(self.server.shutdown)
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, url, headers={} if byte_range is None else {"Range": byte_range})
            response = conn.getresponse()
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            self.assertEqual(response.getheader("Cross-Origin-Resource-Policy"), "same-origin")
            self.assertEqual(response.getheader("X-Content-Type-Options"), "nosniff")
            return response.status, response.headers, response.read()
        finally:
            conn.close()

    def test_session_urls_and_checkpoint_replacement(self):
        item = self.files.info(self.weights)
        self.assertEqual((item["name"], item["size"]), (self.weights.name, 10))
        self.assertEqual(item["mtime"], (self.root/self.weights).stat().st_mtime)
        url = item["url"]
        self.assertNotIn("step", url)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(self.files.info, [self.weights]*16)), [item]*16)
        for bad in (FileStore(self.root).info(self.weights)["url"], url+"?path=x",
                    "/api/file/"+str(self.weights), "/api/file/.."):
            self.assertEqual(self.request(bad)[0], 404)
        status, headers, body = self.request(url)
        self.assertEqual((status, body), (200, b"0123456789"))
        self.assertIn('attachment; filename="step-2048.safetensors"', headers["Content-Disposition"])
        newer = self.root/"next"
        newer.write_bytes(b"9876543210")
        newer.replace(self.root/self.weights)
        self.assertEqual(self.request(url)[0], 404)
        self.assertEqual(self.request(self.files.info(self.weights)["url"])[2], b"9876543210")

    def test_video_seeking_and_headers(self):
        url = self.files.info(self.video)["url"]
        status, headers, body = self.request(url, method="HEAD")
        self.assertEqual((status, body, headers["Content-Length"]), (200, b"", "10"))
        self.assertEqual(headers["Content-Type"], "video/mp4")
        self.assertTrue(headers["Content-Disposition"].startswith("inline;"))
        self.assertIn("filename*=UTF-8''%E8%8B%B9%E6%9E%9C.mp4", headers["Content-Disposition"])
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        for value, interval, expected in (("1-3", "1-3", b"123"), ("7-", "7-9", b"789"),
                                          ("9-100", "9-9", b"9"), ("-2", "8-9", b"89"),
                                          ("-11", "0-9", b"0123456789")):
            status, headers, body = self.request(url, "bytes="+value)
            self.assertEqual((status, body), (206, expected))
            self.assertEqual(headers["Content-Range"], f"bytes {interval}/10")
            self.assertEqual(int(headers["Content-Length"]), len(expected))
        for invalid in ("bytes=2-1", "bytes=-0", "bytes=10-", "bytes=0-1,8-9", "bytes=-", "bytes=abc"):
            status, headers, body = self.request(url, invalid)
            self.assertEqual((status, body, headers["Content-Range"]), (416, b"", "bytes */10"))

    def test_large_sparse_checkpoint(self):
        path = Path("models/run/expert-resume.pt")
        with (self.root/path).open("wb") as stream:
            stream.seek(2**31)
            stream.write(b"end")
        item = self.files.info(path)
        self.assertEqual(item["size"], 2**31+3)
        self.assertEqual(self.request(item["url"], "bytes=-3")[2], b"end")

    def test_reject_non_regular_and_linked_paths(self):
        granted = self.files.info(self.weights)
        folder = self.root/self.weights.parent
        (folder/"zero.pt").touch()
        (folder/"dir.pt").mkdir()
        (folder/"extra.txt").write_text("unrelated")
        (folder/"alias.pt").symlink_to(self.root/self.weights)
        os.mkfifo(folder/"pipe.pt")
        for name in ("zero.pt", "dir.pt", "extra.txt", "alias.pt", "pipe.pt"):
            self.assertIsNone(self.files.info(self.weights.parent/name))
        for bad in (self.root/self.weights, "outputs/../"+str(self.weights), "unknown/file.pt", None):
            self.assertIsNone(self.files.info(bad))
        moved = folder.rename(folder.with_name("archived"))
        folder.symlink_to(moved, target_is_directory=True)
        self.assertIsNone(self.files.info(self.weights))
        self.assertEqual(self.request(granted["url"])[0], 404)

    def test_read_registered_json_only(self):
        path = Path("outputs/run/report.json")
        full = self.root/path
        full.write_bytes(b'{"metric": 0.5}')
        item = self.files.info(path)
        self.assertEqual(self.files.read_json(item), {"metric": .5})
        for data in (b"[]", b"{", b'{"metric":NaN}', b'{"metric":1e900}',
                     b'{"x":1}' + b" "*(4*1024**2)):
            full.write_bytes(data)
            self.assertEqual(self.files.read_json(self.files.info(path)), {})
        full.write_bytes(b'{"new": true}')
        (self.root/self.weights).write_bytes(full.read_bytes())
        for invalid in (item, None, {"url": []}, self.files.info(self.weights)):
            self.assertEqual(self.files.read_json(invalid), {})

    @patch("subprocess.Popen")
    @patch("subprocess.run")
    def test_open_folder_only_when_local(self, run, launch):
        folder = self.weights.parent
        with patch.dict(os.environ, {"WSL_DISTRO_NAME": "Ubuntu"}, clear=True):
            run.return_value.stdout = "E:\\work space\\models\\run\n"
            open_folder(self.root, folder)
            self.assertEqual(run.call_args.args[0], ["wslpath", "-w", str(self.root/folder)])
            self.assertEqual(launch.call_args.args[0], ["explorer.exe", run.return_value.stdout.strip()])
        with patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True):
            open_folder(self.root, folder)
            self.assertEqual(launch.call_args.args[0], ["xdg-open", str(self.root/folder)])
            link = Path("outputs/link")
            (self.root/link).symlink_to(self.root/folder, target_is_directory=True)
            for bad in (self.weights, "outputs/../models/run", link, self.root/folder, "unknown", None):
                with self.assertRaises(ValueError):
                    open_folder(self.root, bad)
        self.assertEqual(launch.call_count, 2)


if __name__ == "__main__":
    unittest.main()
