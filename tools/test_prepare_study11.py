"""Offline fixtures. Run python3 -B tools/test_prepare_study11.py."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

if __package__:
    from . import prepare_study11 as data
else:
    import prepare_study11 as data


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "中文 项目"
        self.root.mkdir()
        self.zip = self.root / data.ARCHIVE
        self.files = {name: name.encode() for name in data.FIXED}
        rows = []
        for i in range(data.NUM_DEMOS):
            name = f"outputs/study-data-11/demo-{i}.npz"
            self.files[name] = str(i).encode()
            rows.append(dict(file=name, sha256=sha256(self.files[name]).hexdigest()))
        self.files[data.INDEX] = json.dumps(dict(episodes=rows)).encode()
        self.last = name
        self.enterContext(patch.dict(data.FIXED, {k: sha256(self.files[k]).hexdigest() for k in data.FIXED}))
        self.network = self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("network")))
        self.pin()

    def pin(self):
        with zipfile.ZipFile(self.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for name, content in self.files.items():
                z.writestr(name, content)
        self.enterContext(patch.object(data, "ARCHIVE_SHA", data.digest(self.zip)))

    def test_download_reuse_and_repair(self):
        self.network.side_effect = None
        self.network.return_value = io.BytesIO(self.zip.read_bytes())
        self.zip.unlink()
        data.prepare(self.root)
        self.assertEqual(self.network.call_args.args[0].full_url, data.URL)
        (self.root / self.last).unlink()
        data.prepare(self.root)
        self.zip.unlink()
        data.prepare(self.root)
        data.prepare(self.root, check=True)
        self.network.assert_called_once()
        for name, content in self.files.items():
            self.assertEqual((self.root / name).read_bytes(), content)

    def test_read_only_missing(self):
        with self.assertRaisesRegex(ValueError, "缺少"):
            data.prepare(self.root, check=True)
        self.assertEqual(list(self.root.iterdir()), [self.zip])

    def test_conflict_preserved_before_import(self):
        path = self.root / self.last
        path.parent.mkdir(parents=True)
        path.write_bytes(b"my work")
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            data.prepare(self.root)
        self.assertEqual(path.read_bytes(), b"my work")
        self.assertFalse((self.root / data.INDEX).exists())
        self.assertFalse((self.root / "models").exists())

    def test_bad_hash_no_writes(self):
        self.zip.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            data.prepare(self.root)
        self.assertEqual(list(self.root.iterdir()), [self.zip])

    def test_invalid_last_member_not_published(self):
        self.files[self.last] = b"wrong"
        self.pin()
        with self.assertRaisesRegex(ValueError, "内容校验失败"):
            data.prepare(self.root)
        self.assertEqual(list(self.root.iterdir()), [self.zip])

    def test_reject_traversal(self):
        self.files["../escape"] = self.files.pop(self.last)
        self.pin()
        with self.assertRaisesRegex(ValueError, "路径"):
            data.prepare(self.root)
        self.assertFalse((self.root.parent / "escape").exists())
        self.assertEqual(list(self.root.iterdir()), [self.zip])

    def test_reject_linked_directory(self):
        (self.root / "outputs").symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "链接"):
            data.prepare(self.root)
        self.assertFalse((self.root.parent / "study-data-11").exists())

    def test_local_reference_read_only_then_copy(self):
        data.prepare(self.root)
        self.zip.unlink()
        old, new = self.root / data.LOCAL_REFERENCE, self.root / data.REFERENCE
        old.parent.mkdir()
        new.rename(old)
        data.prepare(self.root, check=True)
        self.assertFalse(new.exists())
        data.prepare(self.root)
        self.assertTrue(new.is_file() and not new.samefile(old))
        self.assertEqual(old.read_bytes(), new.read_bytes())

    def test_failed_download(self):
        self.zip.unlink()
        self.network.side_effect = OSError("offline")
        with self.assertRaisesRegex(ValueError, "一体包"):
            data.prepare(self.root)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
