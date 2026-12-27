"""Exercise downloads without network access or CUDA."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adariskeval.core import assets_download as assets
from adariskeval.core import model_config as models


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "model.bin"
        self.part = self.dest.with_name("model.bin.part")
        env = patch.dict(os.environ, {"SML_OFFLINE": "0", "HF_ENDPOINT": assets.HUB})
        env.start()
        self.addCleanup(env.stop)
        self.url = assets.HUB + "/test"
        self.sha = sha256(b"abcdef").hexdigest()

    def get(self):
        assets.fetch(self.url, self.dest, self.sha, 6)

    def test_resume_and_reuse(self):
        self.part.write_bytes(b"abc")
        result = BytesIO(b"def")
        result.status = 206
        result.headers = {"Content-Range": "bytes 3-5/6"}
        with patch.object(assets, "urlopen", return_value=result) as call:
            self.get()
            self.get()
            call.assert_called_once()
            self.assertEqual(call.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        self.assertFalse(self.part.exists())

    def test_endpoint_ignoring_range(self):
        self.part.write_bytes(b"abc")
        result = BytesIO(b"abcdef")
        result.status = 200
        with patch.object(assets, "urlopen", return_value=result):
            self.get()
        self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_integrity_failure_does_not_replace_existing_file(self):
        self.dest.write_bytes(b"old")
        def broken(*args, **kwargs):
            result = BytesIO(b"ABCDEF")
            result.status = 200
            return result
        with patch.object(assets, "urlopen", broken), patch.object(assets.time, "sleep"):
            with self.assertRaises(RuntimeError):
                self.get()
        self.assertEqual(self.dest.read_bytes(), b"old")

    def test_offline_and_mirror(self):
        os.environ["SML_OFFLINE"] = "1"
        with patch.object(assets, "urlopen") as call:
            with self.assertRaises(RuntimeError):
                self.get()
            self.dest.write_bytes(b"abcdef")
            self.get()
            call.assert_not_called()
        os.environ["HF_ENDPOINT"] = "https://example.org/models/"
        self.assertEqual(assets.endpoint(self.url), "https://example.org/models/test")
        os.environ["HF_ENDPOINT"] = "http://example.org"
        with self.assertRaises(ValueError):
            assets.endpoint(self.url)

    def test_pins_and_only_selected_model(self):
        for key, (name, _, rev, weights) in models.MODELS.items():
            files = models.model_files(key)
            self.assertTrue(all(f"/{name}/resolve/{rev}/" in url and path.parent.name == name
                                for url, path, *_ in files))
            self.assertEqual({p.name: sha for _,p,sha,_,_ in files if p.suffix == ".safetensors"}, weights)
        with patch.object(models, "fetch") as mock_fetch:
            models.verify_model("1.5b", download=True)
            self.assertEqual([c.args for c in mock_fetch.call_args_list], models.model_files("1.5b"))

