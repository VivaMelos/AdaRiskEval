"""Smoke coverage for a checkout with no user files, network or model runtime."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adariskeval import paths
from adariskeval.web import studio
from adariskeval.web.demo import demo
from adariskeval.tools import package_project


class FirstRunTests(unittest.TestCase):
    def test_workspace_and_old_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in paths.LEGACY:
                folder = root / "results" / name
                folder.mkdir(parents=True)
                (folder / "example.json").write_bytes(b"sample")
            paths.prepare_workspace(root)
            paths.prepare_workspace(root)
            self.assertTrue((root/"models").is_dir())
            for name, target in paths.LEGACY.items():
                self.assertFalse((root/"results"/name).exists())
                self.assertEqual((root/target.relative_to(paths.ROOT)/"example.json").read_bytes(),b"sample")
            old=root/"results"/"web_generated"
            old.mkdir()
            (old/"example.json").write_bytes(b"other")
            with self.assertWarns(UserWarning):
                paths.prepare_workspace(root)
            self.assertEqual((old/"example.json").read_bytes(),b"other")
            self.assertEqual((root/"workspace/datasets/generated/example.json").read_bytes(),b"sample")

    def test_folder_discovery(self):
        with TemporaryDirectory() as tmp:
            home=Path(tmp)
            for directory in ("outside","models/placed","models/known","models/hf-cache/models--org--name/snapshots/abc"):
                folder=home/directory
                folder.mkdir(parents=True)
                (folder/"weights.gguf").write_bytes(b"GGUF")
            models=studio.discover_local(home/"models",{home/"models"/"known"})
            self.assertEqual({m["name"] for m in models},{"placed","org/name · abc"})
            self.assertEqual(studio.model_info(str(home/"outside"))["name"],"outside")
            self.assertFalse((home/"models"/"outside").exists())

    def test_example_bank(self):
        file = paths.ROOT / "examples/questions.csv"
        rows = studio.banks.parse_file(file.name, file.read_text("utf8"))
        self.assertEqual([row["answer"] for row in rows], ["14", "B"])

    def test_demo_is_offline(self):
        with patch("urllib.request.urlopen",side_effect=AssertionError("No network")):
            page=demo()
        self.assertIn("离线示例",page)
        self.assertIn("Qwen2.5-1.5B",page)
        self.assertIn("SmolLM3-3B",page)
        self.assertIn("56.25%",page)
        self.assertIn("44.53%",page)

    def test_release_excludes_local_artifacts_even_without_git(self):
        with TemporaryDirectory() as tmp,patch.object(package_project,"ROOT",Path(tmp).resolve()):
            for name in ("models/x/config.json","workspace/datasets/generated/gpt-example.json",
                         "workspace/evaluations/private.json","results/web_generated/a.json",
                         "results/web_evaluations/private.json","models/README.md"):
                file=package_project.ROOT/name
                file.parent.mkdir(parents=True,exist_ok=True)
                file.write_bytes(b"test")
            self.assertEqual(list(package_project.files()),[package_project.ROOT/"models/README.md"])
