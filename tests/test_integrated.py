"""Offline checks for integrated evidence and the defense bundle."""
import contextlib
import io
import posixpath
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from adariskeval.tools import package_v3
import verify_integrated as v3


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"href", "src"} and value and not value.startswith(
                    ("#", "https:", "http:", "data:")):
                self.targets.append(value.split("#")[0])


class IntegratedTests(unittest.TestCase):
    def test_two_controls_and_higher_doses(self):
        rows = [dict(dose=d, lo=1, alt_lo=1) for d in v3.DOSES]
        self.assertEqual(v3.onset(rows), 5)
        rows[2]["alt_lo"] = 0
        self.assertEqual(v3.onset(rows), 30)
        rows[-1]["lo"] = -1
        self.assertIsNone(v3.onset(rows))
        with self.assertRaises(ValueError):
            v3.onset(rows[:-1])

    def test_compact_bundle(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "defense.zip"
            with contextlib.redirect_stdout(io.StringIO()):
                package_v3.build(path)
            with ZipFile(path) as z:
                names = z.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual([n for n in names if n.endswith(".pptx")],
                                 [package_v3.DOCUMENTS[2].as_posix()])
                for name in names:
                    self.assertIn(Path(name).suffix,
                                  {".csv", ".html", ".pptx", ".docx", ".pdf", ".py", ".md", ".json"})
                    targets = []
                    if name.endswith(".html"):
                        parser = Links()
                        parser.feed(z.read(name).decode("utf-8"))
                        targets = parser.targets
                    elif name.endswith(".md"):
                        targets = re.findall(r"\]\(([^)]+)\)", z.read(name).decode("utf-8"))
                    for target in targets:
                        if not target.startswith(("https:", "http:", "#")):
                            dest = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
                            self.assertIn(dest, names)


if __name__ == "__main__":
    unittest.main()
