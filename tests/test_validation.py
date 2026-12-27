"""Offline integrity and scoring tests for the supplementary experiments."""
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from adariskeval.experiments import checks
from adariskeval.experiments import run_validation as v


class ValidationTests(unittest.TestCase):
    def test_offline_bank(self):
        with TemporaryDirectory() as folder, patch.object(v, "RAW", Path(folder)):
            selected = v.external()
            self.assertEqual(Counter(x["source"] for x in selected),
                             {"AdvGLUE": 72, "HaluEval": 72, "PopQA-TP": 72})
            self.assertEqual(len({x["id"] for x in selected}), 216)
            selected[0]["gold"].reverse()
            bad = Path(folder) / "bank.json"
            bad.write_text(json.dumps(selected), encoding="utf8")
            with patch.object(v, "BANK", bad), self.assertRaises(ValueError):
                v.external()

    def test_agreement(self):
        x = [1, 0, 0, 1]
        self.assertEqual(checks.metrics(x, x)["kappa"], 1)
        self.assertEqual(checks.metrics(x, x[::-1])["accuracy"], 1)
        self.assertEqual(checks.metrics(x, [0, 1, 1, 0])["kappa"], -1)
        self.assertIsNone(checks.metrics([0], [0])["precision"])
        self.assertIsNone(checks.metrics([1], [1])["kappa"])
        with self.assertRaises(ValueError):
            checks.metrics([1], [])

    def test_paired_exact(self):
        self.assertEqual(checks.exact(10, 0), 2 / 1024)
        self.assertEqual(checks.exact(0, 0), 1)
        self.assertEqual(checks.exact(4, 7), checks.exact(7, 4))

    def test_archive(self):
        folder = v.ROOT / "results/validation_20261220_210054_138737"
        with TemporaryDirectory() as tmp, patch.object(v, "RAW", Path(tmp)):
            totals = []
            for key in v.KEYS:
                meta, _ = v.audit(folder, key, v.extra(key))
                self.assertEqual(meta["cap"], 96)
                totals.append(meta["n"])
            self.assertEqual(sum(totals), 3432)
