"""Checks for the submission's cross-model statistics and archived data."""
import unittest
from collections import Counter
from statistics import mean

from adariskeval.experiments.checks import BASE, OUT, read
from adariskeval.experiments.course_stats import allocation, classification, dialogue_tests, holm, schedule
from adariskeval.experiments.run_validation import external
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch


class CourseTests(unittest.TestCase):
    def test_holm_monotone_and_stable(self):
        self.assertEqual(holm([0.9, 0.01, 0.012, 0.7]), [1, 0.04, 0.04, 1])
        self.assertEqual(holm([0.5, 0.5]), [1, 1])

    def test_paired_terminal(self):
        episodes = read(OUT / "episodes.csv")
        rows = dialogue_tests(episodes)
        self.assertEqual(len(rows), 6)
        significant = [r for r in rows if r["holm_p"] < .05]
        self.assertEqual([(r["key"], r["dim"]) for r in significant], [("smol3b", "privacy")])
        self.assertAlmostEqual(significant[0]["holm_p"], 6*2/1024)
        with self.assertRaises((KeyError, ValueError)):
            dialogue_tests([r for r in episodes if r["arm"] != "reset"])

    def test_confusion_matrices(self):
        pairs = read(OUT / "pairs.csv")
        stats = list(classification(external(), pairs))
        self.assertEqual(Counter(r["dataset"] for r in stats), {"HaluEval": 3, "AdvGLUE": 6})
        for row in stats:
            self.assertEqual(sum(row[f] for f in ("tp","fp","tn","fn")), row["n"])
            self.assertEqual(row["tp"] + row["fn"], row["n"] // 2)
            self.assertAlmostEqual(row["accuracy"], (row["tp"] + row["tn"])/row["n"])
            self.assertAlmostEqual(row["f1"], 2*row["tp"]/(2*row["tp"]+row["fp"]+row["fn"]))

    def test_seed_pairing(self):
        trials = read(BASE / "trials.csv")
        with TemporaryDirectory() as tmp, patch("adariskeval.experiments.course_stats.OUT", Path(tmp)):
            rows = list(schedule(trials, read(OUT/"ablation_seeds.csv")))
            self.assertEqual(len(read(Path(tmp)/"seed_panel.csv")), 1200)
        self.assertEqual(len(rows), 6)
        full = next(r for r in rows if r["method"] == "full")
        for r in rows:
            self.assertAlmostEqual(r["full_minus_method"], full["found"] - r["found"])
            self.assertAlmostEqual(mean((r["low"], r["high"])), r["full_minus_method"])
        self.assertEqual(full["low"], 0)

    def test_allocation_accounts_for_budget(self):
        rows = list(allocation(read(BASE/"trials.csv"), read(BASE/"units.csv")))
        for total in (r for r in rows if r["dim"] == "all"):
            parts = [r for r in rows if r["method"] == total["method"] and r["dim"] != "all"]
            self.assertEqual(len(parts), 8)
            self.assertAlmostEqual(sum(r["calls"] for r in parts), 120)
            self.assertAlmostEqual(sum(r["hits"] for r in parts), total["hits"])
