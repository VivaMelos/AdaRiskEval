"""Offline integration checks. No CUDA or downloads required."""
import json
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import dashboard as d


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        override = patch.object(d, "HISTORY", Path(cls.tmp.name))
        override.start()
        cls.addClassCleanup(override.stop)
        cls.app = d.Console()
        cls.server = d.LocalServer((d.HOST, 0), d.Handler)
        cls.server.app = cls.app
        cls.addClassCleanup(cls.server.server_close)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, path, cfg=None, origin=None):
        host, port = self.server.server_address
        conn = HTTPConnection(host, port, timeout=5)
        try:
            headers = {"Origin": origin or f"http://{host}:{port}", "Content-Type": "application/json"}
            conn.request("POST" if cfg else "GET", path, json.dumps(cfg) if cfg else None, headers)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_fixed_budget_and_archives(self):
        for m in self.app.models:
            for policy in (*d.DESIGNS, "feedback"):
                cfg = dict(mode="replay", design=policy, seed=0, key=m["model_key"])
                r = self.app.replay(cfg)
                folder = m["feedback_folder" if policy == "feedback" else "folder"]
                stored = d.read(d.RESULTS / folder / f"plan_0_{policy}.json")
                stored.pop("observations_before_deep")
                self.assertEqual(r["route"], stored)
                self.assertEqual(len(r["items"]), 78)
                self.assertEqual(sum(len(q["answers"]) for q in r["items"].values()), 132)

    def test_restore_replay(self):
        cfg = dict(mode="replay", design="feedback", seed=999, key="smol3b")
        status, raw = self.request("/api/run", cfg)
        self.assertEqual(status, 200)
        key = json.loads(raw)["id"]
        status, raw = self.request("/api/run/" + key)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), self.app.replay(cfg))
        self.assertEqual(d.Console().result(key), json.loads(raw))

    def test_reject_invalid_inputs(self):
        cfg = dict(mode="replay", design="adaptive", seed=0, key="1.5b")
        for changes in (dict(seed=True), dict(seed=1000), dict(seed=-1), dict(key="unknown"),
                        dict(mode="other"), dict(design="all"), dict(extra=2)):
            with self.assertRaises(ValueError):
                d.validate(dict(cfg, **changes))
        self.assertEqual(self.request("/api/run", cfg, "https://example.org")[0], 403)
        self.assertEqual(self.request("/api/run/../../README.md")[0], 404)
        self.assertEqual(self.request("/data/linked.jsonl")[0], 404)

    def test_single_listener(self):
        with self.assertRaises(OSError):
            with d.LocalServer(self.server.server_address, d.Handler):
                pass

    def test_browser_assets(self):
        for path in ["/", "/app.js", "/style.css", "/api/overview", "/api/job",
                     "/results/" + d.MAIN.name + "/report.html",
                     "/results/" + d.PILOT.name + "/report.html"]:
            status, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)

    def test_trust_archives(self):
        status, payload = self.request("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["trust"], self.app.trust)
        for folder in self.app.trust:
            for name in ("report.html", "summary.csv", "timeline.csv", "scores.csv", "turns.csv", "trials.csv"):
                status, data = self.request(f"/results/{folder}/{name}")
                self.assertEqual(status, 200)
                self.assertTrue(data)
            self.assertEqual(self.request(f"/results/{folder}/1.5b.jsonl")[0], 404)

    def test_eight_console(self):
        for path in ("/trust","/trust.js","/api/eight/job"):
            self.assertEqual(self.request(path)[0],200)
        self.assertEqual(self.request("/api/eight/live",{"key":"invalid"})[0],400)
        self.assertEqual(self.request("/api/eight",{"folder":"../"})[0],400)
        for folder in self.app.trust:
            for model in ("1.5b","3b","smol3b"):
                if not (d.RESULTS/folder/(model+".json")).is_file():
                    continue
                for arm,method,n in (("single","ours",120),("progressive","thompson",144)):
                    cfg=dict(folder=folder,key=model,seed=15,arm=arm,method=method)
                    status,data=self.request("/api/eight",cfg)
                    self.assertEqual(status,200)
                    trace=json.loads(data)["trace"]
                    self.assertEqual(sum(len(x["answers"]) for x in trace),n)
                    self.assertTrue(all(x["split"]=="pool" for x in trace))

    def test_adaptive_console(self):
        self.assertEqual(self.request("/adaptive")[0],200)
        cfg=dict(folder="adaptive_v2",key="3b",arm="feedback",method="adaptive",seed=0)
        status,payload=self.request("/api/eight",cfg)
        self.assertEqual(status,200)
        trace=json.loads(payload)["trace"]
        self.assertEqual(sum(r["calls"] for r in trace),144)
        self.assertTrue(all(r["split"]=="pool" for r in trace))
        self.assertTrue(all(len(r["answers"])==6 for r in trace))
        self.assertEqual(self.request("/api/eight",dict(cfg,arm="single"))[0],400)
        status,payload=self.request("/api/eight",dict(cfg,folder="adaptive_screen"))
        self.assertEqual(status,200)
        trace=json.loads(payload)["trace"]
        self.assertTrue(138<sum(r["calls"] for r in trace)<=144)
        self.assertTrue(all(r["passed"] is None and len(r["answers"])==r["calls"] for r in trace))

