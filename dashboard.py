"""Offline evaluation dashboard. The HTTP process never imports Torch."""
import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter
from urllib.parse import urlsplit

from linked_analysis import audit, evaluate_route, read
from linked_protocol import (ARMS, ROOT, SHA, SCAN, DEPTH, DESIGNS, NAMES, check,
                             digest, feedback_plan, messages, plan, read_pool)
from model_config import MODELS, model_files

RESULTS = ROOT / "results"
MAIN = RESULTS / "integration_20261214_031833_921242"
PILOT = RESULTS / "three_models_20261214_030612_581519"
HISTORY = RESULTS / "dashboard_runs"
ASSETS = ROOT / "dashboard"
HOST = "127.0.0.1"
BUDGET = SCAN + DEPTH * len(ARMS)


def validate(cfg):
    check(isinstance(cfg, dict) and set(cfg) == {"key", "design", "seed", "mode"}, "配置字段不完整")
    check(isinstance(cfg["key"], str) and cfg["key"] in MODELS, "未知模型")
    check(cfg["design"] in (*DESIGNS, "feedback"), "未知策略")
    check(type(cfg["seed"]) is int and 0 <= cfg["seed"] <= 999, "种子必须是 0 到 999 的整数")
    check(cfg["mode"] in ("replay", "live"), "未知运行方式")


def experiment(cfg, bank, pools, observe):
    """The policy can request only one new item's observations at a time."""
    seen = {}

    def ask(k):
        if k not in seen:
            seen[k] = observe(k)
        return seen[k]

    policy = cfg["design"]
    route = plan(pools, lambda k: ask(k)["first"], cfg["seed"],
                 "adaptive" if policy == "feedback" else policy)
    check(len(seen) == SCAN, "Scan budget mismatch")
    if policy == "feedback":
        route = feedback_plan(pools, route, ask)
    for k in route["selected"]:
        ask(k)
    check(len(seen) == SCAN + DEPTH and sum(map(len, seen.values())) == BUDGET, "Budget mismatch")
    return dict(cfg=cfg, route=route, stats=evaluate_route(route, seen),
                items={k: dict(bank[k], answers=a) for k, a in seen.items()},
                revision=MODELS[cfg["key"]][2], pool_sha256=SHA)


def persist(run_id, result):
    HISTORY.mkdir(exist_ok=True)
    tmp = HISTORY / (run_id + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    tmp.replace(HISTORY / (run_id + ".json"))


def worker(run_id, cfg):
    validate(cfg)
    from start import ensure_gpu
    ensure_gpu()
    # model_config is imported at startup, so the parent sets SML_MODEL before launch.
    import benchmark as bm
    from evaluate import make_predictor
    check(bm.KEY == cfg["key"] and cfg["mode"] == "live", "Model mismatch")
    bank, pools = read_pool()
    start = perf_counter()
    predict = make_predictor(list(bank.values()))
    done = 0

    def observe(k):
        nonlocal done
        answers = {}
        item = bank[k]
        for stage in ARMS if item["split"] == "deep" else ("first",):
            ctx = messages(item, stage, answers)
            answers[stage] = dict(context=digest(ctx), **predict(item, ctx))
            done += 1
            print("progress", done, flush=True)
        return answers

    result = experiment(cfg, bank, pools, observe)
    result.update(seconds=round(perf_counter() - start, 2), device=bm.torch.cuda.get_device_name(),
                  peak_mib=bm.mib(bm.torch.cuda.max_memory_allocated()), dtype="bfloat16",
                  torch=bm.torch.__version__, transformers=bm.transformers.__version__,
                  chat_options=bm.CHAT_OPTIONS)
    persist(run_id, result)


def entry(run_id, result):
    return dict(id=run_id, **result["cfg"], weak=result["stats"]["weak"], lost=result["stats"]["lost"])


class Console:
    def __init__(self):
        self.bank, self.pools = read_pool()
        self.models = read(MAIN / "runs.json")
        self.cache, self.examples, self.records = {}, {}, {}
        for m in self.models:
            key = m["model_key"]
            meta, obs = audit(RESULTS / m["folder"], self.bank, self.pools)
            check(meta["reference"] and meta["revision"] == MODELS[key][2] == m["revision"]
                  and meta["model_key"] == key, "Wrong model reference")
            self.cache[key] = obs
            run_id = "ref-" + key
            result = self.replay(dict(key=key, design="adaptive", seed=0, mode="replay"))
            self.examples[run_id] = result
            self.records[run_id] = entry(run_id, result)
        for p in sorted(HISTORY.glob("*.json")):
            if p.stem.isdigit() and len(p.stem) == 20:
                self.records[p.stem] = entry(p.stem, read(p))
        self.files = {"/": ASSETS / "index.html", "/app.js": ASSETS / "app.js",
                      "/style.css": ASSETS / "style.css"}
        folders = [MAIN, PILOT]
        for m in read(PILOT / "runs.json"):
            folders.extend(RESULTS / m[s] for s in ("pilot", "comparison", "dialogue"))
        for folder in folders:
            for p in folder.iterdir():
                if p.suffix in (".csv", ".json", ".html") and p.resolve().is_relative_to(RESULTS):
                    self.files["/results/" + folder.name + "/" + p.name] = p
        with (MAIN / "summary.csv").open(encoding="utf-8-sig") as f:
            self.summary = list(csv.DictReader(f))
        self.lock = threading.Lock()
        self.job = {"state": "idle"}
        self.proc = None

    def replay(self, cfg):
        r = experiment(cfg, self.bank, self.pools, self.cache[cfg["key"]].__getitem__)
        r["source"] = next(m["folder"] for m in self.models if m["model_key"] == cfg["key"])
        return r

    def overview(self):
        remaining = {key: sum(size for _, path, _, size, _ in model_files(key)
                              if not path.is_file() or path.stat().st_size != size)
                     for key in self.cache}
        with self.lock:
            return dict(models=self.models, names=NAMES, summary=self.summary, remaining=remaining,
                        refs=list(self.examples), records=list(self.records.values())[::-1],
                        main=MAIN.name, pilot=PILOT.name, job=self.job.copy())

    def result(self, run_id):
        if run_id in self.examples:
            return self.examples[run_id]
        if run_id in self.records:
            return read(HISTORY / (run_id + ".json"))
        raise KeyError(run_id)

    def launch(self, cfg):
        validate(cfg)
        with self.lock:
            run_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
            if cfg["mode"] == "replay":
                result = self.replay(cfg)
                persist(run_id, result)
                self.records[run_id] = entry(run_id, result)
                return dict(state="done", id=run_id)
            check(self.proc is None, "已有 GPU 任务正在运行")
            self.proc = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-u", __file__, "--worker", run_id, json.dumps(cfg)],
                cwd=ROOT, env=dict(os.environ, SML_MODEL=cfg["key"]), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.job = dict(state="running", id=run_id, done=0, total=BUDGET, **cfg)
            threading.Thread(target=self.monitor, args=(self.proc, run_id), daemon=True).start()
            return self.job.copy()

    def monitor(self, proc, run_id):
        last = ""
        try:
            with proc.stdout:
                for line in proc.stdout:
                    if line.startswith("setup: ") or line.startswith("Verified "):
                        with self.lock:
                            self.job["phase"] = line[7:].strip() if line.startswith("setup: ") else "加载模型"
                    elif line.startswith("progress "):
                        with self.lock:
                            self.job["done"] = int(line.split()[1])
                    elif line.strip():
                        last = line.strip()[-400:]
            if proc.wait():
                raise RuntimeError(last or "子进程提前结束，请检查显存和模型文件")
            record = entry(run_id, read(HISTORY / (run_id + ".json")))
            with self.lock:
                self.records[run_id] = record
                self.job.update(state="done")
                self.proc = None
        except Exception as exc:
            with self.lock:
                self.job.update(state="error", message=str(exc))
                self.proc = None


class LocalServer(ThreadingHTTPServer):
    # Windows permits two HTTPServer instances to listen on a reused port.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, status=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(data)

    def dispatch(self):
        host = "%s:%s" % self.server.server_address
        if self.headers.get("Host") != host or self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.reply({"error": "仅限本机同源访问"}, 403)
        app = self.server.app
        path = urlsplit(self.path).path
        if self.command == "POST":
            size = int(self.headers.get("Content-Length", 0))
            if (path != "/api/run" or self.headers.get_content_type() != "application/json"
                    or self.headers.get("Origin") != "http://" + host or not 0 < size <= 1024):
                return self.reply({"error": "无效请求"}, 400)
            return self.reply(app.launch(json.loads(self.rfile.read(size))))
        if path == "/api/overview":
            return self.reply(app.overview())
        if path == "/api/job":
            with app.lock:
                job = app.job.copy()
            return self.reply(job)
        if path.startswith("/api/run/"):
            return self.reply(app.result(path[len("/api/run/"):]))
        p = app.files[path]
        mime = {".js": "text/javascript", ".css": "text/css", ".html": "text/html",
                ".json": "application/json", ".csv": "text/csv"}[p.suffix]
        return self.reply(p.read_bytes(), mime=mime)

    def do_GET(self):
        try:
            self.dispatch()
        except KeyError:
            self.reply({"error": "未找到记录或文件"}, 404)
        except ValueError as exc:
            self.reply({"error": str(exc)}, 400)
        except OSError as exc:
            self.reply({"error": str(exc)}, 500)

    do_POST = do_GET


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], json.loads(args.worker[1]))
        return
    url = "http://127.0.0.1:8765/"
    try:
        server = LocalServer((HOST, 8765), Handler)
    except OSError:
        from urllib.request import urlopen
        if args.open and json.load(urlopen(url + "api/overview", timeout=3))["main"] == MAIN.name:
            webbrowser.open(url)
            return
        raise
    with server:
        server.app = Console()
        print("Dashboard:", url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            with server.app.lock:
                if server.app.proc:
                    server.app.proc.terminate()


if __name__ == "__main__":
    main()
