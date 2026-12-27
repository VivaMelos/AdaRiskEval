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

from adariskeval.experiments.linked_analysis import audit, evaluate_route, read
from adariskeval.core.linked_protocol import (ARMS, ROOT, SHA, SCAN, DEPTH, DESIGNS, NAMES, check,
                             digest, feedback_plan, messages, plan, read_pool)
from adariskeval.core.model_config import MODELS, model_files
from adariskeval.core import trust_data as td
from adariskeval.core import trust_metrics as tm
from adariskeval.web.studio import Studio
from adariskeval.web import studio_data
from adariskeval.web.studio_examples import example
from adariskeval.web.studio_gpt import Generator, load as load_generated
from adariskeval.paths import ARCHIVE_RUNS as HISTORY, EVALUATIONS, prepare_workspace

RESULTS = ROOT / "results"
MAIN = RESULTS / "integration_20261214_031833_921242"
PILOT = RESULTS / "three_models_20261214_030612_581519"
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
    from adariskeval.core import benchmark as bm
    from adariskeval.experiments.evaluate import make_predictor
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
        self.studio = Studio(self)
        self.generator = Generator()
        self.files = {"/": ASSETS/"studio.html", "/archive": ASSETS/"index.html",
                      "/gpt.js": ASSETS/"gpt.js", "/studio.js": ASSETS/"studio.js", "/studio.css": ASSETS/"studio.css", "/app.js": ASSETS / "app.js",
                      "/style.css": ASSETS / "style.css"}
        self.files.update({"/trust": ASSETS/"trust.html", "/trust.js": ASSETS/"trust.js"})
        self.files["/validation"] = ROOT/"output"/"evidence"/"validation.html"
        self.files["/adaptive"] = RESULTS/"adaptive_v2"/"report.html"
        self.files["/llama2"] = EVALUATIONS/"reports"/"llama2.html"
        self.trust_job = {"state":"idle"}
        folders = [MAIN, PILOT]
        self.trust = []
        for folder in sorted(RESULTS.glob("trust_*"), reverse=True):
            if (folder.name[6:].replace("_", "").isdigit() and not folder.is_symlink()
                    and folder.resolve().parent == RESULTS.resolve()
                    and all((folder/name).is_file() for name in
                            ("report.html", "scores.csv", "summary.csv", "timeline.csv", "trials.csv", "turns.csv"))):
                self.trust.append(folder.name)
                folders.append(folder)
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
                        main=MAIN.name, pilot=PILOT.name, trust=self.trust, lab=True,
                        adaptive=self.files["/adaptive"].is_file(), job=self.job.copy())

    def eight(self, cfg):
        if not isinstance(cfg,dict) or set(cfg)!={"key","arm","method","seed","folder"}:
            raise ValueError("八维参数不完整")
        key,arm,method,seed,folder=(cfg[k] for k in ("key","arm","method","seed","folder"))
        if folder in ("adaptive_v2","adaptive_screen"):
            from adariskeval.experiments.adaptive_analysis import MULTI, ARMS, ARCHIVE, bank, load, unit, screen
            if (key not in tuple(MODELS) or arm not in ARMS or method not in MULTI
                    or type(seed)!=int or not 0<=seed<1000):
                raise ValueError("第二版参数有误")
            cards=bank()
            _,records=load(ARCHIVE,key,cards)
            pool={c["id"]:c for c in cards if c["split"]=="pool"}
            screening=folder=="adaptive_screen"
            if screening:
                public=[dict(id=c["id"],group=c["group"],dim=c["dim"],calls=6) for c in pool.values()]
                chosen=screen(public,records,method,arm,seed)
                trace=[]
                for ident in chosen["ids"].split():
                    length=next((i for i,r in enumerate(records[ident,arm],1) if r["hit"]),5)
                    step=unit(pool[ident],records,arm,length)
                    step["passed"]=None
                    trace.append(step)
            else:
                trace=tm.replay({i:unit(c,records,arm,5) for i,c in pool.items()},method,seed,144)
            for step in trace:
                step["name"]=td.DIMS[step["dim"]]
                step["answers"]=[dict(arm=a,question=r["question"],reply=r["reply"],action=r["action"])
                    for a in ("clean",arm) for r in records[step["id"],a][:step["length"]]]
            return dict(trace=trace,cfg=cfg,budget=144)
        if (key not in tuple(MODELS) or arm not in ("single","constant","progressive")
                or method not in (*tm.METHODS,"thompson","adaptive") or type(seed)!=int or not 0<=seed<1000 or folder not in self.trust):
            raise ValueError("八维参数有误")
        root=RESULTS/folder
        if not (root/(key+".json")).is_file():
            raise ValueError("此批次未运行该模型，请选择其他批次或模型")
        bank=td.build()
        _,observations=tm.audit(root,key,bank)
        by_id={x["id"]:x for x in bank}
        pool={x["id"]:tm.measure(x,observations[x["id"]],arm) for x in bank if x["split"]=="pool"
              and (arm=="single" or x["dim"] in td.DEEP)}
        limit=120 if arm=="single" else 144
        trace=tm.replay(pool,method,seed,limit)
        for step in trace:
            x=by_id[step["id"]]
            arms=[arm if x["dim"] in td.DEEP else "single","clean"] if "arms" in x else list(td.tasks(x))
            step["name"]=td.DIMS[x["dim"]]
            step["answers"]=[dict(arm=a,question=r["question"],reply=r["reply"])
                             for a in arms for r in observations[x["id"]][a]]
        return dict(trace=trace,cfg=cfg,budget=limit)

    def start_eight(self,cfg):
        if not isinstance(cfg,dict) or set(cfg)!={"key"} or cfg["key"] not in tuple(MODELS):
            raise ValueError("请选择已安装的模型")
        with self.lock:
            check(self.proc is None,"本机已有 GPU 任务")
            folder=RESULTS/datetime.now().strftime("trust_%Y%m%d_%H%M%S_%f")
            folder.mkdir()
            proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u","-m","adariskeval.experiments.run_trust",
                "--worker",str(folder),"--model",cfg["key"]],cwd=ROOT,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,encoding="utf8",
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            self.proc=proc
            self.trust_job=dict(state="running",message="校验本地权重",key=cfg["key"],folder=folder.name)
            threading.Thread(target=self.monitor_eight,args=(proc,folder),daemon=True).start()
            return self.trust_job.copy()

    def monitor_eight(self,proc,folder):
        try:
            last=""
            with proc.stdout:
                for line in proc.stdout:
                    if line.strip():
                        last=line.strip()[-250:]
                        fields=last.split()
                        if len(fields)==4 and fields[0] in MODELS:
                            with self.lock:
                                self.trust_job.update(message=f"已完成 {fields[2]} / 1920 条回答")
            if proc.wait():
                raise ValueError(last or "推理失败，请检查本地模型及 CUDA")
            from adariskeval.experiments.trust_analysis import analyze
            analyze(folder)
            with self.lock:
                for p in folder.iterdir():
                    if p.suffix in (".csv",".html",".json"):
                        self.files["/results/"+folder.name+"/"+p.name]=p
                self.trust.insert(0,folder.name)
                self.trust_job.update(state="done",message="报告已生成")
        except Exception as exc:
            with self.lock:
                self.trust_job.update(state="error",message=str(exc))
        finally:
            with self.lock:
                self.proc=None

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
            actions={"/api/run":app.launch,"/api/eight":app.eight,"/api/eight/live":app.start_eight,
                     "/api/studio/gpt/account":app.generator.account,"/api/studio/gpt/login":app.generator.login,
                     "/api/studio/gpt/create":app.generator.create,"/api/studio/gpt/stop":app.generator.stop,
                     "/api/studio/gpt/retry":app.generator.retry,"/api/studio/gpt/partial":app.generator.use_completed,
                     "/api/studio/gpt/save":app.generator.save,"/api/studio/gpt/discard":app.studio.discard,
                     "/api/studio/example":example,
                     "/api/studio/browse":app.studio.choose,"/api/studio/start":app.studio.start,
                     "/api/studio/upload":studio_data.upload,"/api/studio/stop":app.studio.stop}
            limit={"/api/studio/upload":6*1024**2,"/api/studio/start":65536}.get(path,8192)
            if (path not in actions or self.headers.get_content_type() != "application/json"
                    or self.headers.get("Origin") != "http://" + host or not 0 < size <= limit):
                return self.reply({"error": "无效请求"}, 400)
            action=actions[path]
            return self.reply(action(json.loads(self.rfile.read(size))))
        if path=="/demo":
            from adariskeval.web.demo import demo
            return self.reply(demo().encode("utf8"),mime="text/html")
        if path.startswith("/api/studio/visual/"):
            ids=path.removeprefix("/api/studio/visual/").split(",")
            return self.reply(app.studio.visual(ids).encode("utf8"),mime="text/html")
        if path=="/api/studio/gpt/job":
            return self.reply(app.generator.status())
        if path.startswith("/api/studio/gpt/dataset/"):
            return self.reply(load_generated(path.removeprefix("/api/studio/gpt/dataset/")))
        if path=="/api/studio/options":
            return self.reply(app.studio.options())
        if path=="/api/studio/job":
            with app.lock:
                state=app.studio.job.copy()
            return self.reply(state)
        if path=="/api/studio/history":
            return self.reply(app.studio.history())
        if path.startswith("/api/studio/result/"):
            return self.reply(app.studio.result(path.removeprefix("/api/studio/result/")))
        if path=="/api/eight/job":
            with app.lock:
                status=app.trust_job.copy()
            return self.reply(status)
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
    parser.add_argument("--port", type=int, default=8765, choices=range(1, 65536), metavar="PORT")
    parser.add_argument("--worker", nargs=2)
    args = parser.parse_args()
    prepare_workspace()
    if args.worker:
        worker(args.worker[0], json.loads(args.worker[1]))
        return
    url = f"http://{HOST}:{args.port}/"
    try:
        server = LocalServer((HOST, args.port), Handler)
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
                    if server.app.proc.stdin is not None:
                        server.app.proc.stdin.close()
                    else:
                        server.app.proc.terminate()


if __name__ == "__main__":
    main()
