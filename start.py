"""Bootstrap a local Python environment. Replay does not need CUDA or model weights."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

from adariskeval.core.assets_download import matches, status
from adariskeval.core.linked_protocol import DATA, SHA, ROOT
from adariskeval.core.model_config import MODELS, verify_model

VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(*args):
    if Path(sys.prefix).resolve() != VENV.resolve():
        raise RuntimeError("请用 python start.py 启动，依赖只安装到项目 .venv")
    if os.environ.get("SML_OFFLINE") == "1":
        raise RuntimeError("离线环境缺少依赖，请先联网准备环境")
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                    "--only-binary=:all:", *args], check=True, cwd=ROOT)
    importlib.invalidate_caches()


def ensure_gpu():
    if all(importlib.util.find_spec(m) for m in ("torch", "transformers", "accelerate", "pyarrow")):
        return
    if os.name != "nt" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("自动安装 GPU 依赖仅支持 Windows x64 Python 3.12，其他平台请手动准备 CUDA 环境")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("未找到 NVIDIA 驱动工具 nvidia-smi，请先检查驱动或选用缓存回放")
    status("首次安装 GPU 依赖，含 PyTorch CUDA 12.8，可能需要几分钟")
    install("-r", "requirements.lock.txt")


def prepare_data():
    if matches(DATA, SHA) and (DATA.parent / "pilot.jsonl").is_file():
        status("题库已就绪，跳过下载")
        return
    if not importlib.util.find_spec("pyarrow"):
        status("首次安装题库处理依赖 pyarrow")
        install("pyarrow==24.0.0")
    from adariskeval.tools.download_data import download
    from adariskeval.tools.prepare import as_jsonl, build, PILOT
    from adariskeval.core.linked_data import make
    download()
    pilot = as_jsonl(build())
    linked = as_jsonl(make())
    if hashlib.sha256(linked).hexdigest() != SHA:
        raise RuntimeError("题库版本不匹配，请使用 Python 3.12 和仓库中的固定版本数据")
    for path, content in ((PILOT, pilot), (DATA, linked)):
        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(f"{path} 与标准题库不同，请先备份并移走后重试")
        if not path.exists():
            tmp = path.with_suffix(".jsonl.part")
            tmp.write_bytes(content)
            tmp.replace(path)
    status("已生成 60 题预实验和 420 题联动题库")


def restore_reports():
    from adariskeval.experiments.report import render
    for path in (ROOT / "results").glob("pilot_*/predictions.jsonl"):
        if not (path.parent / "report.html").is_file():
            render(path.parent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true", help="仅准备环境和题库，不启动网页")
    p.add_argument("--model", choices=MODELS, help="预下载一个指定模型并校验")
    p.add_argument("--gpu", action="store_true", help="提前安装 Windows CUDA 依赖")
    p.add_argument("--runtime", choices=("hf","gguf"), help="安装可选推理库到项目 .venv")
    p.add_argument("--no-browser", action="store_true", help="启动服务但不打开浏览器")
    args = p.parse_args()
    if Path(sys.prefix).resolve() != VENV.resolve():
        if not PYTHON.is_file():
            status("创建项目独立环境 .venv")
            subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
        return subprocess.call([str(PYTHON), "-X", "utf8", str(ROOT / "start.py"), *sys.argv[1:]], cwd=ROOT)
    prepare_data()
    restore_reports()
    if args.runtime:
        if os.environ.get("SML_OFFLINE")=="1":
            raise RuntimeError("请联网后安装推理库")
        subprocess.run([sys.executable,"-m","pip","install","-r",f"requirements/{args.runtime}.txt"],
                       check=True,cwd=ROOT)
    if args.gpu:
        ensure_gpu()
    if args.model:
        verify_model(args.model, download=True)
    if not args.prepare:
        cmd = [sys.executable, "-X", "utf8", "dashboard.py", "--port", "8768"]
        return subprocess.call(cmd if args.no_browser else [*cmd, "--open"], cwd=ROOT)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
