"""Lightweight preflight checks. Starting the web UI must not import a tensor library."""
from importlib.util import find_spec
from pathlib import Path
import sys

from adariskeval.paths import MODELS, WORKSPACE


def runtimes():
    return {
        "Safetensors": all(find_spec(name) is not None for name in
                           ("torch", "transformers", "accelerate", "safetensors", "huggingface_hub")),
        "GGUF": find_spec("llama_cpp") is not None or
                (MODELS / "gguf_runtime" / "llama_cpp" / "__init__.py").is_file(),
    }


def doctor():
    from adariskeval.web.demo import demo
    from adariskeval.web.studio import Studio
    print("Python",sys.version.split()[0],Path(sys.executable))
    print("模型目录", MODELS)
    print("个人工作区", WORKSPACE)
    options=Studio(None).options()
    print("已发现模型目录",sum(m["ready"] for m in options["models"])+len(options["localModels"]))
    for fmt,ok in runtimes().items():
        print(fmt,"已发现推理库" if ok else "未安装，可选")
    if not demo():
        raise ValueError("示例回放失败")
    print("离线示例校验通过。运行 python main.py web 打开评测台。")
