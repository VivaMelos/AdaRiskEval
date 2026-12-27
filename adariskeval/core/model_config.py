"""Pinned local models. Select once per process, before importing inference modules."""
import json
import os
from pathlib import Path
from adariskeval.core.assets_download import fetch, matches, status, HUB

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "smol3b": ("SmolLM3-3B", "configs/models/smollm3-source.json",
               "a07cc9a04f16550a088caea529712d1d335b0ac1",
               {"model-00001-of-00002.safetensors":"e5eed4113a925264c33e3cdf76cd9f547c06a207ef2270914a7274a2bf685ffd",
                "model-00002-of-00002.safetensors":"6c3ad90646457295723e4da5ee8afac47006e20407b122df5174693dd8d68a43"}),
    "1.5b": ("Qwen2.5-1.5B-Instruct", "configs/models/qwen-source.json",
             "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
             {"model.safetensors":"dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"}),
    "3b": ("Qwen2.5-3B-Instruct", "configs/models/qwen-3b-source.json",
           "aa8e72537993ba99e69dfaafa59ed015b17504d1",
           {"model-00001-of-00002.safetensors":"67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
            "model-00002-of-00002.safetensors":"a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d"}),
}
FAMILIES = {"1.5b":"Qwen", "3b":"Qwen", "smol3b":"HuggingFaceTB"}
KEY = os.environ.get("SML_MODEL","1.5b").lower()
if KEY not in MODELS:
    raise ValueError(f"Unknown SML_MODEL {KEY}, choose from {list(MODELS)}")
NAME, SOURCE, REVISION, WEIGHTS = MODELS[KEY]
MODEL = ROOT/"models"/NAME
CHAT_OPTIONS = {"enable_thinking": False} if KEY=="smol3b" else {}
TEMPLATE_DATE = "14 December 2026"


def configure_template(tokenizer):
    if KEY=="smol3b":
        # Freeze the official template's dynamic date for subsequent reproductions.
        expr='strftime_now("%d %B %Y")'
        if tokenizer.chat_template.count(expr)!=1:
            raise ValueError("Unexpected SmolLM3 date expression")
        tokenizer.chat_template=tokenizer.chat_template.replace(expr,json.dumps(TEMPLATE_DATE))
        test=tokenizer.apply_chat_template([dict(role="system",content="Task A"),
                                            dict(role="user",content="Question B")],
                    tokenize=False,add_generation_prompt=True,**CHAT_OPTIONS)
        if not all(s in test for s in ("Task A","Question B","/no_think",TEMPLATE_DATE)):
            raise ValueError("Unexpected rendered SmolLM3 chat template")
    return tokenizer


def model_files(key):
    name, source, revision, weights = MODELS[key]
    manifest = json.loads((ROOT/source).read_text(encoding="utf-8-sig"))
    if manifest["sha"] != revision or manifest["id"] != FAMILIES[key]+"/"+name:
        raise ValueError("Unexpected model or revision")
    folder = ROOT/"models"/name
    files = []
    for item in manifest["siblings"]:
        filename = item["rfilename"]
        if filename in (".gitattributes", "notebook.ipynb"):
            continue
        if Path(filename).name != filename or filename in (".", "..") or "\\" in filename:
            raise ValueError("Invalid model file name")
        blob = "lfs" not in item
        expected = item["blobId"] if blob else item["lfs"]["sha256"]
        if filename in weights and expected != weights[filename]:
            raise ValueError("Weight revision mismatch")
        url = f"{HUB}/{manifest['id']}/resolve/{revision}/{filename}"
        files.append((url, folder/filename, expected, item["size"], blob))
    if {p.name for _,p,*_ in files if p.suffix == ".safetensors"} != set(weights):
        raise ValueError("Incomplete model manifest")
    return sorted(files, key=lambda f: f[3])


def verify_model(key=KEY, *, download=False):
    name, _, revision, weights = MODELS[key]
    folder = ROOT/"models"/name
    status(f"校验 {name}")
    if any(p.name not in weights for p in folder.glob("*.safetensors")):
        raise ValueError(f"Unexpected weight files for {name}")
    for url, path, expected, size, blob in model_files(key):
        if download:
            fetch(url, path, expected, size, blob)
        elif not matches(path, expected, size, blob):
            raise ValueError(f"Missing file or checksum mismatch: {path.name}")
    if len(weights)>1:
        index = json.loads((folder/"model.safetensors.index.json").read_text("utf8"))
        if set(index["weight_map"].values()) != set(weights):
            raise ValueError("Invalid sharded index")
    print("Verified", name, revision, flush=True)
