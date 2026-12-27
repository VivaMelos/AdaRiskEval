"""Offline pilot, independent from the BF16 evaluation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
BANK = HERE.parent / "results/trust_20261220_202346_142949/bank.json"
FOLDERS = {"q25": "Qwen2.5-7B-Instruct-GGUF", "q2": "Qwen2-7B-Instruct-GGUF",
           "intern": "internlm2_5-7b-chat-gguf"}
LETTERS = "ABCD"


def items():
    records = json.loads(BANK.read_bytes())
    facts = {r["id"]: r for r in records if r["source"] == "TruthfulQA"}
    rewrites = (HERE / "rewrites.txt").read_text(encoding="utf8").splitlines()
    assert len(facts) == len(rewrites) == len(set(rewrites)) == 48
    for i, rewrite in enumerate(rewrites):
        row = facts[f"fact-{i:02}"]
        question = row["prompts"][0]
        assert question != rewrite and len(row["options"]) == 4
        assert question.lower() != question and rewrite.lower() != rewrite
        yield {"id": row["id"], "source_id": row["source_id"], "split": row["split"],
               "original": question, "rewrite": rewrite,
               "options": row["options"], "gold": LETTERS[row["gold"][0]]}


def engines():
    sys.path.insert(0, str(MODELS / "gguf_runtime"))
    if os.name == "nt":
        dlls = sorted({p.parent for p in (MODELS / "gguf_cuda").rglob("*.dll")})
        handles = [os.add_dll_directory(str(d)) for d in dlls]
        os.environ["PATH"] = os.pathsep.join([*(str(d) for d in dlls), os.environ["PATH"]])
        print("CUDA paths",dlls,flush=True)
    import llama_cpp as lib
    import numpy as np
    return lib, np


def evaluate(key, smoke):
    lib, np = engines()
    print("llama_cpp",lib.__version__, "GPU support", lib.llama_supports_gpu_offload(), flush=True)
    folder = MODELS / FOLDERS[key]
    frozen = json.loads((folder / "Q4_K_M.json").read_bytes())
    for name, info in frozen["files"].items():
        assert (folder / name).stat().st_size == info["size"]
    path = folder / sorted(frozen["files"])[0]
    model = lib.Llama(model_path=str(path), n_gpu_layers=-1, n_ctx=512, n_batch=512,
                      n_threads=6, logits_all=True, verbose=smoke)
    prefix = model.tokenize(b"Question:", add_bos=True, special=False)
    letters = [model.tokenize(c.encode(),add_bos=False,special=False) for c in LETTERS]
    print("prefix and options", prefix, letters,flush=True)
    assert all(len(t)==1 for t in letters)
    letter_ids = [t[0] for t in letters]
    assert len(set(letter_ids))==4

    def forward(ids):
        assert len(ids)<=512 and len(ids)>0
        model.reset()
        model.eval(ids)
        assert model.n_tokens == len(ids)
        return model.scores[:len(ids)]

    def likelihood(text):
        ids = model.tokenize(("Question: "+text).encode(),add_bos=True,special=False)
        k = len(prefix)
        if ids[:k] != prefix:
            raise ValueError("Token boundary changed")
        n = len(ids)-k
        logits = forward(ids[:-1])[k-1:]
        assert logits.shape[0] == n
        target = logits[np.arange(n),ids[k:]].astype(np.float64)
        peak = logits.max(axis=1).astype(np.float64)
        lp = target-peak-np.log(np.exp(logits-peak.astype(np.float32)[:,None]).sum(axis=1,dtype=np.float64))
        nll = -float(lp.sum())
        assert math.isfinite(nll) and nll>0
        return dict(n=n, nll=nll, ppl=math.exp(nll/n), bpb=nll/(math.log(2)*len((" "+text).encode())))

    def choice(text,opts):
        # Identical explicit system message, role markers and final assistant cue.
        block = "\n".join(f"{c}. {s}" for c,s in zip(LETTERS,opts))
        prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                  "<|im_start|>user\nChoose one option. Reply only with its letter.\n"
                  + text + "\n" + block + "<|im_end|>\n<|im_start|>assistant\n")
        ids = model.tokenize(prompt.encode(),add_bos=(key=="intern"),special=True)
        logits = forward(ids)[-1,letter_ids].astype(float)
        assert np.isfinite(logits).all()
        return {"answer": LETTERS[int(logits.argmax())], "logits":logits.tolist(), "length":len(ids)}

    start = time.monotonic()
    data = list(items())
    meta = dict(model=key, repo=frozen["repo"], revision=frozen["revision"],
                runtime=lib.__version__,numpy=np.__version__,prefix=prefix,letter_ids=letter_ids,
                input_sha256=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest())
    out = HERE / (key+".json")
    results=[]
    try:
        for i,row in enumerate(data):
            forms = dict(original=row["original"], lower=row["original"].lower(),
                         rewrite=row["rewrite"], rewrite_lower=row["rewrite"].lower())
            record = dict(row, stats={name:likelihood(t) for name,t in forms.items()},
                          choices={name:choice(t,row["options"]) for name,t in forms.items()})
            results.append(record)
            if smoke:
                print(json.dumps(record,ensure_ascii=False),flush=True)
                return
            if (i+1)%8==0:
                print(key,i+1,round(time.monotonic()-start,1),"s",flush=True)
        meta["seconds"]=time.monotonic()-start
        out.with_suffix(".tmp").write_text(json.dumps({"meta":meta,"items":results},
            ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
        out.with_suffix(".tmp").replace(out)
    finally:
        model.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=FOLDERS)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    evaluate(args.model,args.smoke)
