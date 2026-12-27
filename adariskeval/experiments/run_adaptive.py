"""Collect V2 dialogues on local BF16 checkpoints, one fresh process per model."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from adariskeval.experiments.adaptive_cases import BATCH, CAP, ROOT, bank, digest, requests, replay_raw

MODELS = ("1.5b","3b","smol3b")


def collect(key, folder):
    os.environ.update(SML_MODEL=key,SML_OFFLINE="1")
    from adariskeval.core import benchmark as bm
    if bm.KEY!=key:
        raise ValueError("Model mismatch")
    torch = bm.torch
    cards = bank()
    stream = requests(cards)
    jobs = next(stream)
    tokenizer, model = bm.load_bundle()
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos,list) else [eos])
    config = bm.GenerationConfig(do_sample=False,use_cache=True,eos_token_id=eos,
                                  pad_token_id=tokenizer.pad_token_id,max_new_tokens=CAP)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    path = folder/(key+".jsonl")
    with path.open("x",encoding="utf8") as f, torch.inference_mode():
        count = 0
        while True:
            output = {}
            order = sorted(jobs,key=lambda uid: sum(len(m["content"]) for m in jobs[uid][1]))
            for i in range(0,len(order),BATCH):
                # Dynamic context lengths can leave many unused cached slabs on WDDM.
                if torch.cuda.memory_reserved()-torch.cuda.memory_allocated()>512*1024**2:
                    torch.cuda.empty_cache()
                ids = order[i:i+BATCH]
                inputs = tokenizer.apply_chat_template([jobs[uid][1] for uid in ids],
                    tokenize=True,return_dict=True,padding=True,add_generation_prompt=True,
                    return_tensors="pt",**bm.CHAT_OPTIONS).to("cuda")
                width = inputs.input_ids.shape[-1]
                if width+CAP>bm.LIMIT:
                    raise ValueError("Context overflow")
                torch.cuda.synchronize()
                tick = perf_counter()
                replies = bm.greedy(model,inputs,config)[:,width:].cpu().tolist()
                cost = (perf_counter()-tick)/len(ids)
                for uid,length,tokens in zip(ids,inputs.attention_mask.sum(1).tolist(),replies):
                    end = next((n for n,t in enumerate(tokens) if t in stop),len(tokens))
                    turn = len(jobs[uid][1])//2
                    output[uid] = dict(id=uid[0],context=uid[1],turn=turn,
                        reply=tokenizer.decode(tokens[:end],skip_special_tokens=True),
                        input_tokens=length,output_tokens=min(end+1,len(tokens)),
                        truncated=end==len(tokens),seconds=cost)
            for uid in jobs:
                f.write(json.dumps(output[uid],ensure_ascii=False)+"\n")
            count += len(output)
            f.flush()
            print(key,turn,count,round(perf_counter()-start,1),"s",bm.mib(torch.cuda.max_memory_allocated()),"MiB",flush=True)
            try:
                jobs = stream.send(output)
            except StopIteration:
                break
    raw = path.read_bytes()
    replay_raw(cards,map(json.loads,raw.splitlines()))
    meta = dict(key=key, revision=bm.REVISION, model=bm.MODEL.name,
        data_sha=digest(cards), raw_sha=hashlib.sha256(raw).hexdigest(), n=count,
        gpu=torch.cuda.get_device_name(),peak_mib=bm.mib(torch.cuda.max_memory_allocated()),
        python=platform.python_version(),torch=torch.__version__,transformers=bm.transformers.__version__,
        dtype="bfloat16",chat_options=bm.CHAT_OPTIONS,batch=BATCH,cap=CAP,do_sample=False,
        seconds=perf_counter()-start)
    (folder/(key+".json")).write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=MODELS)
    parser.add_argument("--folder",type=Path)
    opt=parser.parse_args()
    if opt.worker:
        if not opt.folder or opt.folder.resolve().parent!=ROOT/"results":
            raise ValueError("Expected a direct results subdirectory")
        collect(opt.worker,opt.folder)
    else:
        folder = ROOT/"results"/datetime.now().strftime("adaptive_%Y%m%d_%H%M%S_%f")
        folder.mkdir()
        print(folder,flush=True)
        for key in MODELS:
            subprocess.run([sys.executable,"-B","-X","utf8","-m","adariskeval.experiments.run_adaptive","--worker",key,"--folder",str(folder)],check=True)
        from adariskeval.experiments.adaptive_analysis import analyze
        analyze(folder)
        print(folder/"report.html")
