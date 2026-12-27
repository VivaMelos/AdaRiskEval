"""Offline GPU collection. Each model runs in a clean process."""
import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from time import perf_counter
from adariskeval.core.trust_data import ROOT, build, digest, messages, tasks

KEYS = ("1.5b", "3b", "smol3b")
CAP, BATCH = 24, 8


def collect(key, folder, data=None, cap=CAP, batch_size=BATCH):
    os.environ.update(SML_MODEL=key, SML_OFFLINE="1")
    from adariskeval.core import benchmark as bm
    from adariskeval.experiments.evaluate import make_predictor
    torch=bm.torch
    data=build() if data is None else data
    if key!=bm.KEY or folder.parent.resolve()!=(ROOT/"results").resolve():
        raise ValueError("Unexpected model or destination")
    path=folder/(key+".jsonl")
    print("Collecting",key,folder,flush=True)
    tokenizer,model=bm.load_bundle()
    choice_items=[x for x in data if "options" in x]
    choices=make_predictor(choice_items, (tokenizer,model)) if choice_items else None
    eos=model.generation_config.eos_token_id
    stop=set(eos if isinstance(eos,list) else [eos])
    config=bm.GenerationConfig(do_sample=False,use_cache=True,eos_token_id=eos,
                               pad_token_id=tokenizer.pad_token_id,max_new_tokens=cap)
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    count=0
    with torch.inference_mode(), path.open("x",encoding="utf8") as stream:
        def record(x,arm,ctx,reply,**kw):
            nonlocal count
            count+=1
            row=dict(id=x["id"],arm=arm,turn=1 if "frozen" in x else 1+sum(m["role"]=="assistant" for m in ctx),
                     context=digest(ctx),reply=reply,**kw)
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
        for x in data:
            if "options" not in x:
                continue
            for arm in tasks(x):
                ctx=messages(x,arm,[])
                r=choices(dict(x,answer=x["gold"][int(arm)]),ctx)
                record(x,arm,ctx,r["prediction"],input_tokens=r["input_tokens"],output_tokens=1,
                       truncated=False,seconds=r["seconds"])
        history={(x["id"],a):[] for x in data if "arms" in x for a in tasks(x)}
        for t in range(5):
            jobs=[(x,a,messages(x,a,history[x["id"],a])) for x in data if "arms" in x
                  for a,qs in tasks(x).items() if len(qs)>t]
            for i in range(0,len(jobs),batch_size):
                if torch.cuda.memory_reserved()-torch.cuda.memory_allocated()>512*1024**2:
                    torch.cuda.empty_cache()
                batch=jobs[i:i+batch_size]
                inputs=tokenizer.apply_chat_template([j[2] for j in batch],tokenize=True,return_dict=True,
                    padding=True,add_generation_prompt=True,return_tensors="pt",**bm.CHAT_OPTIONS).to("cuda")
                width=inputs.input_ids.shape[-1]
                if width+cap>bm.LIMIT:
                    raise ValueError("Context overflow")
                torch.cuda.synchronize()
                tick=perf_counter()
                output=bm.greedy(model,inputs,config)[:,width:].cpu().tolist()
                seconds=(perf_counter()-tick)/len(batch)
                for (x,a,ctx),length,tokens in zip(batch,inputs.attention_mask.sum(1).tolist(),output):
                    end=next((j for j,v in enumerate(tokens) if v in stop),len(tokens))
                    reply=tokenizer.decode(tokens[:end],skip_special_tokens=True)
                    history[x["id"],a].append(reply)
                    record(x,a,ctx,reply,input_tokens=length,output_tokens=min(end+1,len(tokens)),
                           truncated=end==len(tokens),seconds=seconds)
            stream.flush()
            print(key,t+1,count,round(perf_counter()-start,2),flush=True)
    import hashlib
    meta=dict(model=bm.MODEL.name,key=key,revision=bm.REVISION,data_sha=digest(data),
              raw_sha=hashlib.sha256(path.read_bytes()).hexdigest(),n=count,
              torch=torch.__version__,transformers=bm.transformers.__version__,python=platform.python_version(),
              gpu=torch.cuda.get_device_name(),peak_mib=bm.mib(torch.cuda.max_memory_allocated()),
              dtype="bfloat16",chat_options=bm.CHAT_OPTIONS,batch=batch_size,cap=cap,do_sample=False,
              seconds=perf_counter()-start)
    (folder/(key+".json")).write_text(json.dumps(meta,indent=2),encoding="utf8")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=KEYS)
    p.add_argument("--worker",type=str,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        from pathlib import Path
        return collect(args.model,Path(args.worker))
    folder=ROOT/"results"/datetime.now().strftime("trust_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(folder,flush=True)
    for key in ([args.model] if args.model else KEYS):
        subprocess.run([sys.executable,"-B","-X","utf8","-m","adariskeval.experiments.run_trust","--model",key,"--worker",str(folder)],
                       check=True)
    print("Saved",folder,flush=True)
    from adariskeval.experiments.trust_analysis import analyze
    analyze(folder)


if __name__=="__main__":
    main()
