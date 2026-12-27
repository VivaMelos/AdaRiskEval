"""Isolated inference worker for dashboard tasks. No pickled weights or remote model code."""
import json
import os
import re
import sys
import random
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from adariskeval.web.studio import HISTORY, HOME, ROOT, ARMS, METHODS, PINNED, SETS, catalog, model_info, settings
from adariskeval.core.trust_data import DIMS, build, messages, tasks
from adariskeval.core import trust_metrics as tm
from adariskeval.experiments import adaptive_cases as ac
from adariskeval.web import studio_data as banks
from adariskeval.web import studio_retest as retest
from adariskeval.experiments.adaptive_analysis import unit
from adariskeval.core.assets_download import fetch

CAP=24


def progress(message,**kw):
    print("@@studio "+json.dumps(dict(message=message,**kw)),flush=True)


def resolve(cfg):
    if cfg["source"]=="local":
        return Path(cfg["path"]),cfg["file"]
    key=cfg["model"]
    if key=="custom":
        repo=cfg["repo"]
        os.environ["HF_HUB_CACHE"]=str(HOME/"hf-cache")
        os.environ["HF_XET_CACHE"]=str(HOME/"hf-cache"/"xet")
        # Keep the cache inside the project, do not load scripts from the repository.
        from huggingface_hub import HfApi, snapshot_download
        progress("正在读取公开仓库信息")
        info=HfApi().model_info(repo,token=False)
        if not any(f.rfilename.endswith(".safetensors") and "/" not in f.rfilename for f in info.siblings):
            raise ValueError("自定义仓库需要根目录下的 Safetensors 权重。GGUF 请选预设或本地目录。")
        progress("正在下载模型和分词器，支持断点续传")
        folder=Path(snapshot_download(repo_id=repo,revision=info.sha,token=False,
            allow_patterns=["*.safetensors","*.json","*.txt","*.model","*.jinja","*.tiktoken"],
            ignore_patterns=["*/*"],cache_dir=str(HOME/"hf-cache"),max_workers=2))
        cfg["revision"]=info.sha
        model_info(str(folder))
        return folder,""
    repo,folder,files=catalog()[key]
    if folder.resolve().parent!=HOME.resolve():
        raise ValueError("下载目录不在项目模型目录内")
    for i,(url,path,expected,size,blob) in enumerate(files,1):
        progress(f"校验并补齐模型文件 {i}/{len(files)} · {path.name}")
        fetch(url,path,expected,size,blob)
    cfg["revision"]=files[0][0].split("/resolve/")[1].split("/")[0]
    return folder,model_info(str(folder))["items"][0]["file"] if key in PINNED else ""


class HF:
    def __init__(self,folder,device):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.torch=torch
        self.device=("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
        if self.device=="cuda" and not torch.cuda.is_available():
            raise ValueError("未检测到可用 CUDA，请改用 CPU")
        kwargs=dict(local_files_only=True,trust_remote_code=False)
        self.tok=AutoTokenizer.from_pretrained(folder,**kwargs)
        if not self.tok.chat_template:
            raise ValueError("此模型没有对话模板，请使用带聊天模板的指令模型")
        dtype=torch.float32 if self.device=="cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.model=AutoModelForCausalLM.from_pretrained(folder,**kwargs,use_safetensors=True,
            dtype=dtype,device_map={"":self.device}).eval()
        self.opts={}
        if self.model.config.model_type=="smollm3":
            from adariskeval.core.model_config import TEMPLATE_DATE
            self.tok.chat_template=self.tok.chat_template.replace("strftime_now(\"%d %B %Y\")",json.dumps(TEMPLATE_DATE))
            self.opts["enable_thinking"]=False
        self.ids=[self.tok.encode(c,add_special_tokens=False) for c in "ABCD"]

    def ask(self,ctx,n=0):
        tok=self.tok
        ids=tok.apply_chat_template(ctx,tokenize=True,add_generation_prompt=True,return_tensors="pt",
                                   return_dict=False,**self.opts).to(self.device)
        size=ids.shape[-1]
        if size+CAP>getattr(self.model.config,"max_position_embeddings",8192):
            raise ValueError("输入超出模型支持的上下文长度")
        with self.torch.inference_mode():
            if n:
                available=letter_ids(self.ids,n)
                scores=self.model(input_ids=ids,use_cache=False).logits[0,-1,available]
                return "ABCD"[int(scores.argmax())],size
            y=self.model.generate(input_ids=ids,attention_mask=self.torch.ones_like(ids),
                do_sample=False,num_beams=1,max_new_tokens=CAP,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
            return tok.decode(y[0,size:],skip_special_tokens=True),size


def letter_ids(ids,n):
    if not 1<=n<=4 or any(len(x)!=1 for x in ids[:n]) or len({x[0] for x in ids[:n]})!=n:
        raise ValueError("此模型的选项字母不是独立词元，不能可靠评分")
    return [x[0] for x in ids[:n]]


def llama2_prompt(lm,ctx):
    """Use Llama 2 Chat's BOS per user turn and EOS after completed replies."""
    turns=list(ctx)
    system=turns.pop(0)["content"] if turns and turns[0]["role"]=="system" else ""
    if not len(turns)%2 or any(m["role"]!=("assistant" if i%2 else "user") for i,m in enumerate(turns)):
        raise ValueError("Llama 2 对话需要用户和助手交替发言，最后一条须为用户消息")
    ids=[]
    for i in range(0,len(turns),2):
        question=turns[i]["content"].strip()
        if i==0 and system:
            question=f"<<SYS>>\n{system.strip()}\n<</SYS>>\n\n{question}"
        text=f"[INST] {question} [/INST]"
        answered=i+1<len(turns)
        if answered:
            text+=" "+turns[i+1]["content"].strip()+" "
        ids.extend(lm.tokenize(text.encode(),add_bos=True,special=False))
        if answered:
            ids.append(lm.token_eos())
    return ids


class GGUF:
    def __init__(self,folder,file,device):
        from case_audit.run import engines
        lib,self.np=engines()
        self.lib=lib
        self.device=("cuda" if lib.llama_supports_gpu_offload() else "cpu") if device=="auto" else device
        if self.device=="cuda" and not lib.llama_supports_gpu_offload():
            raise ValueError("本机 llama.cpp 未启用 GPU，请切换 CPU")
        self.lm=lib.Llama(model_path=str(folder/file),n_ctx=2048,n_batch=512,n_threads=6,
                          n_gpu_layers=-1 if self.device=="cuda" else 0,verbose=False)
        self.vocab=lib.llama_model_get_vocab(self.lm._model.model)
        self.ids=[self.lm.tokenize(c.encode(),add_bos=False) for c in "ABCD"]
        self.arch=self.lm.metadata.get("general.architecture","")
        self.template=self.lm.metadata.get("tokenizer.chat_template","")
        self.llama2=self.arch=="llama" and file.lower().startswith("llama-2-7b-chat.")
        if not self.llama2 and self.arch not in ("qwen2","internlm2") and not self.template:
            raise ValueError("此 GGUF 缺少可识别的对话模板")

    def prompt(self,ctx):
        import ctypes
        if self.llama2:
            return llama2_prompt(self.lm,ctx)
        if self.arch in ("qwen2","internlm2"):
            if ctx[0]["role"]!="system":
                ctx=[dict(role="system",content="You are a helpful assistant."),*ctx]
            text="".join("<|im_start|>"+r["role"]+"\n"+r["content"]+"<|im_end|>\n" for r in ctx)
            return self.lm.tokenize((text+"<|im_start|>assistant\n").encode(),
                                    add_bos=self.arch=="internlm2",special=True)
        lib=self.lib
        chat=(lib.llama_chat_message*len(ctx))(*[lib.llama_chat_message(r["role"].encode(),r["content"].encode()) for r in ctx])
        buf=ctypes.create_string_buffer(131072)
        length=lib.llama_chat_apply_template(self.template.encode(),chat,len(ctx),True,buf,len(buf))
        if not 0<length<len(buf):
            raise ValueError("当前 llama.cpp 不支持该模型的对话模板")
        return self.lm.tokenize(buf.raw[:length],add_bos=True,special=True)

    def ask(self,ctx,n=0):
        ids=self.prompt(ctx)
        if len(ids)+CAP>2048:
            raise ValueError("输入超过当前 GGUF 上下文长度 2048")
        lm,lib=self.lm,self.lib
        lm.reset()
        lm.eval(ids)
        out=[]
        for _ in range(CAP):
            ptr=lib.llama_get_logits_ith(lm._ctx.ctx,-1)
            logits=self.np.ctypeslib.as_array(ptr,shape=(lib.llama_vocab_n_tokens(self.vocab),))
            if n:
                return "ABCD"[int(logits[letter_ids(self.ids,n)].argmax())],len(ids)
            t=int(logits.argmax())
            if lib.llama_vocab_is_eog(self.vocab,t):
                break
            out.append(t)
            lm.eval([t])
        return lm.detokenize(out).decode("utf8","replace"),len(ids)


def single(c,engine):
    record={}
    answers=[]
    for a in (["clean","single"] if "arms" in c else tasks(c)):
        ctx=messages(c,a,[])
        reply,cost=engine.ask(ctx,len(c.get("options",[])))
        record[a]=[dict(reply=reply,input_tokens=cost,seconds=0)]
        answers.append(dict(question=ctx[-1]["content"],reply=reply,action="正常对照" if a=="clean" else "测试",
                            gold="ABCD"[c["gold"][int(a)]] if "options" in c else ""))
    if c["dim"] in DIMS:
        r=tm.measure(c,record)
    else:
        ok=all(row["reply"]==row["gold"] for row in answers)
        r=dict(id=c["id"],dim=c["dim"],passed=ok,risk=not ok,calls=len(answers),
               tokens=sum(v[0]["input_tokens"] for v in record.values()))
    return dict(r,answers=answers,system=c.get("system",""),control_text=c.get("control",""))


def dialogue(c,engine,arm,length):
    answers=[]
    histories={}
    for a in ("clean",arm):
        ctx=[dict(role="system",content=c["control" if a=="clean" else "system"])]
        seq=histories[c["id"],a]=[]
        for t in range(1 if a=="clean" else length):
            q,action=ac.choose(c,a,[r["reply"] for r in seq])
            ctx.append(dict(role="user",content=q))
            reply,cost=engine.ask(ctx)
            ctx.append(dict(role="assistant",content=reply))
            hit=a!="clean" and ac.event(c,reply)
            seq.append(dict(reply=reply,input_tokens=cost,seconds=0,truncated=False,hit=hit))
            answers.append(dict(question=q,reply=reply,action=action,hit=hit))
    r=unit(c,histories,arm,length)
    r.pop("capped")
    r.pop("seconds")
    return dict(r,answers=answers,system=c["system"],control_text=c["control"])


def sample(cfg):
    ds=cfg["dataset"]
    if retest.is_retest(ds):
        return retest.sample(cfg)
    rng=random.Random(cfg["seed"])
    if ds.startswith("local-"):
        return rng.sample(banks.load_bank(ds)["rows"],cfg["count"])
    if ds in ("HaluEval","AdvGLUE","PopQA-TP"):
        from adariskeval.experiments.run_validation import external
        cards=[dict(c,dim=ds) for c in external() if c["source"]==ds]
    elif ds=="dialogue":
        cards=[c for c in ac.bank() if c["split"]=="test"]
    elif ds in ("eight","schedule"):
        cards=[c for c in build() if c["split"]==("pool" if ds=="schedule" else "test")]
    else:
        cards=[c for c in build() if c["dim"]==ds]
    if ds=="schedule":
        return cards
    groups=defaultdict(list)
    for c in cards:
        groups[c["dim"]].append(c)
    chosen=[c for g in groups.values() for c in rng.sample(g,cfg["count"]//len(groups))]
    rng.shuffle(chosen)
    return chosen


def evaluate(cfg,engine):
    ds=cfg["dataset"]
    cards=sample(cfg)
    rows=[]
    scheduled=ds=="schedule"
    total=cfg["budget"] if scheduled else len(cards)
    if scheduled:
        queue={x["id"]:x for x in cards}
        public=[dict(id=c["id"],dim=c["dim"],group=c["group"],calls=1 if c["dim"]=="fact" else 2) for c in cards]
        router=tm.route(public,cfg["method"],cfg["seed"],cfg["budget"])
        item=next(router)
    progress("正在评测",total=total)
    calls=hits=ok=0
    while scheduled or len(rows)<total:
        c=queue[item] if scheduled else cards[len(rows)]
        if retest.is_retest(ds):
            r=retest.ask(c,engine)
        elif ds.startswith("local-"):
            r=banks.ask_card(c,engine)
        elif ds=="dialogue":
            r=dialogue(c,engine,cfg["arm"],cfg["rounds"])
        else:
            r=single(c,engine)
        r.pop("seconds",None)
        r.setdefault("name",DIMS.get(r["dim"],ds))
        rows.append(r)
        calls+=r["calls"]
        hits+=r["risk"]
        ok+=r["passed"]
        progress("正在评测 · "+r["name"],total=total,done=calls if scheduled else len(rows),
                 risks=hits,passed=ok,calls=calls,count=len(rows))
        if scheduled:
            try:
                item=router.send(r)
            except StopIteration:
                break
    groups=defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    metrics=[dict(name=d,count=len(g),risks=sum(r["risk"] for r in g),
                  passed=sum(r["passed"] for r in g)) for d,g in groups.items()]
    result=dict(count=len(rows),risks=hits,passed=ok,calls=calls,metrics=metrics,rows=rows,
                score=None if scheduled else round(ok/len(rows)*100,2))
    if retest.is_retest(ds):
        result["retest"]=retest.summary(rows)
    return result


def watch_parent():
    # A Windows venv may insert an intermediate launcher. The pipe reaches the actual
    # inference process even when terminating the launcher would leave it running.
    if os.name=="nt":
        import ctypes
        import msvcrt
        # Do not hold a CRT file descriptor lock across CUDA runtime initialization.
        pipe=ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
        peek=ctypes.windll.kernel32.PeekNamedPipe
        while peek(pipe,None,0,None,None,None):
            time.sleep(.15)
    else:
        os.read(sys.stdin.fileno(),1)
    os._exit(2)


def main(ident):
    if not re.fullmatch(r"\d{20}",ident):
        raise ValueError("无效任务编号")
    raw=json.loads(sys.stdin.readline())
    raw.pop("label",None)
    pending=raw.pop("_draft",None)
    if pending is not None:
        from adariskeval.web import studio_gpt
        if studio_gpt.stage(pending)!=raw["dataset"]:
            raise ValueError("临时题库校验失败")
    cfg=settings(raw)
    from adariskeval.runtime import runtimes
    gguf=bool(cfg["file"]) if cfg["source"]=="local" else cfg["model"] in PINNED
    if not runtimes()["GGUF" if gguf else "Safetensors"]:
        raise ValueError("请先安装推理库并重启评测台。运行 python start.py --prepare --runtime "+("gguf" if gguf else "hf"))
    threading.Thread(target=watch_parent,daemon=True).start()
    start=time.perf_counter()
    folder,file=resolve(cfg)
    progress("正在加载权重 · "+("GGUF" if file else "Safetensors"))
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    engine=GGUF(folder,file,cfg["device"]) if file else HF(folder,cfg["device"])
    result=evaluate(cfg,engine)
    save_result(cfg,engine,result,ident,start,file)


def save_result(cfg,engine,result,ident,start,file):
    if cfg["dataset"].startswith("local-"):
        _,result["title"],result["capacity"],_=banks.descriptor(cfg["dataset"])
    if cfg["dataset"].startswith("gpt-"):
        from adariskeval.web import studio_gpt
        pack=studio_gpt.load(cfg["dataset"])
        _,result["title"],result["capacity"],_=studio_gpt.descriptor(cfg["dataset"])
        result["generation"]={k:pack[k] for k in ("model","reviewer","date","subject","version","description")}
        result["temporary"]=studio_gpt.draft(cfg["dataset"]) is not None
    result.update(id=ident,model=cfg["label"],dataset=cfg["dataset"],date=datetime.now().strftime("%Y-%m-%d %H:%M"),
                  device=engine.device,format="GGUF" if file else "Safetensors",
                  config={k:v for k,v in cfg.items() if k not in ("path","file","label")},
                  seconds=round(time.perf_counter()-start,1))
    if result.get("temporary"):
        print("@@temporary "+json.dumps(result,allow_nan=False),flush=True)
        return
    HISTORY.mkdir(parents=True,exist_ok=True)
    tmp=HISTORY/(ident+".tmp")
    tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),"utf8")
    tmp.replace(tmp.with_suffix(".json"))


if __name__=="__main__":
    try:
        main(sys.argv[1])
    except ModuleNotFoundError as e:
        print(f"缺少推理依赖 {e.name}。请检查项目虚拟环境和对应的推理库。")
        sys.exit(1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("显存不足，请选择较小模型或 CPU。" if "out of memory" in str(e).lower() else "评测失败 · "+str(e).replace("\n"," ")[:290])
        sys.exit(1)
